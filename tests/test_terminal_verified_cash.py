from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.data.audit_terminal_pdf_consistency import audit_pdf_consistency
from src.data.audit_terminal_evidence import _review_queue_source_integrity
from src.data.build_terminal_review_queue import (
    QUEUE_COLUMNS,
    candidate_fingerprint,
)
from src.data.corporate_actions import (
    VERIFIED_CASH_EVENT_PATH,
    VERIFIED_CASH_MANIFEST_PATH,
    VERIFIED_CASH_MATCH_METHOD,
    VERIFIED_CASH_SCHEMA_VERSION,
    load_history,
)
from src.data.extract_corporate_action_pdf import (
    PARSER_VERSION,
    PDF_EXTRACT_COLUMNS,
    pdf_cache_path,
)
from src.data.fetch_corporate_action_history import EVENT_COLUMNS
from src.data.file_lock import exclusive_artifact_lock
from src.data.promote_terminal_verified_cash import (
    _build_verified_cash_events,
    _load_terminal_audit_contract,
    _official_pdf_sources,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


TEST_PDF_BYTES = b"%PDF-terminal-cash-test"
TEST_PDF_HASH = hashlib.sha256(TEST_PDF_BYTES).hexdigest()


def _queue_row(**overrides: str) -> dict[str, str]:
    row = {column: "" for column in QUEUE_COLUMNS}
    row.update({
        "event_id": "source-event-1",
        "pdf_sha256": TEST_PDF_HASH,
        "bond_code": "110001",
        "gap_class": "FORMAL_EXIT_BODY_CASH_REQUIRED",
        "priority": "1",
        "candidate_kind": "FORMAL_REDEMPTION",
        "announcement_id": "announcement-1",
        "announcement_date": "2024-01-05",
        "event_type": "OFFICIAL_MATURITY_REDEMPTION",
        "event_stage": "IMPLEMENTATION",
        "announcement_title": "maturity implementation",
        "pdf_url": "https://static.sse.com.cn/implementation.pdf",
        "payment_date": "2024-01-20",
        "delist_date": "2024-01-20",
        "formal_cash_per_bond_gross": "108",
        "formal_cash_per_bond_personal_net": "107.8",
        "cash_basis": "PDF_BODY_GROSS",
        "parser_version": PARSER_VERSION,
        "parse_status": "PARSED_NEEDS_REVIEW",
        "review_status": "VERIFIED",
        "reviewer": "reviewer-a",
        "reviewed_at": "2026-07-31T12:00:00",
        "review_notes": "Official PDF amount and date checked.",
    })
    row.update(overrides)
    fingerprint = candidate_fingerprint(row)
    row["candidate_fingerprint"] = fingerprint
    row["reviewed_candidate_fingerprint"] = fingerprint
    return row


def _history() -> pd.DataFrame:
    row = {column: "" for column in EVENT_COLUMNS}
    row.update({
        "event_id": "base-event",
        "announcement_id": "announcement-1",
        "bond_code": "110001",
        "bond_name": "test bond",
        "source_stock_code": "600001",
        "event_type": "OFFICIAL_MATURITY_REDEMPTION",
        "event_stage": "IMPLEMENTATION",
        "action": "EXIT_BLOCK_BUY",
        "known_at": "2024-01-05",
        "match_state": "MATCHED",
        "status": "ACTIVE",
    })
    return pd.DataFrame([row], columns=EVENT_COLUMNS)


def _pdf_extracts(queue: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, candidate in queue.iterrows():
        row = {column: "" for column in PDF_EXTRACT_COLUMNS}
        for column in PDF_EXTRACT_COLUMNS:
            if column in candidate.index:
                row[column] = candidate[column]
        row["cash_per_bond_gross"] = candidate[
            "formal_cash_per_bond_gross"
        ]
        row["cash_per_bond_personal_net"] = candidate[
            "formal_cash_per_bond_personal_net"
        ]
        rows.append(row)
    return pd.DataFrame(rows, columns=PDF_EXTRACT_COLUMNS)


def _terminal_manifest(queue: pd.DataFrame) -> pd.DataFrame:
    return (
        queue[["bond_code", "gap_class", "priority"]]
        .drop_duplicates("bond_code")
        .reset_index(drop=True)
    )


def _canonical_sha256(value: object) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _write_terminal_audit_contract(
    root: Path,
    terminal_path: Path,
) -> tuple[Path, dict[str, object]]:
    identity_path = root / "official_identity.csv"
    identity_manifest_path = root / "official_identity.json"
    identity = pd.DataFrame([{
        "exchange": "SSE",
        "bond_code": "110001",
        "announcement_id": "listing-1",
        "parsed_list_date": "2023-01-03",
        "pdf_sha256": "a" * 64,
        "verification_state": "VERIFIED_LISTING_IDENTITY",
    }])
    identity.to_csv(identity_path, index=False)
    identity_set_hash = hashlib.sha256(b"110001").hexdigest()
    identity_manifest = {
        "status": "PASSED",
        "source_family": "SSE_SZSE_OFFICIAL",
        "parser_version": "official_cb_listing_identity_v2",
        "exclusive_run_lock": True,
        "strict_pagination_and_count_checks": True,
        "csv_sha256": _sha256(identity_path),
        "complete_through": "2026-08-05",
        "failed_window_count": 0,
        "malformed_announcement_count": 0,
        "parse_failure_count": 0,
        "listing_date_conflict_count": 0,
        "missing_official_codes": [],
        "official_codes_missing_target": [],
        "unresolved_duplicate_identity_codes": [],
        "unresolved_listing_date_resolution_codes": [],
        "verified_row_count": 1,
        "target_identity_count": 1,
        "official_identity_count": 1,
        "identity_set_sha256": identity_set_hash,
    }
    identity_manifest_path.write_text(
        json.dumps(identity_manifest), encoding="utf-8"
    )
    identity_source = {
        "path": str(identity_path.resolve()),
        "sha256": _sha256(identity_path),
        "manifest_path": str(identity_manifest_path.resolve()),
        "manifest_sha256": _sha256(identity_manifest_path),
        "identity_set_sha256": identity_set_hash,
        "row_count": 1,
        "complete_through": "2026-08-05",
        "source_status": "PASSED",
    }
    terminal = pd.read_csv(terminal_path, dtype=str, keep_default_na=False)
    audit_path = root / "terminal.json"
    audit = {
        "market_cutoff": "2026-08-05",
        "official_universe_binding_status": "BOUND",
        "official_identity_count": 1,
        "official_identity_set_sha256": identity_set_hash,
        "coverage_blocker_count": 0,
        "manifest_csv": str(terminal_path.resolve()),
        "manifest_csv_sha256": _sha256(terminal_path),
        "manifest_semantic_sha256": _canonical_sha256(
            terminal.fillna("").to_dict(orient="records")
        ),
        "inputs": {"official_listing_identity": identity_source},
    }
    audit_path.write_text(json.dumps(audit), encoding="utf-8")
    return audit_path, identity_source


class TerminalVerifiedCashTest(unittest.TestCase):
    def test_two_matching_documents_choose_implementation(self) -> None:
        implementation = _queue_row()
        result = _queue_row(
            event_id="source-event-2",
            pdf_sha256="b" * 64,
            announcement_id="announcement-2",
            announcement_date="2024-01-21",
            event_stage="RESULT",
            pdf_url="https://static.sse.com.cn/result.pdf",
        )
        queue = pd.DataFrame(
            [result, implementation], columns=QUEUE_COLUMNS
        )
        events = _build_verified_cash_events(
            queue,
            audit_pdf_consistency(queue),
            _history(),
            generated_at="2026-08-02T10:00:00",
        )

        self.assertEqual(len(events), 1)
        event = events.iloc[0]
        self.assertEqual(event["event_stage"], "IMPLEMENTATION")
        self.assertEqual(event["known_at"], "2024-01-05")
        self.assertEqual(event["effective_date"], "2024-01-20")
        self.assertEqual(event["cash_per_bond"], "107.8")
        self.assertEqual(
            event["cash_basis"],
            "OFFICIAL_PDF_PERSONAL_NET_PER_BOND",
        )
        self.assertEqual(event["bond_name"], "test bond")
        self.assertTrue(event["event_id"].startswith("verified_cash:"))

    def test_pending_row_is_not_promoted(self) -> None:
        pending = _queue_row(review_status="PENDING", reviewer="", reviewed_at="")
        pending["review_notes"] = ""
        pending["reviewed_candidate_fingerprint"] = ""
        pending["candidate_fingerprint"] = candidate_fingerprint(pending)
        queue = pd.DataFrame([pending], columns=QUEUE_COLUMNS)

        events = _build_verified_cash_events(
            queue,
            audit_pdf_consistency(queue),
        )

        self.assertTrue(events.empty)

    def test_tampered_verified_fingerprint_fails_closed(self) -> None:
        row = _queue_row()
        row["formal_cash_per_bond_gross"] = "109"
        queue = pd.DataFrame([row], columns=QUEUE_COLUMNS)

        with self.assertRaisesRegex(ValueError, "FINGERPRINT_MISMATCH"):
            _build_verified_cash_events(
                queue,
                audit_pdf_consistency(queue),
            )

    def test_consistency_conflict_blocks_all_verified_rows(self) -> None:
        first = _queue_row()
        second = _queue_row(
            event_id="source-event-2",
            pdf_sha256="b" * 64,
            announcement_id="announcement-2",
            event_stage="RESULT",
            announcement_date="2024-01-20",
            formal_cash_per_bond_gross="109",
            pdf_url="https://static.sse.com.cn/result.pdf",
        )
        queue = pd.DataFrame([first, second], columns=QUEUE_COLUMNS)

        with self.assertRaisesRegex(ValueError, "consistency audit"):
            _build_verified_cash_events(
                queue,
                audit_pdf_consistency(queue),
            )

    def test_same_announcement_or_pdf_cannot_promote_two_bonds(self) -> None:
        first = _queue_row()
        second = _queue_row(
            event_id="source-event-2",
            bond_code="110002",
        )
        queue = pd.DataFrame([first, second], columns=QUEUE_COLUMNS)

        with self.assertRaisesRegex(ValueError, "reuses announcement_id"):
            _build_verified_cash_events(
                queue,
                audit_pdf_consistency(queue),
            )

    def test_terminal_audit_contract_binds_csv_json_and_official_identity(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            terminal_path = root / "terminal.csv"
            _terminal_manifest(
                pd.DataFrame([_queue_row()], columns=QUEUE_COLUMNS)
            ).to_csv(terminal_path, index=False)
            audit_path, _ = _write_terminal_audit_contract(
                root,
                terminal_path,
            )

            manifest, payload = _load_terminal_audit_contract(
                terminal_path,
                audit_path,
            )
            self.assertEqual(len(manifest), 1)
            self.assertEqual(payload["official_identity_count"], 1)

            audit = json.loads(audit_path.read_text(encoding="utf-8"))
            audit["official_universe_binding_status"] = "UNBOUND"
            audit_path.write_text(json.dumps(audit), encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "not bound"):
                _load_terminal_audit_contract(terminal_path, audit_path)

    def test_causal_result_only_document_can_be_promoted(self) -> None:
        result = _queue_row(
            event_stage="RESULT",
            announcement_date="2024-01-19",
        )
        queue = pd.DataFrame([result], columns=QUEUE_COLUMNS)

        events = _build_verified_cash_events(
            queue,
            audit_pdf_consistency(queue),
        )

        self.assertEqual(events.iloc[0]["event_stage"], "RESULT")
        self.assertEqual(events.iloc[0]["known_at"], "2024-01-19")

    def test_pre_payment_reminder_with_complete_terms_can_be_promoted(self) -> None:
        reminder = _queue_row(
            event_stage="REMINDER",
            announcement_date="2024-01-18",
        )
        queue = pd.DataFrame([reminder], columns=QUEUE_COLUMNS)

        events = _build_verified_cash_events(
            queue,
            audit_pdf_consistency(queue),
        )

        self.assertEqual(events.iloc[0]["event_stage"], "REMINDER")
        self.assertEqual(events.iloc[0]["known_at"], "2024-01-18")
        self.assertEqual(events.iloc[0]["effective_date"], "2024-01-20")

    def test_reminder_published_on_cash_date_is_noncausal(self) -> None:
        reminder = _queue_row(
            event_stage="REMINDER",
            announcement_date="2024-01-20",
        )
        queue = pd.DataFrame([reminder], columns=QUEUE_COLUMNS)
        audit = audit_pdf_consistency(queue)

        self.assertIn("STAGE_DATE_INCONSISTENT", audit.iloc[0]["audit_reasons"])
        audit.loc[0, "audit_status"] = "READY_SINGLE_DOCUMENT_MANUAL_REVIEW"
        audit.loc[0, "audit_reasons"] = ""

        with self.assertRaisesRegex(
            ValueError,
            "NONCAUSAL_EFFECTIVE_DATE",
        ):
            _build_verified_cash_events(
                queue,
                audit,
            )

    def test_result_published_on_cash_date_is_noncausal(self) -> None:
        result = _queue_row(
            event_stage="RESULT",
            announcement_date="2024-01-20",
        )
        queue = pd.DataFrame([result], columns=QUEUE_COLUMNS)

        with self.assertRaisesRegex(
            ValueError,
            "NONCAUSAL_EFFECTIVE_DATE",
        ):
            _build_verified_cash_events(
                queue,
                audit_pdf_consistency(queue),
            )

    def test_implementation_published_on_cash_date_is_noncausal(self) -> None:
        implementation = _queue_row(announcement_date="2024-01-20")
        queue = pd.DataFrame([implementation], columns=QUEUE_COLUMNS)
        audit = audit_pdf_consistency(queue)
        audit.loc[0, "audit_status"] = "READY_SINGLE_DOCUMENT_MANUAL_REVIEW"
        audit.loc[0, "audit_reasons"] = ""

        with self.assertRaisesRegex(ValueError, "NONCAUSAL_EFFECTIVE_DATE"):
            _build_verified_cash_events(queue, audit)

    def test_missing_personal_net_cash_fails_closed(self) -> None:
        row = _queue_row(formal_cash_per_bond_personal_net="")
        queue = pd.DataFrame([row], columns=QUEUE_COLUMNS)

        with self.assertRaisesRegex(
            ValueError,
            "MISSING_OR_INVALID_PERSONAL_NET_AMOUNT",
        ):
            _build_verified_cash_events(
                queue,
                audit_pdf_consistency(queue),
            )

    def test_stale_parser_version_fails_closed(self) -> None:
        row = _queue_row(parser_version="official_pdf_v7")
        queue = pd.DataFrame([row], columns=QUEUE_COLUMNS)

        with self.assertRaisesRegex(ValueError, "STALE_PARSER_VERSION"):
            _build_verified_cash_events(
                queue,
                audit_pdf_consistency(queue),
            )

    def test_result_published_after_cash_date_is_noncausal(self) -> None:
        result = _queue_row(
            event_stage="RESULT",
            announcement_date="2024-01-21",
        )
        queue = pd.DataFrame([result], columns=QUEUE_COLUMNS)

        with self.assertRaisesRegex(
            ValueError,
            "NONCAUSAL_EFFECTIVE_DATE",
        ):
            _build_verified_cash_events(
                queue,
                audit_pdf_consistency(queue),
            )

    def test_payment_date_is_used_when_delist_date_differs(self) -> None:
        row = _queue_row(
            payment_date="2024-01-20",
            delist_date="2024-01-21",
        )
        queue = pd.DataFrame([row], columns=QUEUE_COLUMNS)

        events = _build_verified_cash_events(
            queue,
            audit_pdf_consistency(queue),
        )

        self.assertEqual(events.iloc[0]["effective_date"], "2024-01-20")
        self.assertEqual(
            events.iloc[0]["match_method"],
            VERIFIED_CASH_MATCH_METHOD,
        )

    def test_delist_date_without_payment_date_cannot_be_promoted(self) -> None:
        row = _queue_row(payment_date="", delist_date="2024-01-21")
        queue = pd.DataFrame([row], columns=QUEUE_COLUMNS)

        with self.assertRaisesRegex(ValueError, "MISSING_PAYMENT_DATE"):
            _build_verified_cash_events(
                queue,
                audit_pdf_consistency(queue),
            )

    def test_untrusted_pdf_host_cannot_be_promoted(self) -> None:
        for url in (
            "https://example.test/official.pdf",
            "https://static.sse.com.cn/announcement.html",
        ):
            with self.subTest(url=url):
                row = _queue_row(pdf_url=url)
                queue = pd.DataFrame([row], columns=QUEUE_COLUMNS)

                with self.assertRaisesRegex(ValueError, "INVALID_PDF_URL"):
                    _build_verified_cash_events(
                        queue,
                        audit_pdf_consistency(queue),
                    )

    def test_metadata_does_not_fall_back_to_unrelated_same_bond_notice(self) -> None:
        row = _queue_row(announcement_id="not-in-history")
        queue = pd.DataFrame([row], columns=QUEUE_COLUMNS)

        events = _build_verified_cash_events(
            queue,
            audit_pdf_consistency(queue),
            _history(),
        )

        self.assertEqual(events.iloc[0]["bond_name"], "")
        self.assertEqual(events.iloc[0]["source_stock_code"], "")

    def test_promotion_requires_hash_bound_official_pdf_cache(self) -> None:
        queue = pd.DataFrame([_queue_row()], columns=QUEUE_COLUMNS)
        events = _build_verified_cash_events(
            queue,
            audit_pdf_consistency(queue),
        )
        with tempfile.TemporaryDirectory() as temporary:
            cache_dir = Path(temporary) / "official_pdf_sha256"
            with self.assertRaisesRegex(RuntimeError, "missing or corrupt"):
                _official_pdf_sources(events, cache_dir)

            path = pdf_cache_path(TEST_PDF_HASH, cache_dir)
            path.parent.mkdir(parents=True)
            path.write_bytes(TEST_PDF_BYTES)
            sources = _official_pdf_sources(events, cache_dir)

        self.assertEqual(len(sources), 1)
        self.assertEqual(sources[0]["sha256"], TEST_PDF_HASH)

    def test_loader_appends_valid_sidecar_and_rejects_tampering(self) -> None:
        queue = pd.DataFrame([
            _queue_row(
                event_stage="REMINDER",
                reviewed_at="2026-07-31T20:00:00+08:00",
            )
        ], columns=QUEUE_COLUMNS)
        events = _build_verified_cash_events(
            queue,
            audit_pdf_consistency(queue),
            _history(),
        )
        terminal_manifest = _terminal_manifest(queue)
        pdf_extracts = _pdf_extracts(queue)
        source_integrity = _review_queue_source_integrity(
            terminal_manifest,
            pdf_extracts,
            queue,
        )
        self.assertTrue(source_integrity["complete"])
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            history_path = root / "history.csv"
            coverage_path = root / "coverage.json"
            raw_path = root / "raw.csv"
            queue_path = root / "queue.csv"
            pdf_path = root / "pdf.csv"
            terminal_path = root / "terminal.csv"
            event_path = root / VERIFIED_CASH_EVENT_PATH.name
            manifest_path = root / VERIFIED_CASH_MANIFEST_PATH.name
            pdf_cache_dir = root / "official_pdf_sha256"
            official_pdf_path = pdf_cache_path(TEST_PDF_HASH, pdf_cache_dir)
            official_pdf_path.parent.mkdir(parents=True)
            official_pdf_path.write_bytes(TEST_PDF_BYTES)
            _history().to_csv(history_path, index=False)
            coverage_path.write_text('{"complete": true}', encoding="utf-8")
            raw_path.write_text("raw-source\n", encoding="utf-8")
            queue.to_csv(queue_path, index=False)
            pdf_extracts.to_csv(pdf_path, index=False)
            terminal_manifest.to_csv(terminal_path, index=False)
            terminal_json_path, identity_source = _write_terminal_audit_contract(
                root,
                terminal_path,
            )
            events.to_csv(event_path, index=False)
            manifest = {
                "schema_version": VERIFIED_CASH_SCHEMA_VERSION,
                "event_count": 1,
                "bond_count": 1,
                "output_sha256": _sha256(event_path),
                "inputs": {
                    "corporate_action_history": {
                        "path": str(history_path.resolve()),
                        "sha256": _sha256(history_path),
                    },
                    "corporate_action_coverage": {
                        "path": str(coverage_path.resolve()),
                        "sha256": _sha256(coverage_path),
                    },
                    "raw_corporate_action_history": {
                        "path": str(raw_path.resolve()),
                        "sha256": _sha256(raw_path),
                    },
                    "review_queue": {
                        "path": str(queue_path.resolve()),
                        "sha256": _sha256(queue_path),
                    },
                    "terminal_manifest": {
                        "path": str(terminal_path.resolve()),
                        "sha256": _sha256(terminal_path),
                    },
                    "terminal_manifest_json": {
                        "path": str(terminal_json_path.resolve()),
                        "sha256": _sha256(terminal_json_path),
                    },
                    "official_listing_identity": identity_source,
                    "pdf_extract_files": [{
                        "path": str(pdf_path.resolve()),
                        "sha256": _sha256(pdf_path),
                    }],
                    "official_pdf_files": [{
                        "path": str(official_pdf_path.resolve()),
                        "sha256": _sha256(official_pdf_path),
                    }],
                },
                "review_queue_source_integrity": source_integrity,
            }
            manifest_path.write_text(
                json.dumps(manifest), encoding="utf-8"
            )

            loaded = load_history(
                path=history_path,
                include_verified_cash=True,
                verified_cash_path=event_path,
                verified_cash_manifest_path=manifest_path,
            )
            self.assertEqual(len(loaded), 2)
            self.assertEqual(
                loaded.iloc[-1]["action"],
                "CASH_SETTLE",
            )
            duplicated_events = pd.concat([events, events], ignore_index=True)
            duplicated_events.loc[1, "event_id"] = "verified_cash:source-event-2"
            duplicated_events.loc[1, "bond_code"] = "110002"
            duplicated_events.to_csv(event_path, index=False)
            duplicated_manifest = dict(manifest)
            duplicated_manifest["event_count"] = 2
            duplicated_manifest["bond_count"] = 2
            duplicated_manifest["output_sha256"] = _sha256(event_path)
            manifest_path.write_text(
                json.dumps(duplicated_manifest), encoding="utf-8"
            )
            with self.assertRaisesRegex(RuntimeError, "duplicate identities"):
                load_history(
                    path=history_path,
                    include_verified_cash=True,
                    verified_cash_path=event_path,
                    verified_cash_manifest_path=manifest_path,
                )
            events.to_csv(event_path, index=False)
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            official_pdf_path.write_bytes(b"%PDF-tampered")
            with self.assertRaisesRegex(RuntimeError, "official PDF file"):
                load_history(
                    path=history_path,
                    include_verified_cash=True,
                    verified_cash_path=event_path,
                    verified_cash_manifest_path=manifest_path,
                )
            official_pdf_path.write_bytes(TEST_PDF_BYTES)
            with exclusive_artifact_lock(event_path):
                with self.assertRaisesRegex(
                    RuntimeError,
                    "already being updated",
                ):
                    load_history(
                        path=history_path,
                        include_verified_cash=True,
                        verified_cash_path=event_path,
                        verified_cash_manifest_path=manifest_path,
                    )

            empty_events = events.iloc[0:0].copy()
            empty_events.to_csv(event_path, index=False)
            empty_manifest = dict(manifest)
            empty_manifest["event_count"] = 0
            empty_manifest["bond_count"] = 0
            empty_manifest["output_sha256"] = _sha256(event_path)
            manifest_path.write_text(
                json.dumps(empty_manifest), encoding="utf-8"
            )
            with self.assertRaisesRegex(RuntimeError, "official PDF files"):
                load_history(
                    path=history_path,
                    include_verified_cash=True,
                    verified_cash_path=event_path,
                    verified_cash_manifest_path=manifest_path,
                )
            events.to_csv(event_path, index=False)
            manifest_path.write_text(
                json.dumps(manifest), encoding="utf-8"
            )

            coverage_path.write_text('{"complete": false}', encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "history coverage"):
                load_history(
                    path=history_path,
                    include_verified_cash=True,
                    verified_cash_path=event_path,
                    verified_cash_manifest_path=manifest_path,
                )
            coverage_path.write_text('{"complete": true}', encoding="utf-8")

            raw_path.write_text("changed-raw-source\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "raw history"):
                load_history(
                    path=history_path,
                    include_verified_cash=True,
                    verified_cash_path=event_path,
                    verified_cash_manifest_path=manifest_path,
                )
            raw_path.write_text("raw-source\n", encoding="utf-8")

            promoted_terminal = terminal_manifest.copy()
            promoted_terminal["source_gap_class"] = promoted_terminal[
                "gap_class"
            ]
            promoted_terminal["source_priority"] = promoted_terminal[
                "priority"
            ]
            promoted_terminal["gap_class"] = (
                "EXECUTABLE_CASH_EVIDENCE_PRESENT"
            )
            promoted_terminal["priority"] = "9"
            promoted_terminal.to_csv(terminal_path, index=False)
            with self.assertRaisesRegex(RuntimeError, "terminal manifest"):
                load_history(
                    path=history_path,
                    include_verified_cash=True,
                    verified_cash_path=event_path,
                    verified_cash_manifest_path=manifest_path,
                )

            added_target = promoted_terminal.copy()
            added_target.loc[len(added_target)] = {
                "bond_code": "110002",
                "gap_class": "FORMAL_EXIT_BODY_CASH_REQUIRED",
                "priority": "1",
                "source_gap_class": "FORMAL_EXIT_BODY_CASH_REQUIRED",
                "source_priority": "1",
            }
            added_target.to_csv(terminal_path, index=False)
            with self.assertRaisesRegex(RuntimeError, "terminal manifest"):
                load_history(
                    path=history_path,
                    include_verified_cash=True,
                    verified_cash_path=event_path,
                    verified_cash_manifest_path=manifest_path,
                )
            promoted_terminal.to_csv(terminal_path, index=False)

            changed_terminal = terminal_manifest.copy()
            changed_terminal["gap_class"] = "NO_OFFICIAL_EVENT_MATCH"
            changed_terminal.to_csv(terminal_path, index=False)
            with self.assertRaisesRegex(RuntimeError, "terminal manifest"):
                load_history(
                    path=history_path,
                    include_verified_cash=True,
                    verified_cash_path=event_path,
                    verified_cash_manifest_path=manifest_path,
                )
            terminal_manifest.to_csv(terminal_path, index=False)

            queue_path.write_text("tampered\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "source changed"):
                load_history(
                    path=history_path,
                    include_verified_cash=True,
                    verified_cash_path=event_path,
                    verified_cash_manifest_path=manifest_path,
                )


if __name__ == "__main__":
    unittest.main()
