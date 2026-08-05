from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from src.data.audit_terminal_evidence import (
    ACCOUNT_DEPENDENT_GAP,
    STAGED_RECOVERY_GAP,
    VERIFIED_CASH_BASIS,
    VERIFIED_CASH_EVIDENCE_LEVEL,
    _read_pdf_extracts,
    _read_review_events,
    build_terminal_manifest,
)
from src.data.build_terminal_account_dependent_recovery import (
    EVIDENCE_STATUS,
    SOURCE_COLUMNS as ACCOUNT_SOURCE_COLUMNS,
    build_account_dependent_recovery,
)
from src.data.build_terminal_staged_recovery import (
    ACCOUNT_DEPENDENCY as STAGED_ACCOUNT_DEPENDENCY,
    EVIDENCE_STATUS as STAGED_EVIDENCE_STATUS,
    REMAINING_STATUS as STAGED_REMAINING_STATUS,
    SOURCE_COLUMNS as STAGED_SOURCE_COLUMNS,
    build_staged_recovery,
)
from src.data.corporate_actions import VERIFIED_CASH_EVENT_PREFIX
from src.data.build_terminal_review_queue import (
    QUEUE_COLUMNS,
    candidate_fingerprint,
)
from src.data.extract_corporate_action_pdf import (
    PARSER_VERSION,
    PDF_EXTRACT_COLUMNS,
)
from src.data.fetch_corporate_action_history import EVENT_COLUMNS


def _daily() -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=20, freq="B")
    rows = []
    for day in dates[:5]:
        rows.append({"date": day, "bond_code": "110001", "close": 80.0})
    for day in dates:
        rows.append({"date": day, "bond_code": "110002", "close": 100.0})
    return pd.DataFrame(rows)


def _event(**overrides) -> pd.DataFrame:
    row = {column: "" for column in EVENT_COLUMNS}
    row.update({
        "event_id": "e1",
        "announcement_id": "a1",
        "bond_code": "110001",
        "event_type": "OFFICIAL_MATURITY_REDEMPTION",
        "event_stage": "IMPLEMENTATION",
        "action": "EXIT_BLOCK_BUY",
        "known_at": "2024-01-05",
        "match_state": "MATCHED",
        "status": "ACTIVE",
    })
    row.update(overrides)
    return pd.DataFrame([row], columns=EVENT_COLUMNS)


def _verified_queue(**overrides) -> pd.DataFrame:
    row = {column: "" for column in QUEUE_COLUMNS}
    row.update({
        "event_id": "e1",
        "announcement_id": "a1",
        "bond_code": "110001",
        "event_type": "OFFICIAL_MATURITY_REDEMPTION",
        "event_stage": "IMPLEMENTATION",
        "candidate_kind": "FORMAL_REDEMPTION",
        "announcement_date": "2024-01-05",
        "pdf_sha256": "a" * 64,
        "pdf_url": "https://example.test/official.pdf",
        "payment_date": "2024-01-20",
        "formal_cash_per_bond_gross": "108.0",
        "cash_basis": "PDF_BODY_GROSS",
        "parser_version": PARSER_VERSION,
        "parse_status": "PARSED_NEEDS_REVIEW",
        "review_status": "VERIFIED",
        "reviewer": "reviewer-a",
        "reviewed_at": "2026-07-31T12:00:00",
    })
    row.update(overrides)
    fingerprint = candidate_fingerprint(row)
    row["candidate_fingerprint"] = fingerprint
    row["reviewed_candidate_fingerprint"] = fingerprint
    return pd.DataFrame([row], columns=QUEUE_COLUMNS)


def _staged_evidence() -> pd.DataFrame:
    row = {column: "" for column in STAGED_SOURCE_COLUMNS}
    row.update({
        "bond_code": "110001",
        "bond_name": "Staged CB",
        "stage_number": "1",
        "arrangement_announcement_id": "arrangement-1",
        "arrangement_known_at": "2024-01-05",
        "arrangement_title": "stage arrangement",
        "arrangement_url": "https://static.cninfo.com.cn/finalpage/2024-01-05/a.PDF",
        "arrangement_pdf_sha256": "c" * 64,
        "completion_announcement_id": "completion-1",
        "completion_known_at": "2024-01-08",
        "completion_title": "stage completion",
        "completion_url": "https://static.cninfo.com.cn/finalpage/2024-01-08/b.PDF",
        "completion_pdf_sha256": "d" * 64,
        "payment_date": "2024-01-08",
        "allocation_basis_bonds": "1000",
        "repay_one_per_bonds": "10",
        "minimum_repaid_bonds": "1",
        "nominal_per_bond_cny": "100",
        "stage_funding_cny_including_fees": "10000",
        "remaining_principal_status": STAGED_REMAINING_STATUS,
        "account_dependency": STAGED_ACCOUNT_DEPENDENCY,
        "rights_restriction_terms": "FROZEN_BONDS_MAY_REMAIN_UNPAID",
        "evidence_status": STAGED_EVIDENCE_STATUS,
        "reviewer": "reviewer",
        "reviewed_at": "2026-08-02T11:10:00+08:00",
        "review_notes": "Partial staged payment; no universal terminal value.",
    })
    return build_staged_recovery(
        pd.DataFrame([row], columns=STAGED_SOURCE_COLUMNS)
    )


def _pdf_from_queue(
    queue: pd.DataFrame,
    **overrides,
) -> pd.DataFrame:
    source = queue.iloc[0]
    row = {column: "" for column in PDF_EXTRACT_COLUMNS}
    row.update({
        "event_id": source["event_id"],
        "announcement_id": source["announcement_id"],
        "bond_code": source["bond_code"],
        "announcement_date": source["announcement_date"],
        "event_type": source["event_type"],
        "event_stage": source["event_stage"],
        "announcement_title": source["announcement_title"],
        "pdf_url": source["pdf_url"],
        "pdf_sha256": source["pdf_sha256"],
        "payment_date": source["payment_date"],
        "delist_date": source["delist_date"],
        "cash_per_bond_gross": source[
            "formal_cash_per_bond_gross"
        ],
        "cash_per_bond_personal_net": source[
            "formal_cash_per_bond_personal_net"
        ],
        "cash_basis": source["cash_basis"],
        "parser_version": source["parser_version"],
        "parse_status": source["parse_status"],
        "parse_notes": source["parse_notes"],
    })
    row.update(overrides)
    return pd.DataFrame([row], columns=PDF_EXTRACT_COLUMNS)


def _verified_event(
    queue: pd.DataFrame,
    **overrides,
) -> pd.DataFrame:
    row = queue.iloc[0]
    values = {
        "action": "CASH_SETTLE",
        "effective_date": "2024-01-20",
        "cash_per_bond": "108.0",
        "cash_basis": VERIFIED_CASH_BASIS,
        "source_pdf_sha256": "a" * 64,
        "review_fingerprint": row["reviewed_candidate_fingerprint"],
        "reviewer": "reviewer-a",
        "reviewed_at": "2026-07-31T12:00:00",
        "announcement_url": "https://example.test/official.pdf",
        "evidence_level": VERIFIED_CASH_EVIDENCE_LEVEL,
    }
    values.update(overrides)
    return _event(**values)


def _account_dependent_evidence() -> pd.DataFrame:
    row = {column: "" for column in ACCOUNT_SOURCE_COLUMNS}
    row.update({
        "bond_code": "110001",
        "bond_name": "测试转债",
        "announcement_id": "a1",
        "known_at": "2024-01-05",
        "announcement_title": "重整清偿公告",
        "announcement_url": "https://static.cninfo.com.cn/finalpage/test/a1.PDF",
        "pdf_sha256": "a" * 64,
        "aggregation_scope": "PER_CREDITOR",
        "cash_threshold_cny": "100000",
        "small_claim_cash_per_bond": "100.14",
        "small_claim_rule": "FULL_CASH_UP_TO_THRESHOLD",
        "excess_recovery_rule": "NON_CASH_ABOVE_THRESHOLD",
        "stock_terms": "STOCK_FOR_EXCESS",
        "cash_payment_date": "2024-01-20",
        "security_exit_date": "2024-01-20",
        "evidence_status": EVIDENCE_STATUS,
        "reviewer": "reviewer",
        "reviewed_at": "2026-08-02T10:20:00+08:00",
        "review_notes": "Account-dependent and not a universal cash price.",
    })
    return build_account_dependent_recovery(
        pd.DataFrame([row], columns=ACCOUNT_SOURCE_COLUMNS)
    )


class TerminalEvidenceAuditTest(unittest.TestCase):
    def test_review_event_sidecar_is_fail_closed(self) -> None:
        row = _event(
            status="REVIEW_ONLY",
            evidence_level="EXCHANGE_TITLE_REVIEW",
        )
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "review.csv"
            row.to_csv(path, index=False)
            loaded = _read_review_events(path)
            self.assertEqual(len(loaded), 1)

            row.loc[0, "cash_per_bond"] = "100"
            row.to_csv(path, index=False)
            with self.assertRaisesRegex(ValueError, "executable cash"):
                _read_review_events(path)

    def test_manual_official_body_event_is_review_only(self) -> None:
        row = _event(
            event_type="OFFICIAL_DELISTING",
            event_stage="RESULT",
            action="RISK_ONLY",
            status="REVIEW_ONLY",
            evidence_level="OFFICIAL_BODY_REVIEW",
        )
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "manual_review.csv"
            row.to_csv(path, index=False)
            loaded = _read_review_events(path)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(
                loaded.iloc[0]["event_type"],
                "OFFICIAL_DELISTING",
            )

    def test_manual_formal_exit_body_event_is_review_only(self) -> None:
        row = _event(
            event_type="OFFICIAL_MATURITY_REDEMPTION",
            event_stage="IMPLEMENTATION",
            action="RISK_ONLY",
            status="REVIEW_ONLY",
            evidence_level="OFFICIAL_BODY_REVIEW",
        )
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "manual_formal_review.csv"
            row.to_csv(path, index=False)
            loaded = _read_review_events(path)

        self.assertEqual(len(loaded), 1)
        self.assertEqual(loaded.iloc[0]["action"], "RISK_ONLY")
        self.assertEqual(loaded.iloc[0]["cash_per_bond"], "")

    def test_nonformal_review_event_resolves_identity_not_cash(self) -> None:
        review = _event(
            event_type="OFFICIAL_RESTRUCTURING",
            event_stage="NOTICE",
            action="RISK_ONLY",
            status="REVIEW_ONLY",
            evidence_level="OFFICIAL_BODY_REVIEW",
        )

        manifest, summary = build_terminal_manifest(
            _daily(),
            review,
            stale_sessions=10,
        )

        row = manifest.iloc[0]
        self.assertEqual(
            row["gap_class"],
            "TERMINATION_CAUSE_UNRESOLVED",
        )
        self.assertFalse(row["executable_cash_evidence"])
        self.assertEqual(summary["gate_status"], "BLOCKED_TERMINAL_DATA")

    def test_only_long_missing_bond_enters_manifest(self) -> None:
        manifest, summary = build_terminal_manifest(
            _daily(),
            pd.DataFrame(columns=EVENT_COLUMNS),
            stale_sessions=10,
        )
        self.assertEqual(manifest["bond_code"].tolist(), ["110001"])
        self.assertEqual(summary["terminal_bond_count"], 1)
        self.assertEqual(
            manifest.iloc[0]["gap_class"],
            "NO_OFFICIAL_EVENT_MATCH",
        )

    def test_pre_research_terminal_bond_is_counted_but_out_of_scope(self) -> None:
        daily = _daily()
        old = pd.DataFrame([
            {"date": "2017-01-03", "bond_code": "110000", "close": 100.0},
        ])
        manifest, summary = build_terminal_manifest(
            pd.concat([old, daily], ignore_index=True),
            pd.DataFrame(columns=EVENT_COLUMNS),
            stale_sessions=10,
            research_start="2018-09-04",
        )

        self.assertNotIn("110000", set(manifest["bond_code"]))
        self.assertEqual(summary["all_stale_price_candidate_count"], 2)
        self.assertEqual(summary["pre_research_terminal_excluded_count"], 1)
        self.assertEqual(summary["stale_price_candidate_count"], 1)

    def test_bond_outside_research_universe_is_counted_but_excluded(self) -> None:
        manifest, summary = build_terminal_manifest(
            _daily(),
            pd.DataFrame(columns=EVENT_COLUMNS),
            stale_sessions=10,
            research_codes={"110002"},
        )

        self.assertTrue(manifest.empty)
        self.assertEqual(
            summary["outside_research_universe_excluded_count"],
            1,
        )
        self.assertEqual(summary["stale_price_candidate_count"], 0)

    def test_formal_title_without_cash_stays_blocked(self) -> None:
        manifest, _ = build_terminal_manifest(
            _daily(),
            _event(),
            stale_sessions=10,
        )
        row = manifest.iloc[0]
        self.assertEqual(row["gap_class"], "FORMAL_EXIT_BODY_CASH_REQUIRED")
        self.assertFalse(row["executable_cash_evidence"])
        self.assertEqual(row["research_status"], "BLOCKED_TERMINAL_DATA")

    def test_review_only_pdf_cash_is_not_promoted(self) -> None:
        pdf = {column: "" for column in PDF_EXTRACT_COLUMNS}
        pdf.update({
            "event_id": "e1",
            "bond_code": "110001",
            "event_type": "OFFICIAL_MATURITY_REDEMPTION",
            "cash_per_bond_gross": "108.0",
            "cash_basis": "PDF_BODY_GROSS",
            "payment_date": "2024-01-20",
            "parser_version": PARSER_VERSION,
            "parse_status": "PARSED_NEEDS_REVIEW",
        })
        manifest, _ = build_terminal_manifest(
            _daily(),
            _event(),
            pd.DataFrame([pdf], columns=PDF_EXTRACT_COLUMNS),
            stale_sessions=10,
        )
        row = manifest.iloc[0]
        self.assertTrue(row["pdf_review_has_cash"])
        self.assertTrue(row["pdf_review_has_effective_date"])
        self.assertFalse(row["pdf_review_complete_candidate"])
        self.assertFalse(row["executable_cash_evidence"])

    def test_legacy_parser_output_is_not_counted_as_review_evidence(self) -> None:
        pdf = {column: "" for column in PDF_EXTRACT_COLUMNS}
        pdf.update({
            "event_id": "legacy1",
            "bond_code": "110001",
            "event_type": "OFFICIAL_MATURITY_REDEMPTION",
            "cash_per_bond_gross": "108.0",
            "payment_date": "2024-01-20",
            "pdf_sha256": "a" * 64,
            "parser_version": "legacy_parser",
            "parse_status": "PARSED_NEEDS_REVIEW",
        })

        manifest, summary = build_terminal_manifest(
            _daily(),
            _event(),
            pd.DataFrame([pdf], columns=PDF_EXTRACT_COLUMNS),
            stale_sessions=10,
        )

        row = manifest.iloc[0]
        self.assertFalse(row["pdf_review_has_cash"])
        self.assertFalse(row["pdf_review_has_effective_date"])
        self.assertFalse(row["pdf_review_complete_candidate"])
        self.assertEqual(
            summary["pdf_review_complete_candidate_bond_count"],
            0,
        )

    def test_complete_review_candidate_requires_matching_type_and_hash(self) -> None:
        wrong = {column: "" for column in PDF_EXTRACT_COLUMNS}
        wrong.update({
            "event_id": "put1",
            "bond_code": "110001",
            "event_type": "OFFICIAL_PUT",
            "put_price_per_bond": "108.0",
            "cash_per_bond_gross": "108.0",
            "cash_basis": "PDF_BODY_PUT_PRICE",
            "payment_date": "2024-01-20",
            "pdf_sha256": "a" * 64,
            "parser_version": PARSER_VERSION,
            "parse_status": "PARSED_NEEDS_REVIEW",
        })
        right = {column: "" for column in PDF_EXTRACT_COLUMNS}
        right.update({
            "event_id": "maturity1",
            "bond_code": "110001",
            "event_type": "OFFICIAL_MATURITY_REDEMPTION",
            "cash_per_bond_gross": "108.0",
            "cash_basis": "PDF_BODY_GROSS",
            "payment_date": "2024-01-20",
            "pdf_sha256": "b" * 64,
            "parser_version": PARSER_VERSION,
            "parse_status": "PARSED_NEEDS_REVIEW",
        })

        manifest, summary = build_terminal_manifest(
            _daily(),
            _event(),
            pd.DataFrame([wrong, right], columns=PDF_EXTRACT_COLUMNS),
            stale_sessions=10,
        )

        row = manifest.iloc[0]
        self.assertEqual(row["pdf_parsed_review_count"], 1)
        self.assertEqual(row["pdf_review_complete_candidate_count"], 1)
        self.assertTrue(row["pdf_review_complete_candidate"])
        self.assertEqual(
            summary["pdf_review_complete_candidate_bond_count"],
            1,
        )

    def test_putback_cash_cannot_masquerade_as_default_recovery(self) -> None:
        default = _event(
            event_type="OFFICIAL_DEFAULT",
            event_stage="NOTICE",
            action="RISK_ONLY",
        )
        pdf = {column: "" for column in PDF_EXTRACT_COLUMNS}
        pdf.update({
            "event_id": "put1",
            "bond_code": "110001",
            "event_type": "OFFICIAL_PUT",
            "put_price_per_bond": "100.6",
            "cash_per_bond_gross": "100.6",
            "cash_basis": "PDF_BODY_PUT_PRICE",
            "payment_date": "2024-01-20",
            "pdf_sha256": "a" * 64,
            "parser_version": PARSER_VERSION,
            "parse_status": "PARSED_NEEDS_REVIEW",
        })

        manifest, _ = build_terminal_manifest(
            _daily(),
            default,
            pd.DataFrame([pdf], columns=PDF_EXTRACT_COLUMNS),
            stale_sessions=10,
        )

        row = manifest.iloc[0]
        self.assertFalse(row["pdf_review_has_cash"])
        self.assertFalse(row["pdf_review_complete_candidate"])

    def test_conflicting_pdf_sidecars_fail_closed(self) -> None:
        row = {column: "" for column in PDF_EXTRACT_COLUMNS}
        row.update({
            "event_id": "event-1",
            "bond_code": "110001",
            "cash_per_bond_gross": "100.30",
        })
        changed = {**row, "cash_per_bond_gross": "1.22"}
        with tempfile.TemporaryDirectory() as temporary:
            first = Path(temporary) / "first.csv"
            second = Path(temporary) / "second.csv"
            pd.DataFrame([row], columns=PDF_EXTRACT_COLUMNS).to_csv(
                first,
                index=False,
            )
            pd.DataFrame([changed], columns=PDF_EXTRACT_COLUMNS).to_csv(
                second,
                index=False,
            )
            with mock.patch(
                "src.data.audit_terminal_evidence._pdf_extract_paths",
                return_value=[first, second],
            ):
                with self.assertRaisesRegex(
                    ValueError,
                    "conflicting event identities",
                ):
                    _read_pdf_extracts()

    def test_confirmed_cash_requires_known_and_effective_dates(self) -> None:
        queue = _verified_queue()
        confirmed = _verified_event(queue)
        manifest, summary = build_terminal_manifest(
            _daily(),
            confirmed,
            _pdf_from_queue(queue),
            review_queue=queue,
            stale_sessions=10,
        )
        row = manifest.iloc[0]
        self.assertTrue(row["executable_cash_evidence"])
        self.assertEqual(
            row["gap_class"],
            "EXECUTABLE_CASH_EVIDENCE_PRESENT",
        )
        self.assertEqual(summary["gate_status"], "READY")

    def test_promoted_cash_does_not_change_queue_candidate_identity(self) -> None:
        queue = _verified_queue(
            gap_class="IDENTITY_REVIEW_REQUIRED",
            priority="1",
            candidate_kind="IDENTITY_FORMAL_REDEMPTION",
        )
        cash = _verified_event(
            queue,
            event_id=VERIFIED_CASH_EVENT_PREFIX + "e1",
        )
        source = _event(match_state="AMBIGUOUS", status="REVIEW_ONLY")

        manifest, summary = build_terminal_manifest(
            _daily(),
            pd.concat([source, cash], ignore_index=True),
            _pdf_from_queue(queue),
            review_queue=queue,
            stale_sessions=10,
        )

        self.assertTrue(summary["review_queue_source_integrity"]["complete"])
        self.assertTrue(manifest.iloc[0]["executable_cash_evidence"])
        self.assertEqual(
            manifest.iloc[0]["source_gap_class"],
            "IDENTITY_REVIEW_REQUIRED",
        )

    def test_unverified_or_noncausal_cash_stays_blocked(self) -> None:
        queue = _verified_queue()
        base = {
            "action": "CASH_SETTLE",
            "effective_date": "2024-01-20",
            "cash_per_bond": "108.0",
            "cash_basis": VERIFIED_CASH_BASIS,
            "source_pdf_sha256": "a" * 64,
            "review_fingerprint": queue.iloc[0][
                "reviewed_candidate_fingerprint"
            ],
            "reviewer": "reviewer-a",
            "reviewed_at": "2026-07-31T12:00:00",
            "announcement_url": "https://example.test/official.pdf",
            "evidence_level": VERIFIED_CASH_EVIDENCE_LEVEL,
        }
        variants = {
            "unverified evidence": {"evidence_level": "TITLE_MATCHED"},
            "missing cash basis": {"cash_basis": ""},
            "zero cash": {"cash_per_bond": "0"},
            "missing PDF hash": {"source_pdf_sha256": ""},
            "missing review fingerprint": {"review_fingerprint": ""},
            "late knowledge": {
                "known_at": "2024-01-21",
                "effective_date": "2024-01-20",
            },
        }

        for label, changes in variants.items():
            with self.subTest(label=label):
                event = _event(**{**base, **changes})
                manifest, summary = build_terminal_manifest(
                    _daily(),
                    event,
                    _pdf_from_queue(queue),
                    review_queue=queue,
                    stale_sessions=10,
                )
                self.assertFalse(
                    manifest.iloc[0]["executable_cash_evidence"]
                )
                self.assertEqual(
                    summary["gate_status"],
                    "BLOCKED_TERMINAL_DATA",
                )

    def test_arbitrary_fingerprint_without_verified_queue_stays_blocked(
        self,
    ) -> None:
        event = _event(
            action="CASH_SETTLE",
            effective_date="2024-01-20",
            cash_per_bond="108.0",
            cash_basis=VERIFIED_CASH_BASIS,
            source_pdf_sha256="a" * 64,
            review_fingerprint="b" * 64,
            reviewer="reviewer-a",
            reviewed_at="2026-07-31T12:00:00",
            announcement_url="https://example.test/official.pdf",
            evidence_level=VERIFIED_CASH_EVIDENCE_LEVEL,
        )

        manifest, summary = build_terminal_manifest(
            _daily(),
            event,
            stale_sessions=10,
        )

        self.assertFalse(manifest.iloc[0]["executable_cash_evidence"])
        self.assertEqual(summary["gate_status"], "BLOCKED_TERMINAL_DATA")

    def test_tampered_verified_queue_fields_stay_blocked(self) -> None:
        queue = _verified_queue()
        event = _verified_event(queue)
        queue.loc[0, "formal_cash_per_bond_gross"] = "150.0"

        manifest, summary = build_terminal_manifest(
            _daily(),
            event,
            _pdf_from_queue(queue),
            review_queue=queue,
            stale_sessions=10,
        )

        self.assertFalse(manifest.iloc[0]["executable_cash_evidence"])
        self.assertEqual(summary["gate_status"], "BLOCKED_TERMINAL_DATA")

    def test_consistency_block_prevents_executable_cash(self) -> None:
        queue = _verified_queue(
            formal_cash_per_bond_gross="1.22",
        )
        event = _verified_event(
            queue,
            cash_per_bond="1.22",
        )

        manifest, summary = build_terminal_manifest(
            _daily(),
            event,
            _pdf_from_queue(queue),
            review_queue=queue,
            stale_sessions=10,
        )

        self.assertFalse(manifest.iloc[0]["executable_cash_evidence"])
        self.assertEqual(summary["gate_status"], "BLOCKED_TERMINAL_DATA")

    def test_missing_conflicting_source_row_blocks_executable_cash(
        self,
    ) -> None:
        queue = _verified_queue()
        event = _verified_event(queue)
        first = _pdf_from_queue(queue)
        second = _pdf_from_queue(
            queue,
            event_id="e2",
            pdf_sha256="c" * 64,
            event_stage="RESULT",
            announcement_date="2024-01-21",
            cash_per_bond_gross="109.0",
            payment_date="2024-01-22",
        )

        manifest, summary = build_terminal_manifest(
            _daily(),
            event,
            pd.concat([first, second], ignore_index=True),
            review_queue=queue,
            stale_sessions=10,
        )

        self.assertFalse(manifest.iloc[0]["executable_cash_evidence"])
        integrity = summary["review_queue_source_integrity"]
        self.assertFalse(integrity["complete"])
        self.assertEqual(integrity["missing_candidate_count"], 1)

    def test_case_variant_duplicate_source_key_blocks_executable_cash(
        self,
    ) -> None:
        queue = _verified_queue()
        duplicate = queue.iloc[0].copy()
        duplicate["pdf_sha256"] = str(duplicate["pdf_sha256"]).upper()
        duplicate_fingerprint = candidate_fingerprint(duplicate)
        duplicate["candidate_fingerprint"] = duplicate_fingerprint
        duplicate["reviewed_candidate_fingerprint"] = duplicate_fingerprint
        duplicated_queue = pd.concat(
            [queue, duplicate.to_frame().T],
            ignore_index=True,
        )

        manifest, summary = build_terminal_manifest(
            _daily(),
            _verified_event(queue),
            _pdf_from_queue(queue),
            review_queue=duplicated_queue,
            stale_sessions=10,
        )

        self.assertFalse(manifest.iloc[0]["executable_cash_evidence"])
        integrity = summary["review_queue_source_integrity"]
        self.assertFalse(integrity["complete"])
        self.assertTrue(integrity["duplicate_candidate_keys"])
        self.assertEqual(integrity["actual_candidate_count"], 2)
        self.assertEqual(integrity["actual_unique_candidate_count"], 1)

    def test_default_event_is_highest_manual_priority(self) -> None:
        default = _event(
            event_type="OFFICIAL_DEFAULT",
            event_stage="NOTICE",
            action="RISK_ONLY",
        )
        manifest, _ = build_terminal_manifest(
            _daily(),
            default,
            stale_sessions=10,
        )
        row = manifest.iloc[0]
        self.assertEqual(row["gap_class"], "DEFAULT_RECOVERY_MANUAL")
        self.assertEqual(row["priority"], 0)

    def test_later_formal_exit_supersedes_older_default_warning(self) -> None:
        default = _event(
            event_id="default",
            event_type="OFFICIAL_DEFAULT",
            event_stage="REMINDER",
            action="RISK_ONLY",
            known_at="2024-01-04",
        )
        formal = _event(
            event_id="formal",
            event_type="OFFICIAL_MATURITY_REDEMPTION",
            event_stage="IMPLEMENTATION",
            action="EXIT_BLOCK_BUY",
            known_at="2024-01-05",
        )

        manifest, _ = build_terminal_manifest(
            _daily(),
            pd.concat([default, formal], ignore_index=True),
            stale_sessions=10,
        )

        row = manifest.iloc[0]
        self.assertIn("OFFICIAL_DEFAULT", row["active_event_types"])
        self.assertEqual(row["gap_class"], "FORMAL_EXIT_BODY_CASH_REQUIRED")

    def test_later_or_tied_default_still_blocks_formal_exit(self) -> None:
        formal = _event(
            event_id="formal",
            event_type="OFFICIAL_MATURITY_REDEMPTION",
            event_stage="IMPLEMENTATION",
            action="EXIT_BLOCK_BUY",
            known_at="2024-01-05",
        )
        for known_at in ("2024-01-05", "2024-01-06", ""):
            with self.subTest(known_at=known_at):
                default = _event(
                    event_id="default",
                    event_type="OFFICIAL_DEFAULT",
                    event_stage="NOTICE",
                    action="RISK_ONLY",
                    known_at=known_at,
                )
                manifest, _ = build_terminal_manifest(
                    _daily(),
                    pd.concat([formal, default], ignore_index=True),
                    stale_sessions=10,
                )
                self.assertEqual(
                    manifest.iloc[0]["gap_class"],
                    "DEFAULT_RECOVERY_MANUAL",
                )

    def test_account_dependent_recovery_is_structured_but_still_blocked(self) -> None:
        default = _event(
            event_type="OFFICIAL_DEFAULT",
            event_stage="IMPLEMENTATION",
            action="RISK_ONLY",
        )
        manifest, summary = build_terminal_manifest(
            _daily(),
            default,
            account_dependent_recovery=_account_dependent_evidence(),
            stale_sessions=10,
        )
        row = manifest.iloc[0]
        self.assertEqual(row["gap_class"], ACCOUNT_DEPENDENT_GAP)
        self.assertTrue(row["account_dependent_recovery_evidence"])
        self.assertFalse(row["executable_cash_evidence"])
        self.assertEqual(row["research_status"], "BLOCKED_TERMINAL_DATA")
        self.assertEqual(summary["account_dependent_recovery_bond_count"], 1)
        self.assertEqual(
            summary[
                "account_dependent_cash_tier_conditionally_usable_bond_count"
            ],
            1,
        )
        self.assertEqual(summary["gate_status"], "BLOCKED_TERMINAL_DATA")

    def test_staged_recovery_is_structured_but_still_blocked(self) -> None:
        default = _event(
            event_type="OFFICIAL_DEFAULT",
            event_stage="IMPLEMENTATION",
            action="RISK_ONLY",
        )
        manifest, summary = build_terminal_manifest(
            _daily(),
            default,
            staged_recovery=_staged_evidence(),
            stale_sessions=10,
        )
        row = manifest.iloc[0]
        self.assertEqual(row["gap_class"], STAGED_RECOVERY_GAP)
        self.assertTrue(row["staged_partial_recovery_evidence"])
        self.assertFalse(row["executable_cash_evidence"])
        self.assertEqual(row["research_status"], "BLOCKED_TERMINAL_DATA")
        self.assertEqual(summary["staged_partial_recovery_bond_count"], 1)
        self.assertEqual(summary["gate_status"], "BLOCKED_TERMINAL_DATA")

    def test_review_formal_exit_takes_priority_over_old_active_put(self) -> None:
        active_put = _event(
            event_id="put",
            event_type="OFFICIAL_PUT",
            event_stage="RESULT",
            action="RISK_ONLY",
        )
        review_exit = _event(
            event_id="redeem",
            event_type="OFFICIAL_REDEEM",
            event_stage="RESULT",
            action="EXIT_BLOCK_BUY",
            match_state="AMBIGUOUS",
            status="REVIEW_ONLY",
        )

        manifest, _ = build_terminal_manifest(
            _daily(),
            pd.concat([active_put, review_exit], ignore_index=True),
            stale_sessions=10,
        )

        self.assertEqual(
            manifest.iloc[0]["gap_class"],
            "IDENTITY_REVIEW_REQUIRED",
        )


if __name__ == "__main__":
    unittest.main()
