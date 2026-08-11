from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from src.data import corporate_actions
from src.data.audit_terminal_evidence import (
    ACCOUNT_DEPENDENT_GAP,
    STAGED_RECOVERY_GAP,
    VERIFIED_CASH_EVIDENCE_LEVEL,
    _file_sha256,
    _identity_set_sha256,
    _load_official_identity,
    _publish_terminal_outputs,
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
from src.data.corporate_actions import (
    VERIFIED_CASH_EVENT_PREFIX,
    VERIFIED_CASH_MATCH_METHOD,
)
from src.data.build_terminal_review_queue import (
    QUEUE_COLUMNS,
    candidate_fingerprint,
)
from src.data.extract_corporate_action_pdf import (
    PARSER_VERSION,
    PDF_EXTRACT_COLUMNS,
)
from src.data.fetch_corporate_action_history import EVENT_COLUMNS
from src.data.file_lock import exclusive_artifact_lock
from src.data.terminal_cash_date_resolutions import (
    RESOLUTION_COLUMNS,
    SPECS,
)


def _daily() -> pd.DataFrame:
    dates = pd.date_range("2024-01-01", periods=20, freq="B")
    rows = []
    for day in dates[:5]:
        rows.append({"date": day, "bond_code": "110001", "close": 80.0})
    for day in dates:
        rows.append({"date": day, "bond_code": "110002", "close": 100.0})
    return pd.DataFrame(rows)


def _official_identity(*codes: str) -> pd.DataFrame:
    rows = []
    for index, code in enumerate(codes, start=1):
        rows.append({
            "exchange": "SSE" if code.startswith("11") else "SZSE",
            "bond_code": code,
            "announcement_id": f"official-{index}",
            "parsed_list_date": "2023-01-03",
            "pdf_sha256": f"{index:x}" * 64,
            "verification_state": "VERIFIED_LISTING_IDENTITY",
        })
    return pd.DataFrame(rows)


def _research_panel(*codes: str) -> pd.DataFrame:
    return pd.DataFrame([
        {"date": "2024-01-03", "bond_code": code, "double_low": 120.0}
        for code in codes
    ])


def _write_identity_pair(
    directory: Path,
    identity: pd.DataFrame,
    *,
    complete_through: str = "2024-01-31",
    parser_version: str = "official_cb_listing_identity_v2",
) -> tuple[Path, Path]:
    csv_path = directory / "official_identity.csv"
    json_path = directory / "official_identity.json"
    identity.to_csv(csv_path, index=False)
    csv_hash = hashlib.sha256(csv_path.read_bytes()).hexdigest()
    manifest = {
        "status": "PASSED",
        "source_family": "SSE_SZSE_OFFICIAL",
        "parser_version": parser_version,
        "exclusive_run_lock": True,
        "strict_pagination_and_count_checks": True,
        "complete_through": complete_through,
        "failed_window_count": 0,
        "malformed_announcement_count": 0,
        "parse_failure_count": 0,
        "listing_date_conflict_count": 0,
        "missing_official_codes": [],
        "official_codes_missing_target": [],
        "unresolved_duplicate_identity_codes": [],
        "unresolved_listing_date_resolution_codes": [],
        "verified_row_count": len(identity),
        "target_identity_count": len(identity),
        "official_identity_count": len(identity),
        "identity_set_sha256": _identity_set_sha256(
            set(identity["bond_code"].astype(str))
        ),
        "csv_sha256": csv_hash,
    }
    json_path.write_text(json.dumps(manifest), encoding="utf-8")
    return csv_path, json_path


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
        "pdf_url": "https://static.sse.com.cn/official.pdf",
        "payment_date": "2024-01-20",
        "formal_cash_per_bond_gross": "108.0",
        "formal_cash_per_bond_personal_net": "107.8",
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
        "cash_per_bond": "107.8",
        "cash_basis": corporate_actions.VERIFIED_CASH_BASIS,
        "match_method": VERIFIED_CASH_MATCH_METHOD,
        "source_pdf_sha256": "a" * 64,
        "review_fingerprint": row["reviewed_candidate_fingerprint"],
        "reviewer": "reviewer-a",
        "reviewed_at": "2026-07-31T12:00:00",
        "announcement_url": "https://static.sse.com.cn/official.pdf",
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

    def test_official_bond_missing_whole_daily_file_is_a_blocking_row(self) -> None:
        manifest, summary = build_terminal_manifest(
            _daily(),
            pd.DataFrame(columns=EVENT_COLUMNS),
            stale_sessions=10,
            official_identity=_official_identity("110001", "110002", "110003"),
            research_panel=_research_panel("110001", "110002"),
        )

        missing = manifest.set_index("bond_code").loc["110003"]
        self.assertEqual(missing["gap_class"], "LOCAL_DAILY_HISTORY_MISSING")
        self.assertEqual(missing["market_end_state"], "DATA_COVERAGE_UNRESOLVED")
        self.assertFalse(missing["executable_cash_evidence"])
        self.assertEqual(summary["official_identity_count"], 3)
        self.assertEqual(summary["terminal_bond_count"], 1)
        self.assertEqual(summary["manifest_row_count"], 2)
        self.assertEqual(summary["coverage_blocker_count"], 1)
        self.assertEqual(
            summary["coverage_gap_counts"]["LOCAL_DAILY_HISTORY_MISSING"],
            1,
        )
        self.assertEqual(summary["gate_status"], "BLOCKED_TERMINAL_DATA")

    def test_official_bond_missing_whole_double_low_history_is_blocked(self) -> None:
        manifest, summary = build_terminal_manifest(
            _daily(),
            pd.DataFrame(columns=EVENT_COLUMNS),
            stale_sessions=10,
            official_identity=_official_identity("110001", "110002"),
            research_panel=_research_panel("110002"),
        )

        row = manifest.set_index("bond_code").loc["110001"]
        self.assertEqual(row["gap_class"], "DOUBLE_LOW_HISTORY_MISSING")
        self.assertEqual(row["double_low_row_count"], 0)
        self.assertEqual(summary["terminal_bond_count"], 0)
        self.assertEqual(summary["coverage_blocker_count"], 1)
        self.assertEqual(summary["gate_status"], "BLOCKED_TERMINAL_DATA")

    def test_local_bond_absent_from_official_identity_fails_closed(self) -> None:
        manifest, summary = build_terminal_manifest(
            _daily(),
            pd.DataFrame(columns=EVENT_COLUMNS),
            stale_sessions=10,
            official_identity=_official_identity("110001"),
            research_panel=_research_panel("110001", "110002"),
        )

        row = manifest.set_index("bond_code").loc["110002"]
        self.assertEqual(
            row["gap_class"],
            "OFFICIAL_IDENTITY_MISSING_FOR_LOCAL_HISTORY",
        )
        self.assertFalse(row["official_identity_present"])
        self.assertEqual(summary["coverage_blocker_count"], 1)
        self.assertEqual(summary["gate_status"], "BLOCKED_TERMINAL_DATA")

    def test_non_cb_daily_contamination_without_finite_score_is_not_identity_gap(
        self,
    ) -> None:
        panel = _research_panel("110001", "110002")
        panel = pd.concat(
            [
                panel,
                pd.DataFrame([{
                    "date": "2024-01-03",
                    "bond_code": "115003",
                    "double_low": float("nan"),
                }]),
            ],
            ignore_index=True,
        )
        daily = pd.concat(
            [
                _daily(),
                pd.DataFrame([{
                    "date": "2024-01-03",
                    "bond_code": "115003",
                    "close": 100.0,
                }]),
            ],
            ignore_index=True,
        )

        manifest, summary = build_terminal_manifest(
            daily,
            pd.DataFrame(columns=EVENT_COLUMNS),
            stale_sessions=10,
            official_identity=_official_identity("110001", "110002"),
            research_panel=panel,
        )

        self.assertNotIn("115003", set(manifest["bond_code"]))
        row = {
            item["bond_code"]: item
            for item in summary["official_universe_coverage"]
        }["115003"]
        self.assertEqual(row["coverage_status"], "LOCAL_NON_RESEARCH_INSTRUMENT")
        self.assertEqual(summary["coverage_blocker_count"], 0)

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
        self.assertEqual(summary["gate_status"], "BLOCKED_TERMINAL_DATA")

    def test_bound_complete_denominator_can_be_ready(self) -> None:
        queue = _verified_queue()
        confirmed = _verified_event(queue)
        manifest, summary = build_terminal_manifest(
            _daily(),
            confirmed,
            _pdf_from_queue(queue),
            review_queue=queue,
            stale_sessions=10,
            official_identity=_official_identity("110001", "110002"),
            research_panel=_research_panel("110001", "110002"),
        )

        self.assertEqual(manifest["bond_code"].tolist(), ["110001"])
        self.assertEqual(summary["official_universe_binding_status"], "BOUND")
        self.assertEqual(summary["coverage_blocker_count"], 0)
        self.assertEqual(summary["gate_status"], "READY")

    def test_gross_amount_cannot_substitute_for_personal_net_cash(self) -> None:
        queue = _verified_queue()
        gross_event = _verified_event(queue, cash_per_bond="108.0")
        manifest, summary = build_terminal_manifest(
            _daily(),
            gross_event,
            _pdf_from_queue(queue),
            review_queue=queue,
            stale_sessions=10,
            official_identity=_official_identity("110001", "110002"),
            research_panel=_research_panel("110001", "110002"),
        )

        self.assertFalse(manifest.iloc[0]["executable_cash_evidence"])
        self.assertEqual(summary["gate_status"], "BLOCKED_TERMINAL_DATA")

    def test_same_day_announcement_and_payment_is_noncausal(self) -> None:
        queue = _verified_queue(announcement_date="2024-01-20")
        event = _verified_event(queue, known_at="2024-01-20")
        manifest, summary = build_terminal_manifest(
            _daily(),
            event,
            _pdf_from_queue(queue),
            review_queue=queue,
            stale_sessions=10,
            official_identity=_official_identity("110001", "110002"),
            research_panel=_research_panel("110001", "110002"),
        )

        self.assertFalse(manifest.iloc[0]["executable_cash_evidence"])
        self.assertEqual(summary["gate_status"], "BLOCKED_TERMINAL_DATA")

    def test_hash_bound_date_resolution_reaches_the_terminal_gate(self) -> None:
        spec = SPECS[0]
        accepted = _verified_queue(
            event_id=spec.accepted_event_id,
            announcement_id="accepted-a",
            bond_code=spec.bond_code,
            gap_class="IDENTITY_REVIEW_REQUIRED",
            candidate_kind="IDENTITY_FORMAL_REDEMPTION",
            event_type="OFFICIAL_REDEEM",
            announcement_date="2020-11-26",
            payment_date=spec.accepted_observed_value,
            formal_cash_per_bond_gross="100.022",
            formal_cash_per_bond_personal_net="100.022",
            pdf_url=spec.accepted_pdf_url,
            pdf_sha256=spec.accepted_pdf_sha256,
        )
        conflicting = _verified_queue(
            event_id=spec.conflicting_event_id,
            announcement_id="conflicting-a",
            bond_code=spec.bond_code,
            gap_class="IDENTITY_REVIEW_REQUIRED",
            candidate_kind="IDENTITY_FORMAL_REDEMPTION",
            event_type="OFFICIAL_REDEEM",
            event_stage="RESULT",
            announcement_date="2020-11-28",
            payment_date=spec.conflicting_observed_value,
            delist_date=spec.conflicting_observed_value,
            formal_cash_per_bond_gross="100.022",
            formal_cash_per_bond_personal_net="100.022",
            pdf_url=spec.conflicting_pdf_url,
            pdf_sha256=spec.conflicting_pdf_sha256,
        )
        queue = pd.concat([accepted, conflicting], ignore_index=True)
        pdf_extracts = pd.concat(
            [_pdf_from_queue(accepted), _pdf_from_queue(conflicting)],
            ignore_index=True,
        )
        cash_event = _verified_event(
            accepted,
            event_id=VERIFIED_CASH_EVENT_PREFIX + spec.accepted_event_id,
            announcement_id="accepted-a",
            bond_code=spec.bond_code,
            event_type="OFFICIAL_REDEEM",
            event_stage="IMPLEMENTATION",
            known_at="2020-11-26",
            effective_date=spec.resolved_value,
            cash_per_bond="100.022",
            source_pdf_sha256=spec.accepted_pdf_sha256,
            announcement_url=spec.accepted_pdf_url,
        )
        review_event = _event(
            event_id="identity-review-source",
            announcement_id="identity-review-source",
            bond_code=spec.bond_code,
            event_type="OFFICIAL_REDEEM",
            event_stage="RESULT",
            known_at="2020-11-28",
            match_state="AMBIGUOUS",
            status="REVIEW_ONLY",
        )
        events = pd.concat([review_event, cash_event], ignore_index=True)
        resolution = {column: "" for column in RESOLUTION_COLUMNS}
        resolution.update({
            "resolution_id": spec.resolution_id,
            "bond_code": spec.bond_code,
            "resolution_field": "payment_date",
            "resolved_value": spec.resolved_value,
            "accepted_event_id": spec.accepted_event_id,
            "accepted_pdf_url": spec.accepted_pdf_url,
            "accepted_pdf_sha256": spec.accepted_pdf_sha256,
            "accepted_observed_value": spec.accepted_observed_value,
            "accepted_text_sha256": spec.accepted_text_sha256,
            "conflicting_event_id": spec.conflicting_event_id,
            "conflicting_pdf_url": spec.conflicting_pdf_url,
            "conflicting_pdf_sha256": spec.conflicting_pdf_sha256,
            "conflicting_observed_value": spec.conflicting_observed_value,
            "conflicting_text_sha256": spec.conflicting_text_sha256,
            "resolution_reason": spec.resolution_reason,
            "parser_version": "terminal_cash_date_resolution_v1",
            "verification_state": "VERIFIED_TERMINAL_PAYMENT_DATE_RESOLUTION",
        })
        daily = _daily().replace({"110001": spec.bond_code})

        blocked, _ = build_terminal_manifest(
            daily,
            events,
            pdf_extracts,
            review_queue=queue,
            stale_sessions=10,
        )
        self.assertFalse(blocked.iloc[0]["executable_cash_evidence"])

        resolved, _ = build_terminal_manifest(
            daily,
            events,
            pdf_extracts,
            review_queue=queue,
            resolutions=pd.DataFrame([resolution], columns=RESOLUTION_COLUMNS),
            stale_sessions=10,
        )
        self.assertTrue(resolved.iloc[0]["executable_cash_evidence"])
        self.assertEqual(
            resolved.iloc[0]["gap_class"],
            "EXECUTABLE_CASH_EVIDENCE_PRESENT",
        )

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
            "cash_per_bond": "107.8",
            "cash_basis": corporate_actions.VERIFIED_CASH_BASIS,
            "match_method": VERIFIED_CASH_MATCH_METHOD,
            "source_pdf_sha256": "a" * 64,
            "review_fingerprint": queue.iloc[0][
                "reviewed_candidate_fingerprint"
            ],
            "reviewer": "reviewer-a",
            "reviewed_at": "2026-07-31T12:00:00",
            "announcement_url": "https://static.sse.com.cn/official.pdf",
            "evidence_level": VERIFIED_CASH_EVIDENCE_LEVEL,
        }
        variants = {
            "unverified evidence": {"evidence_level": "TITLE_MATCHED"},
            "missing cash basis": {"cash_basis": ""},
            "wrong effective date method": {
                "match_method": "HUMAN_VERIFIED_PDF_FINGERPRINT_DELIST_DATE"
            },
            "zero cash": {"cash_per_bond": "0"},
            "missing PDF hash": {"source_pdf_sha256": ""},
            "missing review fingerprint": {"review_fingerprint": ""},
            "untrusted PDF host": {
                "announcement_url": "https://example.test/official.pdf"
            },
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
            cash_per_bond="107.8",
            cash_basis=corporate_actions.VERIFIED_CASH_BASIS,
            match_method=VERIFIED_CASH_MATCH_METHOD,
            source_pdf_sha256="a" * 64,
            review_fingerprint="b" * 64,
            reviewer="reviewer-a",
            reviewed_at="2026-07-31T12:00:00",
            announcement_url="https://static.sse.com.cn/official.pdf",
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
        queue.loc[0, "formal_cash_per_bond_personal_net"] = "150.0"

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
            formal_cash_per_bond_personal_net="1.22",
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


    def test_official_identity_pair_is_hash_bound_and_complete_through_cutoff(
        self,
    ) -> None:
        identity = _official_identity("110001", "110002")
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            csv_path, json_path = _write_identity_pair(root, identity)
            loaded, audit = _load_official_identity(
                csv_path,
                json_path,
                through="2024-01-26",
            )
            self.assertEqual(len(loaded), 2)
            self.assertEqual(audit["source_status"], "PASSED")
            self.assertEqual(
                audit["identity_set_sha256"],
                _identity_set_sha256({"110001", "110002"}),
            )

            csv_path.write_text("tampered", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "CSV hash mismatch"):
                _load_official_identity(
                    csv_path,
                    json_path,
                    through="2024-01-26",
                )

    def test_official_identity_manifest_cannot_lag_market_cutoff(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            csv_path, json_path = _write_identity_pair(
                Path(temporary),
                _official_identity("110001"),
                complete_through="2024-01-25",
            )
            with self.assertRaisesRegex(ValueError, "market cutoff"):
                _load_official_identity(
                    csv_path,
                    json_path,
                    through="2024-01-26",
                )

    def test_official_identity_rejects_old_and_unknown_parser_versions(self) -> None:
        for parser_version in (
            "official_cb_listing_identity_v1",
            "official_cb_listing_identity_v999",
        ):
            with self.subTest(parser_version=parser_version):
                with tempfile.TemporaryDirectory() as temporary:
                    csv_path, json_path = _write_identity_pair(
                        Path(temporary),
                        _official_identity("110001"),
                        parser_version=parser_version,
                    )
                    with self.assertRaisesRegex(ValueError, "accepted v2"):
                        _load_official_identity(
                            csv_path,
                            json_path,
                            through="2024-01-26",
                        )

    def test_output_pair_uses_one_exclusive_lock(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output_csv = root / "manifest.csv"
            output_json = root / "manifest.json"
            with exclusive_artifact_lock(output_csv):
                with self.assertRaisesRegex(RuntimeError, "already being updated"):
                    _publish_terminal_outputs(
                        pd.DataFrame([{"bond_code": "110001"}]),
                        {"gate_status": "BLOCKED_TERMINAL_DATA"},
                        output_csv,
                        output_json,
                    )
            self.assertFalse(output_csv.exists())
            self.assertFalse(output_json.exists())

    def test_output_pair_uses_unique_temporary_files_and_fingerprints_csv(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            output_csv = root / "manifest.csv"
            output_json = root / "manifest.json"
            legacy_tmp = output_csv.with_suffix(".csv.tmp")
            legacy_tmp.write_text("do not touch", encoding="utf-8")
            payload = _publish_terminal_outputs(
                pd.DataFrame([{"bond_code": "110001", "gap_class": "BLOCKED"}]),
                {"gate_status": "BLOCKED_TERMINAL_DATA"},
                output_csv,
                output_json,
            )

            self.assertEqual(legacy_tmp.read_text(encoding="utf-8"), "do not touch")
            self.assertTrue(output_csv.is_file())
            self.assertTrue(output_json.is_file())
            self.assertEqual(payload["manifest_csv_sha256"], _file_sha256(output_csv))
            self.assertEqual(
                json.loads(output_json.read_text(encoding="utf-8"))[
                    "manifest_csv_sha256"
                ],
                _file_sha256(output_csv),
            )
            self.assertEqual(
                list(root.glob(f".{output_csv.name}.*.tmp")),
                [],
            )


if __name__ == "__main__":
    unittest.main()
