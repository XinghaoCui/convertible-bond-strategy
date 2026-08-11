from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.data.audit_terminal_pdf_consistency import (
    audit_pdf_consistency,
    run,
)
from src.data.build_terminal_review_queue import (
    QUEUE_COLUMNS,
    candidate_fingerprint,
)
from src.data.terminal_cash_date_resolutions import (
    RESOLUTION_COLUMNS,
    SPECS,
)
from src.data.file_lock import exclusive_artifact_lock


def _row(**updates: str) -> dict[str, str]:
    row = {column: "" for column in QUEUE_COLUMNS}
    row.update({
        "event_id": "event-1",
        "pdf_sha256": "a" * 64,
        "bond_code": "110001",
        "candidate_kind": "FORMAL_REDEMPTION",
        "event_type": "OFFICIAL_REDEEM",
        "event_stage": "IMPLEMENTATION",
        "announcement_date": "2021-01-01",
        "payment_date": "2021-01-04",
        "formal_cash_per_bond_gross": "100.30",
        "cash_basis": "PDF_BODY_GROSS",
        "parser_version": "official_pdf_v2",
        "parse_status": "PARSED_NEEDS_REVIEW",
        "review_status": "PENDING",
    })
    row.update(updates)
    fingerprint = candidate_fingerprint(row)
    row["candidate_fingerprint"] = fingerprint
    if row["review_status"] in {
        "VERIFIED",
        "REJECTED",
        "NEEDS_MORE_EVIDENCE",
    }:
        row["reviewed_candidate_fingerprint"] = fingerprint
    return row


class TerminalPdfConsistencyTest(unittest.TestCase):
    def test_two_matching_documents_are_ready_for_manual_review(self):
        frame = pd.DataFrame([
            _row(),
            _row(
                event_id="event-2",
                pdf_sha256="b" * 64,
                event_stage="RESULT",
                announcement_date="2021-01-05",
                delist_date="2021-01-04",
            ),
        ], columns=QUEUE_COLUMNS)

        result = audit_pdf_consistency(frame)

        self.assertEqual(
            result.iloc[0]["audit_status"],
            "READY_TWO_DOCUMENT_MANUAL_REVIEW",
        )
        self.assertEqual(result.iloc[0]["complete_document_count"], 2)
        self.assertEqual(result.iloc[0]["audit_reasons"], "")

    def test_conflicting_payment_dates_stay_blocked(self):
        frame = pd.DataFrame([
            _row(),
            _row(
                event_id="event-2",
                pdf_sha256="b" * 64,
                event_stage="RESULT",
                payment_date="2021-02-04",
            ),
        ], columns=QUEUE_COLUMNS)

        result = audit_pdf_consistency(frame)

        self.assertEqual(
            result.iloc[0]["audit_status"],
            "BLOCKED_CONFLICT_OR_PARSER",
        )
        self.assertIn(
            "PAYMENT_DATE_CONFLICT",
            result.iloc[0]["audit_reasons"],
        )

    def test_hash_bound_payment_date_resolution_unblocks_only_exact_sources(self):
        spec = SPECS[0]
        implementation = _row(
            event_id=spec.accepted_event_id,
            bond_code=spec.bond_code,
            pdf_sha256=spec.accepted_pdf_sha256,
            pdf_url=spec.accepted_pdf_url,
            payment_date=spec.accepted_observed_value,
            announcement_date="2020-11-26",
            review_status="VERIFIED",
        )
        result_notice = _row(
            event_id=spec.conflicting_event_id,
            bond_code=spec.bond_code,
            pdf_sha256=spec.conflicting_pdf_sha256,
            pdf_url=spec.conflicting_pdf_url,
            payment_date=spec.conflicting_observed_value,
            announcement_date="2020-11-28",
            event_stage="RESULT",
            review_status="VERIFIED",
        )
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
        frame = pd.DataFrame(
            [implementation, result_notice], columns=QUEUE_COLUMNS
        )
        resolutions = pd.DataFrame([resolution], columns=RESOLUTION_COLUMNS)

        resolved = audit_pdf_consistency(frame, resolutions)
        self.assertEqual(
            resolved.iloc[0]["audit_status"],
            "READY_SINGLE_DOCUMENT_MANUAL_REVIEW",
        )
        self.assertEqual(resolved.iloc[0]["complete_document_count"], 1)
        self.assertEqual(resolved.iloc[0]["complete_result_count"], 0)
        self.assertEqual(
            resolved.iloc[0]["resolved_payment_date"], "2020-11-27"
        )
        self.assertEqual(
            resolved.iloc[0]["payment_date_resolution_id"], spec.resolution_id
        )

        tampered = frame.copy()
        tampered.loc[0, "pdf_sha256"] = "0" * 64
        blocked = audit_pdf_consistency(tampered, resolutions)
        self.assertIn("RESOLUTION_SOURCE_MISMATCH", blocked.iloc[0]["audit_reasons"])
        self.assertTrue(blocked.iloc[0]["audit_status"].startswith("BLOCKED"))

    def test_interest_misparsed_as_personal_net_stays_blocked(self):
        frame = pd.DataFrame([
            _row(formal_cash_per_bond_personal_net="1.22"),
        ], columns=QUEUE_COLUMNS)

        result = audit_pdf_consistency(frame)

        self.assertFalse(result.iloc[0]["personal_net_plausible"])
        self.assertIn(
            "PERSONAL_NET_PARSER_ANOMALY",
            result.iloc[0]["audit_reasons"],
        )

    def test_conflicting_plausible_personal_net_amounts_stay_blocked(self):
        frame = pd.DataFrame([
            _row(formal_cash_per_bond_gross="108", formal_cash_per_bond_personal_net="107.8"),
            _row(
                event_id="event-2",
                pdf_sha256="b" * 64,
                event_stage="RESULT",
                announcement_date="2021-01-05",
                formal_cash_per_bond_gross="108",
                formal_cash_per_bond_personal_net="90",
            ),
        ], columns=QUEUE_COLUMNS)

        result = audit_pdf_consistency(frame)

        self.assertTrue(result.iloc[0]["personal_net_plausible"])
        self.assertFalse(result.iloc[0]["personal_net_consistent"])
        self.assertEqual(
            result.iloc[0]["audit_status"],
            "BLOCKED_CONFLICT_OR_PARSER",
        )
        self.assertIn(
            "PERSONAL_NET_AMOUNT_CONFLICT",
            result.iloc[0]["audit_reasons"],
        )

    def test_single_complete_document_is_only_single_document_ready(self):
        frame = pd.DataFrame([_row()], columns=QUEUE_COLUMNS)

        result = audit_pdf_consistency(frame)

        self.assertEqual(
            result.iloc[0]["audit_status"],
            "READY_SINGLE_DOCUMENT_MANUAL_REVIEW",
        )

    def test_same_day_implementation_is_not_causal(self):
        frame = pd.DataFrame([
            _row(announcement_date="2021-01-04"),
        ], columns=QUEUE_COLUMNS)

        result = audit_pdf_consistency(frame)

        self.assertTrue(result.iloc[0]["audit_status"].startswith("BLOCKED"))
        self.assertIn(
            "STAGE_DATE_INCONSISTENT",
            result.iloc[0]["audit_reasons"],
        )

    def test_implausibly_small_formal_cash_is_blocked(self):
        frame = pd.DataFrame([
            _row(formal_cash_per_bond_gross="1.22"),
        ], columns=QUEUE_COLUMNS)

        result = audit_pdf_consistency(frame)

        self.assertIn(
            "GROSS_AMOUNT_IMPLAUSIBLE",
            result.iloc[0]["audit_reasons"],
        )

    def test_two_implementation_docs_do_not_count_as_two_role_evidence(self):
        frame = pd.DataFrame([
            _row(event_id="event-1"),
            _row(event_id="event-2", pdf_sha256="b" * 64),
            _row(
                event_id="event-3",
                pdf_sha256="c" * 64,
                event_stage="RESULT",
                payment_date="",
                delist_date="",
            ),
        ], columns=QUEUE_COLUMNS)

        result = audit_pdf_consistency(frame)

        self.assertEqual(
            result.iloc[0]["audit_status"],
            "READY_SINGLE_DOCUMENT_MANUAL_REVIEW",
        )
        self.assertEqual(result.iloc[0]["complete_result_count"], 0)

    def test_human_rejected_formal_candidate_stays_blocked(self):
        frame = pd.DataFrame([
            _row(review_status="REJECTED"),
        ], columns=QUEUE_COLUMNS)

        result = audit_pdf_consistency(frame)

        self.assertIn("HUMAN_REJECTED", result.iloc[0]["audit_reasons"])

    def test_parser_error_stays_blocked(self):
        frame = pd.DataFrame([
            _row(parse_status="ERROR"),
        ], columns=QUEUE_COLUMNS)

        result = audit_pdf_consistency(frame)

        self.assertIn(
            "INVALID_PARSE_STATUS",
            result.iloc[0]["audit_reasons"],
        )

    def test_needs_more_evidence_stays_blocked(self):
        frame = pd.DataFrame([
            _row(review_status="NEEDS_MORE_EVIDENCE"),
        ], columns=QUEUE_COLUMNS)

        result = audit_pdf_consistency(frame)

        self.assertIn(
            "HUMAN_NEEDS_MORE_EVIDENCE",
            result.iloc[0]["audit_reasons"],
        )

    def test_implementation_date_before_announcement_stays_blocked(self):
        frame = pd.DataFrame([
            _row(
                announcement_date="2024-01-01",
                payment_date="1999-01-01",
            ),
        ], columns=QUEUE_COLUMNS)

        result = audit_pdf_consistency(frame)

        self.assertIn(
            "STAGE_DATE_INCONSISTENT",
            result.iloc[0]["audit_reasons"],
        )

    def test_result_date_one_year_before_announcement_stays_blocked(self):
        frame = pd.DataFrame([
            _row(
                event_stage="RESULT",
                announcement_date="2024-01-01",
                payment_date="2023-01-01",
            ),
        ], columns=QUEUE_COLUMNS)

        result = audit_pdf_consistency(frame)

        self.assertIn(
            "STAGE_DATE_INCONSISTENT",
            result.iloc[0]["audit_reasons"],
        )

    def test_conflicting_delist_dates_stay_blocked(self):
        frame = pd.DataFrame([
            _row(delist_date="2021-01-04"),
            _row(
                event_id="event-2",
                pdf_sha256="b" * 64,
                event_stage="RESULT",
                announcement_date="2021-01-20",
                payment_date="2021-01-04",
                delist_date="2021-01-20",
            ),
        ], columns=QUEUE_COLUMNS)

        result = audit_pdf_consistency(frame)

        self.assertIn(
            "DELIST_DATE_CONFLICT",
            result.iloc[0]["audit_reasons"],
        )

    def test_payment_date_is_explicit_cash_date_when_delist_differs(self):
        frame = pd.DataFrame([
            _row(
                payment_date="2021-01-04",
                delist_date="2021-01-05",
            ),
        ], columns=QUEUE_COLUMNS)

        result = audit_pdf_consistency(frame)

        self.assertEqual(
            result.iloc[0]["audit_status"],
            "READY_SINGLE_DOCUMENT_MANUAL_REVIEW",
        )
        self.assertEqual(
            result.iloc[0]["cash_effective_date_policy"],
            "PAYMENT_DATE_REQUIRED",
        )

    def test_delist_date_without_payment_date_is_not_complete_cash_evidence(self):
        frame = pd.DataFrame([
            _row(payment_date="", delist_date="2021-01-05"),
        ], columns=QUEUE_COLUMNS)

        result = audit_pdf_consistency(frame)

        self.assertEqual(
            result.iloc[0]["audit_status"],
            "BLOCKED_CONFLICT_OR_PARSER",
        )
        self.assertIn("NO_COMPLETE_DOCUMENT", result.iloc[0]["audit_reasons"])

    def test_tampered_pending_row_fingerprint_blocks_bond(self):
        verified = _row(
            review_status="VERIFIED",
        )
        verified_fingerprint = candidate_fingerprint(verified)
        verified["candidate_fingerprint"] = verified_fingerprint
        verified["reviewed_candidate_fingerprint"] = verified_fingerprint
        pending = _row(
            event_id="event-2",
            pdf_sha256="b" * 64,
            event_stage="RESULT",
            announcement_date="2021-01-05",
            payment_date="2021-01-05",
            formal_cash_per_bond_gross="109.0",
        )
        pending["candidate_fingerprint"] = candidate_fingerprint(pending)
        pending["formal_cash_per_bond_gross"] = "100.30"
        pending["payment_date"] = "2021-01-04"
        frame = pd.DataFrame([verified, pending], columns=QUEUE_COLUMNS)

        result = audit_pdf_consistency(frame)

        self.assertIn(
            "CANDIDATE_FINGERPRINT_MISMATCH",
            result.iloc[0]["audit_reasons"],
        )

    def test_retired_and_non_formal_rows_are_ignored(self):
        frame = pd.DataFrame([
            _row(review_status="RETIRED_SOURCE"),
            _row(
                event_id="put-1",
                candidate_kind="PUTBACK",
                event_type="OFFICIAL_PUT",
            ),
        ], columns=QUEUE_COLUMNS)

        result = audit_pdf_consistency(frame)

        self.assertTrue(result.empty)

    def test_run_publishes_hash_bound_csv_json_snapshot(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            queue_path = root / "queue.csv"
            output_path = root / "audit.csv"
            json_path = root / "audit.json"
            pd.DataFrame([_row()], columns=QUEUE_COLUMNS).to_csv(
                queue_path,
                index=False,
                encoding="utf-8-sig",
            )

            payload = run(
                queue_path=queue_path,
                output_path=output_path,
                json_path=json_path,
                resolution_path=root / "missing-resolutions.csv",
                resolution_manifest_path=root / "missing-resolutions.json",
            )

            published = json.loads(json_path.read_text(encoding="utf-8"))
            queue_hash = hashlib.sha256(queue_path.read_bytes()).hexdigest()
            audit_hash = hashlib.sha256(output_path.read_bytes()).hexdigest()
            self.assertEqual(published, payload)
            self.assertEqual(published["queue_sha256"], queue_hash)
            self.assertEqual(published["audit_csv_sha256"], audit_hash)
            self.assertRegex(published["audit_semantic_sha256"], r"^[0-9a-f]{64}$")
            self.assertRegex(published["snapshot_id"], r"^[0-9a-f]{64}$")
            self.assertEqual(
                published["terminal_date_resolution_semantic_sha256"],
                "",
            )
            self.assertEqual(published["bond_count"], 1)

    def test_run_fails_when_output_lock_is_held(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            queue_path = root / "queue.csv"
            output_path = root / "audit.csv"
            json_path = root / "audit.json"
            pd.DataFrame([_row()], columns=QUEUE_COLUMNS).to_csv(
                queue_path,
                index=False,
                encoding="utf-8-sig",
            )

            with exclusive_artifact_lock(output_path):
                with self.assertRaisesRegex(
                    RuntimeError,
                    "artifact is already being updated",
                ):
                    run(
                        queue_path=queue_path,
                        output_path=output_path,
                        json_path=json_path,
                        resolution_path=root / "missing-resolutions.csv",
                        resolution_manifest_path=(
                            root / "missing-resolutions.json"
                        ),
                    )


if __name__ == "__main__":
    unittest.main()
