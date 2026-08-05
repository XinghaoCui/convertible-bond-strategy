from __future__ import annotations

import unittest

import pandas as pd

from src.data.audit_terminal_pdf_consistency import (
    audit_pdf_consistency,
)
from src.data.build_terminal_review_queue import (
    QUEUE_COLUMNS,
    candidate_fingerprint,
)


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

    def test_single_complete_document_is_only_single_document_ready(self):
        frame = pd.DataFrame([_row()], columns=QUEUE_COLUMNS)

        result = audit_pdf_consistency(frame)

        self.assertEqual(
            result.iloc[0]["audit_status"],
            "READY_SINGLE_DOCUMENT_MANUAL_REVIEW",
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


if __name__ == "__main__":
    unittest.main()
