from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from src.data.build_terminal_review_queue import (
    QUEUE_COLUMNS,
    _atomic_csv,
    _deduplicate_pdf_sources,
    build_review_queue,
    candidate_fingerprint,
    record_review,
    run,
)
from src.data.extract_corporate_action_pdf import PDF_EXTRACT_COLUMNS
from src.data.extract_corporate_action_pdf import PARSER_VERSION


NOW_1 = "2026-07-31T12:00:00"
NOW_2 = "2026-07-31T13:00:00"
SHA_A = "a" * 64
SHA_B = "b" * 64


def _manifest(
    gap_class: str,
    *,
    bond_code: str = "128114",
) -> pd.DataFrame:
    return pd.DataFrame([{
        "bond_code": bond_code,
        "gap_class": gap_class,
        "priority": "0",
    }])


def _pdf(**overrides: str) -> pd.DataFrame:
    row = {column: "" for column in PDF_EXTRACT_COLUMNS}
    row.update({
        "event_id": "event-1",
        "announcement_id": "announcement-1",
        "bond_code": "128114",
        "announcement_date": "2024-01-31",
        "event_type": "OFFICIAL_DEFAULT",
        "event_stage": "RESULT",
        "announcement_title": "Default recovery result",
        "pdf_url": "https://example.test/default.pdf",
        "pdf_sha256": SHA_A,
        "payment_date": "2024-01-31",
        "default_recovery_per_bond": "100.14",
        "cash_per_bond_gross": "999.00",
        "cash_basis": "PDF_BODY_DEFAULT_RECOVERY",
        "parse_status": "PARSED_NEEDS_REVIEW",
        "parser_version": PARSER_VERSION,
        "parse_notes": "OK",
        "parsed_at": "2026-07-31T11:00:00",
    })
    row.update(overrides)
    return pd.DataFrame([row], columns=PDF_EXTRACT_COLUMNS)


class TerminalReviewQueueTest(unittest.TestCase):
    def test_duplicate_legacy_pdf_row_yields_to_hashed_current_row(self) -> None:
        current = _pdf(
            event_id="same-event",
            cash_per_bond_gross="110",
            payment_date="2024-02-01",
            parsed_at="2026-07-31T12:00:00",
        )
        legacy = current.copy()
        legacy.loc[0, "cash_per_bond_gross"] = "110.0"
        legacy.loc[0, "pdf_sha256"] = ""
        legacy.loc[0, "parser_version"] = ""
        legacy.loc[0, "payment_date"] = ""
        legacy.loc[0, "parsed_at"] = "2026-07-01T12:00:00"

        result = _deduplicate_pdf_sources(
            pd.concat([legacy, current], ignore_index=True)
        )

        self.assertEqual(len(result), 1)
        self.assertEqual(result.iloc[0]["pdf_sha256"], SHA_A)
        self.assertEqual(result.iloc[0]["payment_date"], "2024-02-01")
        self.assertEqual(result.iloc[0]["cash_per_bond_gross"], "110")

    def test_duplicate_pdf_rows_with_real_evidence_conflict_fail_closed(self) -> None:
        first = _pdf(event_id="same-event", cash_per_bond_gross="108")
        second = _pdf(event_id="same-event", cash_per_bond_gross="109")

        with self.assertRaisesRegex(ValueError, "conflicting event identities"):
            _deduplicate_pdf_sources(
                pd.concat([first, second], ignore_index=True)
            )

    def test_current_parser_supersedes_legacy_fields_for_same_pdf(self) -> None:
        current = _pdf(
            event_id="same-event",
            payment_date="2024-01-30",
        )
        legacy = current.copy()
        legacy.loc[0, "parser_version"] = "official_pdf_v6"
        legacy.loc[0, "payment_date"] = "2024-01-31"

        result = _deduplicate_pdf_sources(
            pd.concat([legacy, current], ignore_index=True)
        )

        self.assertEqual(len(result), 1)
        self.assertEqual(result.iloc[0]["parser_version"], PARSER_VERSION)
        self.assertEqual(result.iloc[0]["payment_date"], "2024-01-30")

    def test_current_parser_cannot_supersede_different_pdf_bytes(self) -> None:
        current = _pdf(event_id="same-event", pdf_sha256=SHA_A)
        legacy = current.copy()
        legacy.loc[0, "parser_version"] = "official_pdf_v6"
        legacy.loc[0, "pdf_sha256"] = SHA_B

        with self.assertRaisesRegex(ValueError, "conflicting event identities"):
            _deduplicate_pdf_sources(
                pd.concat([legacy, current], ignore_index=True)
            )

    def test_source_gap_survives_final_executable_status(self) -> None:
        manifest = _manifest("EXECUTABLE_CASH_EVIDENCE_PRESENT")
        manifest["source_gap_class"] = "IDENTITY_REVIEW_REQUIRED"
        manifest["source_priority"] = "1"
        queue = build_review_queue(
            manifest,
            _pdf(
                event_type="OFFICIAL_MATURITY_REDEMPTION",
                default_recovery_per_bond="",
                cash_per_bond_gross="108.00",
                cash_basis="PDF_BODY_GROSS",
            ),
            now=NOW_1,
        )

        self.assertEqual(len(queue), 1)
        self.assertEqual(
            queue.iloc[0]["candidate_kind"],
            "IDENTITY_FORMAL_REDEMPTION",
        )
        self.assertEqual(queue.iloc[0]["priority"], "1")

    def test_matching_default_candidate_is_pending_and_separated(self) -> None:
        queue = build_review_queue(
            _manifest("DEFAULT_RECOVERY_MANUAL"),
            _pdf(),
            now=NOW_1,
        )

        self.assertEqual(len(queue), 1)
        row = queue.iloc[0]
        self.assertEqual(row["review_status"], "PENDING")
        self.assertEqual(row["candidate_kind"], "DEFAULT_RECOVERY")
        self.assertEqual(row["default_recovery_per_bond"], "100.14")
        self.assertEqual(row["put_price_per_bond"], "")
        self.assertEqual(row["formal_cash_per_bond_gross"], "")
        self.assertNotIn("cash_per_bond", queue.columns)

    def test_putback_cannot_masquerade_as_default_recovery(self) -> None:
        put = _pdf(
            event_type="OFFICIAL_PUT",
            default_recovery_per_bond="",
            put_price_per_bond="100.60",
            cash_per_bond_gross="100.60",
            cash_basis="PDF_BODY_PUT_PRICE",
        )

        queue = build_review_queue(
            _manifest("DEFAULT_RECOVERY_MANUAL"),
            put,
            now=NOW_1,
        )

        self.assertTrue(queue.empty)

    def test_putback_and_formal_amounts_use_distinct_columns(self) -> None:
        put_queue = build_review_queue(
            _manifest("PUTBACK_POLICY_AND_BODY_REQUIRED"),
            _pdf(
                event_type="OFFICIAL_PUT",
                default_recovery_per_bond="",
                put_price_per_bond="100.60",
                cash_per_bond_gross="100.60",
                cash_basis="PDF_BODY_PUT_PRICE",
            ),
            now=NOW_1,
        )
        formal_queue = build_review_queue(
            _manifest("FORMAL_EXIT_BODY_CASH_REQUIRED"),
            _pdf(
                event_type="OFFICIAL_MATURITY_REDEMPTION",
                default_recovery_per_bond="",
                cash_per_bond_gross="108.00",
                cash_per_bond_personal_net="107.60",
                cash_basis="PDF_BODY_GROSS",
            ),
            now=NOW_1,
        )

        self.assertEqual(put_queue.iloc[0]["put_price_per_bond"], "100.60")
        self.assertEqual(
            put_queue.iloc[0]["formal_cash_per_bond_gross"],
            "",
        )
        self.assertEqual(
            formal_queue.iloc[0]["formal_cash_per_bond_gross"],
            "108.00",
        )
        self.assertEqual(
            formal_queue.iloc[0]["formal_cash_per_bond_personal_net"],
            "107.60",
        )
        self.assertEqual(
            formal_queue.iloc[0]["default_recovery_per_bond"],
            "",
        )
        self.assertEqual(formal_queue.iloc[0]["put_price_per_bond"], "")

    def test_later_formal_redemption_can_resolve_putback_gap(self) -> None:
        queue = build_review_queue(
            _manifest("PUTBACK_POLICY_AND_BODY_REQUIRED"),
            _pdf(
                event_type="OFFICIAL_MATURITY_REDEMPTION",
                default_recovery_per_bond="",
                cash_per_bond_gross="107.00",
                cash_basis="PDF_BODY_GROSS",
            ),
            now=NOW_1,
        )

        self.assertEqual(len(queue), 1)
        self.assertEqual(queue.iloc[0]["candidate_kind"], "FORMAL_REDEMPTION")
        self.assertEqual(queue.iloc[0]["formal_cash_per_bond_gross"], "107.00")
        self.assertEqual(queue.iloc[0]["put_price_per_bond"], "")

    def test_unresolved_termination_only_accepts_formal_exit_type(self) -> None:
        formal = build_review_queue(
            _manifest("TERMINATION_CAUSE_UNRESOLVED"),
            _pdf(
                event_type="OFFICIAL_REDEEM",
                default_recovery_per_bond="",
                cash_per_bond_gross="100.03",
                cash_basis="PDF_BODY_GROSS",
                payment_date="",
                delist_date="2020-03-30",
            ),
            now=NOW_1,
        )
        put = build_review_queue(
            _manifest("TERMINATION_CAUSE_UNRESOLVED"),
            _pdf(
                event_type="OFFICIAL_PUT",
                default_recovery_per_bond="",
                put_price_per_bond="100.60",
                cash_basis="PDF_BODY_PUT_PRICE",
            ),
            now=NOW_1,
        )

        self.assertEqual(len(formal), 1)
        self.assertEqual(formal.iloc[0]["candidate_kind"], "FORMAL_REDEMPTION")
        self.assertTrue(put.empty)

    def test_identity_review_stays_pending_even_with_complete_cash_fields(self) -> None:
        queue = build_review_queue(
            _manifest("IDENTITY_REVIEW_REQUIRED"),
            _pdf(
                event_type="OFFICIAL_REDEEM",
                default_recovery_per_bond="",
                cash_per_bond_gross="100.03",
                cash_basis="PDF_BODY_GROSS",
            ),
            now=NOW_1,
        )

        self.assertEqual(len(queue), 1)
        self.assertEqual(
            queue.iloc[0]["candidate_kind"],
            "IDENTITY_FORMAL_REDEMPTION",
        )
        self.assertEqual(queue.iloc[0]["review_status"], "PENDING")

    def test_candidate_requires_review_status_amount_date_and_hash(self) -> None:
        variants = {
            "parse status": {"parse_status": "ERROR"},
            "parser version": {"parser_version": "legacy_parser"},
            "cash basis": {"cash_basis": "PDF_BODY_PUT_PRICE"},
            "amount": {"default_recovery_per_bond": ""},
            "date": {"payment_date": "", "delist_date": ""},
            "hash": {"pdf_sha256": "not-a-sha"},
            "event id": {"event_id": ""},
        }
        for label, changes in variants.items():
            with self.subTest(label=label):
                queue = build_review_queue(
                    _manifest("DEFAULT_RECOVERY_MANUAL"),
                    _pdf(**changes),
                    now=NOW_1,
                )
                self.assertTrue(queue.empty)

    def test_same_identity_preserves_human_fields_on_rerun(self) -> None:
        first = build_review_queue(
            _manifest("DEFAULT_RECOVERY_MANUAL"),
            _pdf(),
            now=NOW_1,
        )
        first = record_review(
            first,
            event_id="event-1",
            pdf_sha256=SHA_A,
            status="VERIFIED",
            reviewer="reviewer-a",
            notes="Checked against official body.",
            reviewed_at="2026-07-31T12:30:00",
        )

        second = build_review_queue(
            _manifest("DEFAULT_RECOVERY_MANUAL"),
            _pdf(),
            first,
            now=NOW_2,
        )

        row = second.iloc[0]
        self.assertEqual(row["review_status"], "VERIFIED")
        self.assertEqual(row["reviewer"], "reviewer-a")
        self.assertEqual(row["reviewed_at"], "2026-07-31T12:30:00")
        self.assertEqual(
            row["review_notes"],
            "Checked against official body.",
        )
        self.assertEqual(row["announcement_title"], "Default recovery result")
        self.assertEqual(row["queued_at"], NOW_1)
        self.assertEqual(row["last_seen_at"], NOW_2)
        self.assertEqual(
            row["reviewed_candidate_fingerprint"],
            row["candidate_fingerprint"],
        )

    def test_duplicate_existing_identity_fails_closed_for_same_status(self) -> None:
        existing = build_review_queue(
            _manifest("DEFAULT_RECOVERY_MANUAL"),
            _pdf(),
            now=NOW_1,
        )
        duplicated = pd.concat([existing, existing], ignore_index=True)

        with self.assertRaisesRegex(
            ValueError,
            r"duplicate \(event_id, pdf_sha256\) identities",
        ):
            build_review_queue(
                _manifest("DEFAULT_RECOVERY_MANUAL"),
                _pdf(),
                duplicated,
                now=NOW_2,
            )

    def test_duplicate_existing_identity_conflict_fails_in_both_orders(self) -> None:
        existing = build_review_queue(
            _manifest("DEFAULT_RECOVERY_MANUAL"),
            _pdf(),
            now=NOW_1,
        )
        verified = record_review(
            existing,
            event_id="event-1",
            pdf_sha256=SHA_A,
            status="VERIFIED",
            reviewer="reviewer-a",
            notes="Checked against official body.",
            reviewed_at="2026-07-31T12:30:00",
        )
        rejected = verified.copy()
        rejected.loc[0, "review_status"] = "REJECTED"

        for rows in ([verified, rejected], [rejected, verified]):
            with self.subTest(first_status=rows[0].iloc[0]["review_status"]):
                duplicated = pd.concat(rows, ignore_index=True)
                with self.assertRaisesRegex(
                    ValueError,
                    r"duplicate \(event_id, pdf_sha256\) identities",
                ):
                    build_review_queue(
                        _manifest("DEFAULT_RECOVERY_MANUAL"),
                        _pdf(),
                        duplicated,
                        now=NOW_2,
                    )

    def test_same_pdf_with_changed_reviewed_fields_resets_to_pending(self) -> None:
        first = build_review_queue(
            _manifest("DEFAULT_RECOVERY_MANUAL"),
            _pdf(),
            now=NOW_1,
        )
        first = record_review(
            first,
            event_id="event-1",
            pdf_sha256=SHA_A,
            status="VERIFIED",
            reviewer="reviewer-a",
            notes="Checked exact amount and date.",
            reviewed_at="2026-07-31T12:30:00",
        )

        changed = build_review_queue(
            _manifest("DEFAULT_RECOVERY_MANUAL"),
            _pdf(
                default_recovery_per_bond="1.22",
                payment_date="1999-01-01",
            ),
            first,
            now=NOW_2,
        )

        row = changed.iloc[0]
        self.assertEqual(row["review_status"], "PENDING")
        self.assertEqual(row["reviewer"], "")
        self.assertEqual(row["reviewed_candidate_fingerprint"], "")
        self.assertEqual(
            row["review_reset_reason"],
            "CANDIDATE_FIELDS_CHANGED",
        )

    def test_hash_change_creates_pending_and_retires_old_source(self) -> None:
        first = build_review_queue(
            _manifest("DEFAULT_RECOVERY_MANUAL"),
            _pdf(),
            now=NOW_1,
        )
        first.loc[0, "review_status"] = "VERIFIED"
        first.loc[0, "reviewer"] = "reviewer-a"
        first.loc[0, "review_notes"] = "Old source audit."

        changed = build_review_queue(
            _manifest("DEFAULT_RECOVERY_MANUAL"),
            _pdf(pdf_sha256=SHA_B),
            first,
            now=NOW_2,
        ).set_index("pdf_sha256")

        self.assertEqual(set(changed.index), {SHA_A, SHA_B})
        self.assertEqual(changed.loc[SHA_B, "review_status"], "PENDING")
        self.assertEqual(
            changed.loc[SHA_A, "review_status"],
            "RETIRED_SOURCE",
        )
        self.assertEqual(
            changed.loc[SHA_A, "retired_from_status"],
            "VERIFIED",
        )
        self.assertEqual(
            changed.loc[SHA_A, "retirement_reason"],
            "PDF_HASH_CHANGED",
        )
        self.assertEqual(changed.loc[SHA_A, "reviewer"], "reviewer-a")
        self.assertEqual(
            changed.loc[SHA_A, "review_notes"],
            "Old source audit.",
        )

    def test_blank_existing_status_returns_to_pending(self) -> None:
        first = build_review_queue(
            _manifest("DEFAULT_RECOVERY_MANUAL"),
            _pdf(),
            now=NOW_1,
        )
        first.loc[0, "review_status"] = ""

        second = build_review_queue(
            _manifest("DEFAULT_RECOVERY_MANUAL"),
            _pdf(),
            first,
            now=NOW_2,
        )

        self.assertEqual(second.iloc[0]["review_status"], "PENDING")

    def test_candidate_fingerprint_covers_identity_amount_and_dates(self) -> None:
        base = {
            "event_id": "event-1",
            "announcement_id": "announcement-1",
            "announcement_date": "2024-01-01",
            "event_stage": "IMPLEMENTATION",
            "pdf_url": "https://example.test/a.pdf",
            "bond_code": "110001",
            "event_type": "OFFICIAL_REDEEM",
            "candidate_kind": "FORMAL_REDEMPTION",
            "pdf_sha256": SHA_A,
            "parser_version": PARSER_VERSION,
            "cash_basis": "PDF_BODY_GROSS",
            "formal_cash_per_bond_gross": "100.30",
            "payment_date": "2024-01-10",
        }
        original = candidate_fingerprint(base)

        for column, value in {
            "event_id": "event-2",
            "announcement_id": "announcement-2",
            "announcement_date": "2024-01-02",
            "event_stage": "RESULT",
            "announcement_title": "Updated source title",
            "pdf_url": "https://example.test/b.pdf",
            "formal_cash_per_bond_gross": "1.22",
            "payment_date": "1999-01-01",
            "cash_basis": "PDF_BODY_PUT_PRICE",
            "parse_status": "ERROR",
            "parse_notes": "Changed parser warning",
        }.items():
            with self.subTest(column=column):
                self.assertNotEqual(
                    candidate_fingerprint({**base, column: value}),
                    original,
                )

    def test_record_review_recomputes_fingerprint_before_accepting(self) -> None:
        queue = build_review_queue(
            _manifest("DEFAULT_RECOVERY_MANUAL"),
            _pdf(),
            now=NOW_1,
        )
        queue.loc[0, "default_recovery_per_bond"] = "150.00"

        with self.assertRaisesRegex(
            ValueError,
            "does not match current candidate fields",
        ):
            record_review(
                queue,
                event_id="event-1",
                pdf_sha256=SHA_A,
                status="VERIFIED",
                reviewer="reviewer-a",
                notes="Tampered after fingerprint generation.",
                reviewed_at="2026-07-31T12:30:00",
            )

    def test_record_review_rejects_announcement_identity_tampering(self) -> None:
        queue = build_review_queue(
            _manifest("DEFAULT_RECOVERY_MANUAL"),
            _pdf(),
            now=NOW_1,
        )
        queue.loc[0, "announcement_id"] = "different-announcement"

        with self.assertRaisesRegex(
            ValueError,
            "does not match current candidate fields",
        ):
            record_review(
                queue,
                event_id="event-1",
                pdf_sha256=SHA_A,
                status="VERIFIED",
                reviewer="reviewer-a",
                notes="Identity changed after fingerprint generation.",
                reviewed_at="2026-07-31T12:30:00",
            )

    def test_unknown_existing_status_fails_closed(self) -> None:
        first = build_review_queue(
            _manifest("DEFAULT_RECOVERY_MANUAL"),
            _pdf(),
            now=NOW_1,
        )
        first.loc[0, "review_status"] = "AUTO_APPROVED"

        with self.assertRaisesRegex(ValueError, "invalid review_status"):
            build_review_queue(
                _manifest("DEFAULT_RECOVERY_MANUAL"),
                _pdf(),
                first,
                now=NOW_2,
            )

    def test_identity_includes_event_id_and_hash(self) -> None:
        first = _pdf()
        second = _pdf(event_id="event-2")
        queue = build_review_queue(
            _manifest("DEFAULT_RECOVERY_MANUAL"),
            pd.concat([first, second], ignore_index=True),
            now=NOW_1,
        )

        self.assertEqual(len(queue), 2)
        self.assertEqual(set(queue["event_id"]), {"event-1", "event-2"})

    def test_run_only_writes_requested_queue(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            manifest_path = root / "manifest.csv"
            pdf_path = root / "pdf.csv"
            queue_path = root / "queue.csv"
            history_path = root / "corporate_action_history.csv"
            _manifest("DEFAULT_RECOVERY_MANUAL").to_csv(
                manifest_path,
                index=False,
            )
            _pdf().to_csv(pdf_path, index=False)
            history_path.write_text("sentinel-history\n", encoding="utf-8")

            queue = run(
                manifest_path=manifest_path,
                pdf_review_path=pdf_path,
                output_path=queue_path,
                now=NOW_1,
            )

            self.assertEqual(len(queue), 1)
            self.assertTrue(queue_path.exists())
            self.assertEqual(
                history_path.read_text(encoding="utf-8"),
                "sentinel-history\n",
            )
            persisted = pd.read_csv(
                queue_path,
                dtype=str,
                keep_default_na=False,
            )
            self.assertEqual(list(persisted.columns), QUEUE_COLUMNS)
            self.assertNotIn("VERIFIED", set(persisted["review_status"]))

    def test_atomic_write_failure_preserves_previous_queue(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir) / "queue.csv"
            output.write_text("old,queue\n1,2\n", encoding="utf-8")
            before = output.read_bytes()
            with mock.patch.object(
                pd.DataFrame,
                "to_csv",
                side_effect=OSError("simulated write failure"),
            ):
                with self.assertRaises(OSError):
                    _atomic_csv(pd.DataFrame([{"a": 1}]), output)

            self.assertEqual(output.read_bytes(), before)
            self.assertEqual(
                list(Path(temp_dir).glob(".queue.csv.*.tmp")),
                [],
            )


if __name__ == "__main__":
    unittest.main()
