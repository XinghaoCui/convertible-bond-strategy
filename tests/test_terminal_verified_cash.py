from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.data.audit_terminal_pdf_consistency import audit_pdf_consistency
from src.data.build_terminal_review_queue import (
    QUEUE_COLUMNS,
    candidate_fingerprint,
)
from src.data.corporate_actions import (
    VERIFIED_CASH_EVENT_PATH,
    VERIFIED_CASH_MANIFEST_PATH,
    VERIFIED_CASH_SCHEMA_VERSION,
    load_history,
)
from src.data.extract_corporate_action_pdf import PARSER_VERSION
from src.data.fetch_corporate_action_history import EVENT_COLUMNS
from src.data.promote_terminal_verified_cash import (
    build_verified_cash_events,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _queue_row(**overrides: str) -> dict[str, str]:
    row = {column: "" for column in QUEUE_COLUMNS}
    row.update({
        "event_id": "source-event-1",
        "pdf_sha256": "a" * 64,
        "bond_code": "110001",
        "gap_class": "FORMAL_EXIT_BODY_CASH_REQUIRED",
        "priority": "1",
        "candidate_kind": "FORMAL_REDEMPTION",
        "announcement_id": "announcement-1",
        "announcement_date": "2024-01-05",
        "event_type": "OFFICIAL_MATURITY_REDEMPTION",
        "event_stage": "IMPLEMENTATION",
        "announcement_title": "maturity implementation",
        "pdf_url": "https://example.test/implementation.pdf",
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


class TerminalVerifiedCashTest(unittest.TestCase):
    def test_two_matching_documents_choose_implementation(self) -> None:
        implementation = _queue_row()
        result = _queue_row(
            event_id="source-event-2",
            pdf_sha256="b" * 64,
            announcement_id="announcement-2",
            announcement_date="2024-01-21",
            event_stage="RESULT",
            pdf_url="https://example.test/result.pdf",
        )
        queue = pd.DataFrame(
            [result, implementation], columns=QUEUE_COLUMNS
        )
        events = build_verified_cash_events(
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
        self.assertEqual(event["cash_per_bond"], "108")
        self.assertEqual(event["bond_name"], "test bond")
        self.assertTrue(event["event_id"].startswith("verified_cash:"))

    def test_pending_row_is_not_promoted(self) -> None:
        pending = _queue_row(review_status="PENDING", reviewer="", reviewed_at="")
        pending["review_notes"] = ""
        pending["reviewed_candidate_fingerprint"] = ""
        pending["candidate_fingerprint"] = candidate_fingerprint(pending)
        queue = pd.DataFrame([pending], columns=QUEUE_COLUMNS)

        events = build_verified_cash_events(
            queue,
            audit_pdf_consistency(queue),
        )

        self.assertTrue(events.empty)

    def test_tampered_verified_fingerprint_fails_closed(self) -> None:
        row = _queue_row()
        row["formal_cash_per_bond_gross"] = "109"
        queue = pd.DataFrame([row], columns=QUEUE_COLUMNS)

        with self.assertRaisesRegex(ValueError, "FINGERPRINT_MISMATCH"):
            build_verified_cash_events(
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
            pdf_url="https://example.test/result.pdf",
        )
        queue = pd.DataFrame([first, second], columns=QUEUE_COLUMNS)

        with self.assertRaisesRegex(ValueError, "consistency audit"):
            build_verified_cash_events(
                queue,
                audit_pdf_consistency(queue),
            )

    def test_causal_result_only_document_can_be_promoted(self) -> None:
        result = _queue_row(
            event_stage="RESULT",
            announcement_date="2024-01-20",
        )
        queue = pd.DataFrame([result], columns=QUEUE_COLUMNS)

        events = build_verified_cash_events(
            queue,
            audit_pdf_consistency(queue),
        )

        self.assertEqual(events.iloc[0]["event_stage"], "RESULT")
        self.assertEqual(events.iloc[0]["known_at"], "2024-01-20")

    def test_result_published_after_cash_date_is_noncausal(self) -> None:
        result = _queue_row(
            event_stage="RESULT",
            announcement_date="2024-01-21",
        )
        queue = pd.DataFrame([result], columns=QUEUE_COLUMNS)

        with self.assertRaisesRegex(ValueError, "NONCAUSAL_EFFECTIVE_DATE"):
            build_verified_cash_events(
                queue,
                audit_pdf_consistency(queue),
            )

    def test_loader_appends_valid_sidecar_and_rejects_tampering(self) -> None:
        queue = pd.DataFrame([_queue_row()], columns=QUEUE_COLUMNS)
        events = build_verified_cash_events(
            queue,
            audit_pdf_consistency(queue),
            _history(),
        )
        timezone_review = events.iloc[0].copy()
        timezone_review["event_id"] += ":timezone-review"
        timezone_review["announcement_id"] = "a2"
        timezone_review["bond_code"] = "110002"
        timezone_review["reviewed_at"] = "2026-07-31T20:00:00+08:00"
        events = pd.concat(
            [events, timezone_review.to_frame().T],
            ignore_index=True,
        )
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            history_path = root / "history.csv"
            queue_path = root / "queue.csv"
            pdf_path = root / "pdf.csv"
            event_path = root / VERIFIED_CASH_EVENT_PATH.name
            manifest_path = root / VERIFIED_CASH_MANIFEST_PATH.name
            _history().to_csv(history_path, index=False)
            queue.to_csv(queue_path, index=False)
            pd.DataFrame([{"source": "official"}]).to_csv(
                pdf_path, index=False
            )
            events.to_csv(event_path, index=False)
            manifest = {
                "schema_version": VERIFIED_CASH_SCHEMA_VERSION,
                "event_count": 2,
                "bond_count": 2,
                "output_sha256": _sha256(event_path),
                "inputs": {
                    "corporate_action_history": {
                        "path": str(history_path.resolve()),
                        "sha256": _sha256(history_path),
                    },
                    "review_queue": {
                        "path": str(queue_path.resolve()),
                        "sha256": _sha256(queue_path),
                    },
                    "pdf_extract_files": [{
                        "path": str(pdf_path.resolve()),
                        "sha256": _sha256(pdf_path),
                    }],
                },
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
            self.assertEqual(len(loaded), 3)
            self.assertEqual(
                loaded.iloc[-1]["action"],
                "CASH_SETTLE",
            )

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
