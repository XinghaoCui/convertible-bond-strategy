from __future__ import annotations

import unittest

import pandas as pd

from src.data.build_terminal_gap_event_candidates import (
    build_event_candidates,
)


def _row(**overrides: str) -> dict[str, str]:
    row = {
        "target_bond_code": "110001",
        "target_bond_name": "测试转债",
        "target_stock_code": "600001",
        "bond_code": "110001",
        "official_status": "OFFICIAL_REDEEM",
        "source": "SSE",
        "source_announcement_id": "SSE-1",
        "announcement_date": "2024-01-12",
        "announcement_title": "关于测试转债赎回结果的公告",
        "announcement_url": "https://example.test/1.pdf",
        "fetched_at": "2026-07-31T12:00:00",
        "match_state": "MATCHED",
        "match_method": "BOND_NAME",
        "review_status": "REVIEW_ONLY_NOT_EXECUTABLE",
    }
    row.update(overrides)
    return row


class TerminalGapEventCandidatesTest(unittest.TestCase):
    def test_only_explicit_formal_events_enter_review_sidecar(self) -> None:
        review = pd.DataFrame([
            _row(),
            _row(
                source_announcement_id="SSE-2",
                match_method="UNIQUE_ISSUER",
                announcement_title="关于另一只转债赎回结果的公告",
            ),
            _row(
                source_announcement_id="SSE-3",
                official_status="OFFICIAL_PUT",
                announcement_title="关于测试转债回售结果的公告",
            ),
            _row(
                source_announcement_id="SSE-4",
                match_method="SAME_DAY_EXPLICIT",
                announcement_title="同日伴随法律意见书",
            ),
        ])

        events, summary = build_event_candidates(review)

        self.assertEqual(len(events), 1)
        self.assertEqual(events.iloc[0]["status"], "REVIEW_ONLY")
        self.assertEqual(events.iloc[0]["evidence_level"], "EXCHANGE_TITLE_REVIEW")
        self.assertEqual(events.iloc[0]["cash_per_bond"], "")
        self.assertEqual(events.iloc[0]["effective_date"], "")
        self.assertEqual(summary["issuer_only_formal_rows_excluded"], 1)
        self.assertEqual(summary["same_day_formal_rows_excluded"], 1)
        self.assertEqual(summary["put_rows_excluded"], 1)

    def test_mismatched_normalised_bond_code_is_excluded(self) -> None:
        events, summary = build_event_candidates(pd.DataFrame([
            _row(bond_code="110999"),
        ]))

        self.assertTrue(events.empty)
        self.assertEqual(
            summary["explicit_formal_rows_before_conflict_filter"],
            0,
        )

    def test_one_official_identity_cannot_map_to_two_bonds(self) -> None:
        review = pd.DataFrame([
            _row(),
            _row(
                target_bond_code="110002",
                target_bond_name="另一转债",
                target_stock_code="600001",
                bond_code="110002",
            ),
        ])

        events, summary = build_event_candidates(review)

        self.assertTrue(events.empty)
        self.assertEqual(summary["identity_conflict_rows_excluded"], 2)

    def test_non_review_input_fails_closed(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-review"):
            build_event_candidates(pd.DataFrame([
                _row(review_status="VERIFIED"),
            ]))


if __name__ == "__main__":
    unittest.main()
