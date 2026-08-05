from __future__ import annotations

import unittest

import pandas as pd

from src.data.build_terminal_manual_event_candidates import (
    SOURCE_COLUMNS,
    build_manual_events,
)


def _source(**updates: str) -> pd.DataFrame:
    row = {column: "" for column in SOURCE_COLUMNS}
    row.update({
        "bond_code": "110072",
        "bond_name": "Test bond",
        "source_stock_code": "600297",
        "event_type": "OFFICIAL_DELISTING",
        "event_stage": "RESULT",
        "known_at": "2024-08-21",
        "announcement_id": "official-1",
        "announcement_title": "Official delisting decision",
        "announcement_url": (
            "https://www.sse.com.cn/disclosure/announcement/test.html"
        ),
        "followup_url": (
            "https://www.neeq.com.cn/disclosure/test.pdf"
        ),
        "evidence_note": "No universal cash.",
    })
    row.update(updates)
    return pd.DataFrame([row], columns=SOURCE_COLUMNS)


class TerminalManualEventCandidatesTest(unittest.TestCase):
    def test_output_is_review_only_and_has_no_cash(self) -> None:
        events = build_manual_events(_source())
        row = events.iloc[0]
        self.assertEqual(row["status"], "REVIEW_ONLY")
        self.assertEqual(row["evidence_level"], "OFFICIAL_BODY_REVIEW")
        self.assertEqual(row["action"], "RISK_ONLY")
        self.assertEqual(row["effective_date"], "")
        self.assertEqual(row["cash_per_bond"], "")

    def test_formal_exit_source_still_remains_review_only(self) -> None:
        events = build_manual_events(_source(
            bond_code="113009",
            source_stock_code="601238",
            event_type="OFFICIAL_MATURITY_REDEMPTION",
            event_stage="IMPLEMENTATION",
            announcement_url=(
                "https://static.sse.com.cn/disclosure/test.pdf"
            ),
        ))

        row = events.iloc[0]
        self.assertEqual(row["event_type"], "OFFICIAL_MATURITY_REDEMPTION")
        self.assertEqual(row["action"], "RISK_ONLY")
        self.assertEqual(row["status"], "REVIEW_ONLY")
        self.assertEqual(row["cash_per_bond"], "")

    def test_duplicate_bond_fails_closed(self) -> None:
        sources = pd.concat([_source(), _source()], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "duplicate bond"):
            build_manual_events(sources)

    def test_non_official_url_fails_closed(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-official URL"):
            build_manual_events(
                _source(announcement_url="https://example.test/a.pdf")
            )

    def test_szse_static_disclosure_host_is_official(self) -> None:
        events = build_manual_events(_source(announcement_url=(
            "https://disc.static.szse.cn/download/disc/disk02/"
            "finalpage/2021-03-20/example.PDF"
        )))

        self.assertEqual(len(events), 1)
        self.assertEqual(events.iloc[0]["status"], "REVIEW_ONLY")


if __name__ == "__main__":
    unittest.main()
