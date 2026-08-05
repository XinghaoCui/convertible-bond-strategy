"""Small synthetic tests for the read-only Amihud implementability audit."""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.backtest.run_amihud_implementability_audit import (
    build_audit_records,
    failure_records,
    known_formal_exit_dates,
    segmented_implementability,
    summarise_records,
)


def _wide(
    index: pd.DatetimeIndex,
    columns: list[str],
    value: float,
) -> pd.DataFrame:
    return pd.DataFrame(value, index=index, columns=columns)


class AmihudImplementabilityAuditTest(unittest.TestCase):
    def test_frozen_target_is_not_replaced_when_next_open_is_missing(self):
        dates = pd.bdate_range("2026-01-05", "2026-01-19")
        codes = ["110001", "110002", "110003"]
        score = pd.DataFrame(
            {
                "110001": 1.0,
                "110002": 2.0,
                "110003": 3.0,
            },
            index=dates,
        )
        eligible = _wide(dates, codes, True)
        opens = _wide(dates, codes, 100.0)
        closes = _wide(dates, codes, 100.0)
        volumes = _wide(dates, codes, 100_000.0)
        first_execution = pd.Timestamp("2026-01-12")
        opens.loc[first_execution, "110001"] = np.nan

        records = build_audit_records(
            score,
            eligible,
            opens,
            closes,
            volumes,
            n_hold=2,
            buffer_mult=2.0,
        )
        first = records[records["signal_date"].eq(pd.Timestamp("2026-01-09"))]
        self.assertEqual(set(first["bond_code"]), {"110001", "110002"})
        self.assertNotIn("110003", set(first["bond_code"]))
        missing = first.set_index("bond_code").loc["110001"]
        self.assertFalse(bool(missing["next_open_available"]))
        self.assertTrue(bool(missing["is_new_buy"]))

        second = records[records["signal_date"].eq(pd.Timestamp("2026-01-16"))]
        second = second.set_index("bond_code")
        self.assertTrue(bool(second.loc["110001", "is_new_buy"]))
        self.assertFalse(bool(second.loc["110002", "is_new_buy"]))
        summary = summarise_records(records)
        self.assertEqual(summary["current_day_market_valid"]["count"], 4)
        self.assertEqual(summary["next_open_available"]["count"], 3)
        self.assertEqual(summary["next_open_available"]["rate_pct"], 75.0)

    def test_lot_capacity_and_formal_exit_are_counted_not_substituted(self):
        dates = pd.bdate_range("2026-01-05", "2026-01-12")
        codes = ["110001", "110002", "110003"]
        score = pd.DataFrame(
            {
                "110001": 1.0,
                "110002": 2.0,
                "110003": 3.0,
            },
            index=dates,
        )
        eligible = _wide(dates, codes, True)
        opens = _wide(dates, codes, 100.0)
        closes = _wide(dates, codes, 100.0)
        volumes = _wide(dates, codes, 100_000.0)
        signal_day = pd.Timestamp("2026-01-09")
        execution_day = pd.Timestamp("2026-01-12")
        # A 50,000-yuan target needs 500 bonds. One percent of 20,000 is 200.
        volumes.loc[signal_day, "110001"] = 20_000.0
        # Opening capacity may only use the completed signal-day volume.
        volumes.loc[execution_day, "110002"] = np.nan

        records = build_audit_records(
            score,
            eligible,
            opens,
            closes,
            volumes,
            formal_exit_dates={"110002": pd.Timestamp("2026-01-08")},
            n_hold=2,
            buffer_mult=2.0,
        )
        rows = records.set_index("bond_code")
        self.assertEqual(set(rows.index), {"110001", "110002"})
        self.assertTrue(bool(rows.loc["110001", "round_lot_feasible"]))
        self.assertFalse(bool(rows.loc["110001", "one_pct_capacity_pass"]))
        self.assertTrue(bool(rows.loc["110002", "one_pct_capacity_pass"]))
        self.assertFalse(bool(rows.loc["110002", "execution_volume_available"]))
        self.assertTrue(bool(rows.loc["110002", "known_formal_exit_block"]))
        self.assertNotIn("110003", set(rows.index))

        summary = summarise_records(records)
        self.assertEqual(summary["observations"], 2)
        self.assertEqual(
            summary["one_pct_volume_capacity_pass_100k"]["count"],
            1,
        )
        self.assertEqual(
            summary["known_formal_exit_blocks"]["hit_rows"],
            1,
        )
        self.assertEqual(
            summary["known_formal_exit_blocks"]["bond_codes"],
            ["110002"],
        )
        self.assertEqual(
            summary["execution_day_turnover_amount"]["yuan"]["median"],
            10_000_000.0,
        )
        failures = failure_records(records)
        self.assertEqual(len(failures), 1)
        self.assertEqual(failures[0]["bond_code"], "110001")
        self.assertEqual(
            failures[0]["reason"],
            "SIGNAL_DAY_VOLUME_CAPACITY",
        )

    def test_strict_formal_exit_filter_is_reused(self):
        events = pd.DataFrame([
            {
                "event_id": "ok",
                "announcement_id": "a1",
                "bond_code": "110001",
                "known_at": "2026-01-08",
                "status": "ACTIVE",
                "match_state": "MATCHED",
                "action": "EXIT_BLOCK_BUY",
                "event_type": "OFFICIAL_REDEEM",
                "event_stage": "DECISION",
            },
            {
                "event_id": "ambiguous",
                "announcement_id": "a2",
                "bond_code": "110002",
                "known_at": "2026-01-08",
                "status": "ACTIVE",
                "match_state": "AMBIGUOUS",
                "action": "EXIT_BLOCK_BUY",
                "event_type": "OFFICIAL_REDEEM",
                "event_stage": "DECISION",
            },
        ])
        exits = known_formal_exit_dates(events)
        self.assertEqual(exits, {"110001": pd.Timestamp("2026-01-08")})

    def test_segmented_summary_uses_signal_date_boundaries(self):
        records = pd.DataFrame([
            {
                "signal_date": "2022-12-30",
                "bond_code": "110001",
                "next_open_available": True,
                "one_pct_capacity_pass": True,
                "current_day_notional_yuan": 4_000_000.0,
                "current_day_market_valid": True,
                "execution_volume_available": True,
                "capacity_volume_available": True,
                "execution_day_notional_yuan": 4_500_000.0,
                "round_lot_feasible": True,
                "lot_and_capacity_pass": True,
                "known_formal_exit_block": False,
            },
            {
                "signal_date": "2025-01-02",
                "bond_code": "110002",
                "next_open_available": True,
                "one_pct_capacity_pass": False,
                "current_day_notional_yuan": 6_000_000.0,
                "current_day_market_valid": True,
                "execution_volume_available": True,
                "capacity_volume_available": True,
                "execution_day_notional_yuan": 6_500_000.0,
                "round_lot_feasible": True,
                "lot_and_capacity_pass": False,
                "known_formal_exit_block": False,
            },
        ])

        result = segmented_implementability(records)

        self.assertEqual(
            result["development_2018_2022"]["observations"],
            1,
        )
        self.assertEqual(
            result["historical_validation_2023_2024"]["observations"],
            0,
        )
        self.assertEqual(
            result["historical_holdout_2025_plus"][
                "capacity_pass_100k_pct"
            ],
            0.0,
        )


if __name__ == "__main__":
    unittest.main()
