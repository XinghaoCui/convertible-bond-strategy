"""Dynamic ML trade-gate target and calibration contracts."""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.strategy.ml_trade_gate import gated_target_weights, swap_edge_statistics
from src.backtest.run_ml_trade_gate import select_conservative_threshold


class TradeGateTargetTest(unittest.TestCase):
    def setUp(self):
        self.codes = [f"B{i:02d}" for i in range(1, 7)]
        self.days = pd.to_datetime(["2023-01-06", "2023-01-13"])
        self.calendar = pd.date_range("2023-01-02", "2023-01-13", freq="B")
        self.scores = pd.DataFrame(
            [[1, 2, 3, 4, 5, 6], [6, 5, 4, 3, 2, 1]],
            index=self.days, columns=self.codes, dtype=float,
        )
        self.pred = pd.DataFrame(
            [[6, 5, 4, 3, 2, 1], [1, 2, 3, 4, 5, 6]],
            index=self.days, columns=self.codes, dtype=float,
        )

    def test_gap_below_threshold_keeps_incumbent(self):
        weights, audit = gated_target_weights(
            self.scores, self.pred, self.calendar, 0.9, n_hold=2,
        )
        held = set(weights.loc[self.days[1]][lambda s: s > 0].index)
        self.assertEqual(held, {"B01", "B02"})
        self.assertFalse(audit["event"].eq("VOLUNTARY_SWAP").any())

    def test_gap_at_threshold_swaps_deterministically(self):
        weights, audit = gated_target_weights(
            self.scores, self.pred, self.calendar, 0.5, n_hold=2,
        )
        held = set(weights.loc[self.days[1]][lambda s: s > 0].index)
        self.assertEqual(held, {"B05", "B06"})
        swaps = audit[audit["event"].eq("VOLUNTARY_SWAP")]
        self.assertEqual(len(swaps), 2)

    def test_none_threshold_falls_back_to_static_buffer(self):
        weights, _ = gated_target_weights(
            self.scores, self.pred, self.calendar, {2023: None},
            n_hold=2, fallback_buffer_mult=2.0,
        )
        held = set(weights.loc[self.days[1]][lambda s: s > 0].index)
        self.assertEqual(held, {"B05", "B06"})

    def test_non_signal_days_are_nan(self):
        weights, _ = gated_target_weights(
            self.scores, self.pred, self.calendar, 0.1, n_hold=2,
        )
        self.assertTrue(weights.loc[pd.Timestamp("2023-01-09")].isna().all())


class TradeGateCalibrationTest(unittest.TestCase):
    def test_cutoff_is_strict_and_swaps_are_clustered_by_week(self):
        events = pd.DataFrame({
            "signal_date": pd.to_datetime(["2022-12-23", "2022-12-23", "2022-12-30"]),
            "event": ["VOLUNTARY_SWAP"] * 3,
            "old_code": ["A", "C", "E"],
            "new_code": ["B", "D", "F"],
        })
        rows = []
        for day, exit_day, pairs in (
            ("2022-12-23", "2022-12-30", [("A", 0.00), ("B", 0.02),
                                             ("C", 0.00), ("D", 0.02)]),
            ("2022-12-30", "2023-01-06", [("E", 0.00), ("F", 0.50)]),
        ):
            for code, ret in pairs:
                rows.append({"signal_date": day, "exit_date": exit_day,
                             "bond_code": code, "future_return": ret})
        stats = swap_edge_statistics(
            events, pd.DataFrame(rows), cutoff="2023-01-01", round_trip_cost_bps=40,
        )
        self.assertEqual(stats["n_swaps"], 2)
        self.assertEqual(stats["n_weeks"], 1)
        self.assertAlmostEqual(stats["mean_net_edge_bp"], 160.0)

    def test_one_standard_error_rule_prefers_quieter_higher_threshold(self):
        rows = [
            {"threshold": 0.05, "passes": True, "mean_net_edge_bp": 12.0,
             "standard_error_bp": 3.0},
            {"threshold": 0.10, "passes": True, "mean_net_edge_bp": 10.0,
             "standard_error_bp": 2.0},
            {"threshold": 0.20, "passes": True, "mean_net_edge_bp": 8.0,
             "standard_error_bp": 2.0},
        ]
        self.assertEqual(select_conservative_threshold(rows), 0.10)

    def test_no_calibration_candidate_returns_none(self):
        rows = [{"threshold": 0.0, "passes": False,
                 "mean_net_edge_bp": -1.0, "standard_error_bp": 2.0}]
        self.assertIsNone(select_conservative_threshold(rows))


if __name__ == "__main__":
    unittest.main()
