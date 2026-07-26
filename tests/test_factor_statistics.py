from __future__ import annotations

import json
import unittest

import numpy as np
import pandas as pd

from src.backtest.factor_statistics import moving_block_max_mean_test
from src.backtest.run_recent_factor_mining import (
    _delta,
    _json_default,
    _label_window,
    _proxy_quintile_audit,
    _weekly_returns,
)


class FactorStatisticsTest(unittest.TestCase):
    def test_adjusted_pvalues_penalize_multiple_candidates(self):
        frame = pd.DataFrame({
            "strong": [0.02] * 24,
            "null": [0.0] * 24,
        })
        result = moving_block_max_mean_test(
            frame, block_size=4, n_boot=199, seed=7,
        )

        self.assertEqual(result["n_obs"], 24)
        self.assertLessEqual(result["raw_pvalue"]["strong"], 0.01)
        self.assertLessEqual(result["adjusted_pvalue"]["strong"], 0.01)
        self.assertEqual(result["adjusted_pvalue"]["null"], 1.0)
        self.assertGreaterEqual(
            result["adjusted_pvalue"]["strong"], result["raw_pvalue"]["strong"],
        )

    def test_same_seed_is_deterministic_and_drops_incomplete_rows(self):
        frame = pd.DataFrame({
            "A": [0.01, None, -0.01, 0.02, 0.0],
            "B": [0.0, 0.01, -0.01, 0.01, 0.0],
        })
        left = moving_block_max_mean_test(frame, block_size=2, n_boot=99, seed=11)
        right = moving_block_max_mean_test(frame, block_size=2, n_boot=99, seed=11)

        self.assertEqual(left, right)
        self.assertEqual(left["n_obs"], 4)

    def test_rejects_invalid_bootstrap_configuration(self):
        frame = pd.DataFrame({"A": [0.01]})
        with self.assertRaises(ValueError):
            moving_block_max_mean_test(frame, block_size=0)
        with self.assertRaises(ValueError):
            moving_block_max_mean_test(frame, n_boot=0)

    def test_numpy_gate_scalars_are_json_serializable(self):
        payload = {"passed": np.bool_(True), "count": np.int64(4), "score": np.float64(0.1)}
        encoded = json.dumps(payload, default=_json_default)
        self.assertEqual(json.loads(encoded), {"passed": True, "count": 4, "score": 0.1})

    def test_weekly_returns_keep_cross_holiday_move(self):
        nav = pd.Series(
            [1.0, 1.1],
            index=pd.to_datetime(["2025-01-03", "2025-01-17"]),
        )
        weekly = _weekly_returns(nav, start=pd.Timestamp("2025-01-01"))

        self.assertEqual(len(weekly), 1)
        self.assertAlmostEqual(float(weekly.iloc[-1]), 0.10)

    def test_label_window_requires_complete_entry_exit_inside_slice(self):
        rows = pd.DataFrame({
            "signal_date": pd.to_datetime(["2024-12-27", "2025-01-03"]),
            "entry_date": pd.to_datetime(["2024-12-30", "2025-01-06"]),
            "exit_date": pd.to_datetime(["2025-01-06", "2025-01-13"]),
        })
        pre = _label_window(rows, end=pd.Timestamp("2024-12-31"))
        post = _label_window(rows, start=pd.Timestamp("2025-01-01"))

        self.assertTrue(pre.empty)
        self.assertEqual(post["signal_date"].tolist(), [pd.Timestamp("2025-01-03")])

    def test_delta_uses_unrounded_gate_values(self):
        baseline = {
            "cagr_pct": 10.0,
            "sharpe": 1.0,
            "max_drawdown_pct": -10.0,
            "annual_turnover_pct": 100.0,
            "_gate_raw": {
                "cagr_pct": 10.004,
                "sharpe": 1.004,
                "max_drawdown_pct": -10.004,
                "annual_turnover_pct": 100.04,
            },
        }
        candidate = {
            "cagr_pct": 11.0,
            "sharpe": 1.1,
            "max_drawdown_pct": -11.0,
            "annual_turnover_pct": 110.0,
            "_gate_raw": {
                "cagr_pct": 11.003,
                "sharpe": 1.103,
                "max_drawdown_pct": -11.003,
                "annual_turnover_pct": 110.03,
            },
        }
        delta = _delta(candidate, baseline)

        self.assertAlmostEqual(delta["cagr_pp"], 0.999)
        self.assertAlmostEqual(delta["sharpe"], 0.099)
        self.assertAlmostEqual(delta["max_drawdown_pp"], -0.999)
        self.assertGreater(delta["annual_turnover_ratio"], 1.099)

    def test_proxy_audit_reports_each_factor_quintile(self):
        rows = pd.DataFrame({
            "signal_date": [pd.Timestamp("2025-01-03")] * 10,
            "entry_date": [pd.Timestamp("2025-01-06")] * 10,
            "exit_date": [pd.Timestamp("2025-01-13")] * 10,
            "factor": list(range(10)),
            "forward_return": [0.01] * 10,
            "label_is_proxy": [True, False] + [False] * 8,
        })
        audit = _proxy_quintile_audit(
            rows, "factor", pd.Timestamp("2025-01-01"),
        )

        self.assertEqual(set(audit), {"1", "2", "3", "4", "5"})
        self.assertEqual(audit["1"]["rows"], 2)
        self.assertEqual(audit["1"]["proxy_labels"], 1)
        self.assertEqual(audit["1"]["proxy_pct"], 50.0)
        self.assertEqual(audit["5"]["proxy_labels"], 0)


if __name__ == "__main__":
    unittest.main()
