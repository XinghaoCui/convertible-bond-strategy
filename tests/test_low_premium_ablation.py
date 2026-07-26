import unittest
from types import SimpleNamespace

import pandas as pd

from src.backtest.run_low_premium_ablation import (
    build_low_premium_score,
    data_quality_summary,
    drawdown_episode,
    slice_result_metrics,
)


class LowPremiumScoreTest(unittest.TestCase):
    def test_build_score_parses_codes_and_numeric_values(self):
        panel = pd.DataFrame({
            "date": ["2025-01-03", "2025-01-03"],
            "bond_code": ["123", "000456"],
            "premium_pct": ["8.5", "2.0"],
        })
        index = pd.DatetimeIndex(["2025-01-03"])
        columns = pd.Index(["000123", "000456", "000999"])
        score = build_low_premium_score(panel, index, columns)
        self.assertEqual(float(score.loc[index[0], "000123"]), 8.5)
        self.assertEqual(float(score.loc[index[0], "000456"]), 2.0)
        self.assertTrue(pd.isna(score.loc[index[0], "000999"]))

    def test_build_score_rejects_missing_premium_column(self):
        panel = pd.DataFrame({"date": ["2025-01-03"], "bond_code": ["000123"]})
        with self.assertRaisesRegex(ValueError, "premium_pct"):
            build_low_premium_score(panel, pd.DatetimeIndex([]), pd.Index([]))

    def test_build_score_uses_final_fallback_field(self):
        panel = pd.DataFrame({
            "date": ["2025-08-29"],
            "bond_code": ["127033"],
            "premium_em_pct": [pd.NA],
            "premium_recon_pct": [3.25],
            "premium_pct": [3.25],
        })
        index = pd.DatetimeIndex(["2025-08-29"])
        score = build_low_premium_score(panel, index, pd.Index(["127033"]))
        self.assertEqual(float(score.iloc[0, 0]), 3.25)

    def test_data_quality_counts_final_field_fallback(self):
        panel = pd.DataFrame({
            "date": ["2025-08-29", "2025-08-29"],
            "bond_code": ["127033", "127033"],
            "premium_em_pct": [pd.NA, 3.0],
            "premium_pct": [3.25, 3.0],
        })
        quality = data_quality_summary(panel)
        self.assertEqual(quality["fallback_rows"], 1)
        self.assertEqual(quality["duplicate_date_bond_rows"], 1)
        self.assertEqual(quality["premium_pct_coverage_pct"], 100.0)


class LowPremiumMetricTest(unittest.TestCase):
    def test_period_slice_keeps_first_in_period_return(self):
        index = pd.DatetimeIndex(["2024-12-31", "2025-01-02", "2025-01-03"])
        result = SimpleNamespace(
            nav=pd.Series([1.0, 1.1, 1.21], index=index),
            turnover=pd.Series([0.2, 0.2], index=index[1:]),
        )
        metrics = slice_result_metrics(result, pd.Timestamp("2025-01-01"), None)
        self.assertEqual(metrics["total_return_pct"], 21.0)

    def test_drawdown_episode_reports_unrecovered_trough(self):
        index = pd.DatetimeIndex(["2025-01-01", "2025-01-02", "2025-01-03"])
        episode = drawdown_episode(pd.Series([1.0, 0.8, 0.9], index=index))
        self.assertEqual(episode["peak"], "2025-01-01")
        self.assertEqual(episode["trough"], "2025-01-02")
        self.assertIsNone(episode["recovery"])
        self.assertEqual(episode["drawdown_pct"], -20.0)


if __name__ == "__main__":
    unittest.main()
