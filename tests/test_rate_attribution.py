import unittest

import numpy as np
import pandas as pd

from src.backtest.rate_attribution import (
    annual_attribution,
    build_weekly_frame,
    hac_ols,
    joint_regime_summary,
    rate_regime_summary,
    rolling_exposures,
)
from src.backtest.run_rate_attribution import _raw_coverage_limit


class RateAttributionTest(unittest.TestCase):
    def test_raw_coverage_limit_reports_tied_endpoints_honestly(self):
        label, limiting_end, note = _raw_coverage_limit({
            "主策略": pd.Timestamp("2026-07-24"),
            "中证转债": pd.Timestamp("2026-07-24"),
            "沪深300": pd.Timestamp("2026-07-24"),
        })

        self.assertEqual(label, "主策略、中证转债、沪深300")
        self.assertEqual(limiting_end, pd.Timestamp("2026-07-24"))
        self.assertIn("3条原始序列共同截至2026-07-24", note)
        self.assertNotIn("受最早原始序列", note)

    def test_raw_coverage_limit_identifies_only_stale_series(self):
        label, limiting_end, note = _raw_coverage_limit({
            "主策略": pd.Timestamp("2026-07-24"),
            "沪深300": pd.Timestamp("2026-07-15"),
        })

        self.assertEqual(label, "沪深300")
        self.assertEqual(limiting_end, pd.Timestamp("2026-07-15"))
        self.assertIn("最早原始序列“沪深300”", note)

    def test_weekly_frame_excludes_incomplete_current_week(self):
        dates = pd.bdate_range("2026-06-29", "2026-07-15")
        base = pd.Series(np.arange(len(dates), dtype=float) + 100.0, index=dates)
        frame = build_weekly_frame(base, base * 2, base * 0 + 1.7, base * 3)
        self.assertEqual(frame.index.max(), pd.Timestamp("2026-07-10"))
        self.assertTrue({
            "strategy_return", "cb_return", "equity_return", "yield_change_bp",
        }.issubset(frame.columns))

    def test_hac_ols_recovers_known_coefficients(self):
        rng = np.random.default_rng(7)
        n = 400
        rate = rng.normal(0, 4, n)
        equity = rng.normal(0, 0.02, n)
        noise = rng.normal(0, 0.001, n)
        y = 0.001 - 0.0002 * rate + 0.35 * equity + noise
        frame = pd.DataFrame({"y": y, "rate": rate, "equity": equity})
        result = hac_ols(frame, "y", ["rate", "equity"], max_lag=4)
        self.assertAlmostEqual(result["terms"]["rate"]["coefficient"], -0.0002, places=5)
        self.assertAlmostEqual(result["terms"]["equity"]["coefficient"], 0.35, places=2)
        self.assertGreater(result["r_squared"], 0.9)

    def test_rate_regimes_use_explicit_five_bp_threshold(self):
        frame = pd.DataFrame({
            "yield_change_bp": [-6.0, -1.0, 7.0],
            "cb_return": [0.01, 0.00, -0.01],
            "strategy_return": [0.02, 0.01, -0.005],
            "active_return": [0.01, 0.01, 0.005],
            "equity_return": [0.01, -0.01, 0.02],
        })
        result = rate_regime_summary(frame).set_index("regime")
        self.assertEqual(int(result.loc["falling", "weeks"]), 1)
        self.assertEqual(int(result.loc["stable", "weeks"]), 1)
        self.assertEqual(int(result.loc["rising", "weeks"]), 1)

    def test_joint_regimes_cover_every_week_once(self):
        frame = pd.DataFrame({
            "yield_change_bp": [-1.0, -1.0, 1.0, 1.0],
            "cb_return": [0.01, -0.01, 0.02, -0.02],
            "strategy_return": [0.01, -0.01, 0.02, -0.02],
            "active_return": [0.0, 0.0, 0.0, 0.0],
            "equity_return": [0.01, -0.01, 0.01, -0.01],
        })
        result = joint_regime_summary(frame)
        self.assertEqual(int(result["weeks"].sum()), 4)
        self.assertTrue((result["weeks"] == 1).all())

    def test_annual_attribution_compounds_weekly_returns(self):
        index = pd.to_datetime(["2025-01-03", "2025-01-10"])
        frame = pd.DataFrame({
            "strategy_return": [0.10, 0.10],
            "cb_return": [0.05, 0.05],
            "equity_return": [0.02, 0.02],
            "yield_pct": [2.0, 1.9],
        }, index=index)
        row = annual_attribution(frame).iloc[0]
        self.assertAlmostEqual(float(row["strategy_return_pct"]), 21.0)
        self.assertAlmostEqual(float(row["cb_index_return_pct"]), 10.25)
        self.assertAlmostEqual(float(row["yield_change_bp"]), -10.0)

    def test_annual_rate_change_includes_first_cross_year_week(self):
        index = pd.to_datetime(["2025-01-03", "2025-01-10"])
        frame = pd.DataFrame({
            "strategy_return": [0.01, 0.01],
            "cb_return": [0.01, 0.01],
            "equity_return": [0.01, 0.01],
            "yield_pct": [1.9, 1.8],
            # The first row moved from 2.0% at the final 2024 observation.
            "yield_change_bp": [-10.0, -10.0],
        }, index=index)

        row = annual_attribution(frame).iloc[0]

        self.assertAlmostEqual(float(row["yield_start_pct"]), 2.0)
        self.assertAlmostEqual(float(row["yield_end_pct"]), 1.8)
        self.assertAlmostEqual(float(row["yield_change_bp"]), -20.0)

    def test_rolling_exposure_recovers_constant_beta(self):
        index = pd.date_range("2024-01-05", periods=80, freq="W-FRI")
        rate = pd.Series(np.linspace(-5, 5, len(index)), index=index)
        cb = rate * -0.0001
        frame = pd.DataFrame({
            "yield_change_bp": rate,
            "cb_return": cb,
            "strategy_return": cb * 0.8,
            "active_return": cb * -0.2,
            "equity_return": np.zeros(len(index)),
        })
        result = rolling_exposures(frame, window=52).dropna()
        self.assertAlmostEqual(float(result["cb_rate_beta_pct_per_10bp"].iloc[-1]), -0.1, places=6)
        self.assertAlmostEqual(float(result["strategy_cb_beta"].iloc[-1]), 0.8, places=6)


if __name__ == "__main__":
    unittest.main()
