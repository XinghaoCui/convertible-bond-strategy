from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.strategy.recent_factors import (
    build_recent_factor_signals,
    cheap_option_proxy,
    downside_semivolatility,
    realized_signed_jump,
    simple_returns,
)


class RecentFactorTest(unittest.TestCase):
    def test_returns_exclude_suspension_and_first_resumption_move(self):
        idx = pd.date_range("2025-01-01", periods=5, freq="B")
        prices = pd.DataFrame(
            {"A": [100.0, 101.0, np.nan, 110.0, 111.0]},
            index=idx,
        )
        returns = simple_returns(prices)

        self.assertAlmostEqual(float(returns.loc[idx[1], "A"]), 0.01)
        self.assertTrue(np.isnan(returns.loc[idx[2], "A"]))
        self.assertTrue(np.isnan(returns.loc[idx[3], "A"]))
        self.assertAlmostEqual(
            float(returns.loc[idx[4], "A"]),
            111.0 / 110.0 - 1.0,
        )

    def test_returns_for_complete_prices_match_previous_normal_result(self):
        idx = pd.date_range("2025-01-01", periods=5, freq="B")
        prices = pd.DataFrame(
            {
                "A": [100.0, 101.0, 99.0, 102.0, 103.0],
                "B": [80.0, 80.0, 82.0, 81.0, 84.0],
            },
            index=idx,
        )
        expected = prices.ffill().pct_change(fill_method=None)

        pd.testing.assert_frame_equal(simple_returns(prices), expected)

    def test_unadjusted_stock_jump_is_missing_not_clipped(self):
        idx = pd.date_range("2025-01-01", periods=4, freq="B")
        prices = pd.DataFrame({"A": [10.0, 10.5, 5.0, 5.5]}, index=idx)
        returns = simple_returns(prices, max_abs_return=0.22)

        self.assertAlmostEqual(float(returns.loc[idx[1], "A"]), 0.05)
        self.assertTrue(np.isnan(returns.loc[idx[2], "A"]))
        self.assertAlmostEqual(float(returns.loc[idx[3], "A"]), 0.10)

    def test_downside_semivolatility_only_penalizes_negative_days(self):
        idx = pd.date_range("2025-01-01", periods=4, freq="B")
        returns = pd.DataFrame({
            "up": [0.01, 0.02, 0.01, 0.02],
            "down": [-0.01, -0.02, -0.01, -0.02],
        }, index=idx)
        signal = downside_semivolatility(
            returns, window=4, min_periods=4, annualization=1,
        )

        self.assertEqual(float(signal.iloc[-1]["up"]), 0.0)
        self.assertGreater(float(signal.iloc[-1]["down"]), 0.0)

    def test_rsj_sign_tracks_upside_vs_downside_variation(self):
        idx = pd.date_range("2025-01-01", periods=4, freq="B")
        returns = pd.DataFrame({
            "up": [0.03, 0.02, -0.01, -0.01],
            "down": [0.01, 0.01, -0.03, -0.02],
            "flat": [0.0, 0.0, 0.0, 0.0],
        }, index=idx)
        rsj = realized_signed_jump(returns, window=4, min_periods=4)

        self.assertGreater(float(rsj.iloc[-1]["up"]), 0.0)
        self.assertLess(float(rsj.iloc[-1]["down"]), 0.0)
        self.assertTrue(np.isnan(rsj.iloc[-1]["flat"]))

    def test_cheap_option_proxy_prefers_low_premium_high_vol(self):
        idx = pd.to_datetime(["2025-01-03"])
        premium = pd.DataFrame({"A": [5.0], "B": [30.0]}, index=idx)
        stock_vol = pd.DataFrame({"A": [0.50], "B": [0.10]}, index=idx)
        score = cheap_option_proxy(premium, stock_vol)

        self.assertLess(float(score.loc[idx[0], "A"]), float(score.loc[idx[0], "B"]))

    def test_future_row_does_not_change_past_signal(self):
        idx = pd.date_range("2025-01-01", periods=8, freq="B")
        stock = pd.DataFrame({
            "A": [10.0, 10.2, 10.1, 10.3, 10.0, 10.4, 10.2, 10.5],
            "B": [8.0, 7.9, 8.1, 8.0, 8.2, 8.1, 8.3, 8.2],
        }, index=idx)
        cb = stock + 100.0
        premium = pd.DataFrame({"A": 10.0, "B": 20.0}, index=idx)
        before = build_recent_factor_signals(
            stock, cb, premium, window=4, min_periods=3,
        )

        future = idx[-1] + pd.offsets.BDay(1)
        stock_later = pd.concat([
            stock,
            pd.DataFrame({"A": [1000.0], "B": [1.0]}, index=[future]),
        ])
        cb_later = pd.concat([
            cb,
            pd.DataFrame({"A": [500.0], "B": [20.0]}, index=[future]),
        ])
        premium_later = pd.concat([
            premium,
            pd.DataFrame({"A": [100.0], "B": [1.0]}, index=[future]),
        ])
        after = build_recent_factor_signals(
            stock_later, cb_later, premium_later, window=4, min_periods=3,
        )

        for name, signal in before.items():
            pd.testing.assert_frame_equal(signal, after[name].loc[idx], check_freq=False)


if __name__ == "__main__":
    unittest.main()
