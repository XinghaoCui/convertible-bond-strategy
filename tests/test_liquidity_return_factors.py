import unittest

import numpy as np
import pandas as pd

from src.strategy.liquidity_return_factors import (
    cb_amihud_score,
    cb_dollar_volume_stability_score,
    cb_reversal_score,
)


class LiquidityReturnFactorTest(unittest.TestCase):
    def test_five_day_reversal_prefers_recent_loser(self):
        index = pd.bdate_range("2026-01-01", periods=6)
        close = pd.DataFrame(
            {
                "loser": [100, 100, 100, 100, 100, 90],
                "winner": [100, 100, 100, 100, 100, 110],
            },
            index=index,
        )
        score = cb_reversal_score(close, lookback=5)
        self.assertLess(score.iloc[-1]["loser"], score.iloc[-1]["winner"])

    def test_cb_amihud_favors_more_illiquid_bond(self):
        index = pd.bdate_range("2026-01-01", periods=8)
        close = pd.DataFrame(
            {
                "liquid": [100, 101, 100, 102, 101, 103, 102, 104],
                "illiquid": [100, 101, 100, 102, 101, 103, 102, 104],
            },
            index=index,
        )
        volume = pd.DataFrame(
            {"liquid": 1_000_000.0, "illiquid": 100_000.0},
            index=index,
        )
        score = cb_amihud_score(close, volume, window=5, min_periods=4)
        self.assertLess(score.iloc[-1]["illiquid"], score.iloc[-1]["liquid"])

    def test_cb_amihud_window_is_market_days_not_valid_observations(self):
        index = pd.bdate_range("2026-01-01", periods=6)
        close = pd.DataFrame(
            {"x": [100.0, 101.0, np.nan, np.nan, 110.0, 111.0]},
            index=index,
        )
        volume = pd.DataFrame({"x": 1_000_000.0}, index=index)
        score = cb_amihud_score(close, volume, window=3, min_periods=3)
        self.assertTrue(np.isnan(score.iloc[-1]["x"]))

    def test_cb_amihud_is_missing_without_current_market_observation(self):
        index = pd.bdate_range("2026-01-01", periods=7)
        close = pd.DataFrame(
            {"x": [100.0, 101.0, 100.0, 102.0, 101.0, 103.0, np.nan]},
            index=index,
        )
        volume = pd.DataFrame({"x": 1_000_000.0}, index=index)

        score = cb_amihud_score(close, volume, window=5, min_periods=4)

        self.assertFalse(np.isnan(score.iloc[-2]["x"]))
        self.assertTrue(np.isnan(score.iloc[-1]["x"]))

    def test_cb_amihud_is_missing_without_current_positive_volume(self):
        index = pd.bdate_range("2026-01-01", periods=7)
        close = pd.DataFrame(
            {"x": [100.0, 101.0, 100.0, 102.0, 101.0, 103.0, 102.0]},
            index=index,
        )
        volume = pd.DataFrame(
            {"x": [1_000_000.0] * 6 + [0.0]},
            index=index,
        )

        score = cb_amihud_score(close, volume, window=5, min_periods=4)

        self.assertFalse(np.isnan(score.iloc[-2]["x"]))
        self.assertTrue(np.isnan(score.iloc[-1]["x"]))

    def test_volume_stability_prefers_steady_notional(self):
        index = pd.bdate_range("2026-01-01", periods=6)
        close = pd.DataFrame(100.0, index=index, columns=["steady", "unstable"])
        volume = pd.DataFrame(
            {
                "steady": [100.0] * 6,
                "unstable": [10.0, 1_000.0, 20.0, 800.0, 15.0, 1_200.0],
            },
            index=index,
        )
        score = cb_dollar_volume_stability_score(
            close,
            volume,
            window=5,
            min_periods=4,
        )
        self.assertLess(score.iloc[-1]["steady"], score.iloc[-1]["unstable"])

    def test_volume_stability_is_missing_without_current_observation(self):
        index = pd.bdate_range("2026-01-01", periods=7)
        close = pd.DataFrame(
            {"x": [100.0, 101.0, 100.0, 102.0, 101.0, 103.0, np.nan]},
            index=index,
        )
        volume = pd.DataFrame({"x": 1_000_000.0}, index=index)

        score = cb_dollar_volume_stability_score(
            close,
            volume,
            window=5,
            min_periods=4,
        )

        self.assertFalse(np.isnan(score.iloc[-2]["x"]))
        self.assertTrue(np.isnan(score.iloc[-1]["x"]))


if __name__ == "__main__":
    unittest.main()
