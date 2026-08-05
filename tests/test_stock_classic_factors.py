import unittest

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from src.strategy.stock_classic_factors import (
    FACTOR_NAMES,
    build_stock_classic_factor_signals,
    compounded_return,
    stock_lowvol_60_score,
    stock_max_return_20_score,
    stock_momentum_12_1_score,
    stock_reversal_20_score,
    stock_skewness_60_score,
)


class StockClassicFactorTest(unittest.TestCase):
    def test_compounded_return_respects_skip(self):
        dates = pd.date_range("2024-01-01", periods=8, freq="D")
        returns = pd.DataFrame({"a": [0.01] * 8}, index=dates)

        value = compounded_return(
            returns,
            window=3,
            min_periods=3,
            skip=2,
        ).iloc[-1, 0]

        self.assertAlmostEqual(value, 1.01**3 - 1.0, places=12)

    def test_momentum_and_reversal_have_frozen_lower_is_better_directions(self):
        dates = pd.date_range("2024-01-01", periods=12, freq="D")
        close = pd.DataFrame({
            "winner": 100.0 * 1.01 ** np.arange(12),
            "loser": 100.0 * 0.99 ** np.arange(12),
        }, index=dates)

        momentum = stock_momentum_12_1_score(
            close,
            window=4,
            skip=2,
            min_periods=4,
        )
        reversal = stock_reversal_20_score(
            close,
            window=4,
            min_periods=4,
        )

        self.assertLess(momentum.iloc[-1]["winner"], momentum.iloc[-1]["loser"])
        self.assertLess(reversal.iloc[-1]["loser"], reversal.iloc[-1]["winner"])

    def test_unadjusted_corporate_action_jump_is_not_a_signal(self):
        dates = pd.date_range("2024-01-01", periods=3, freq="D")
        close = pd.DataFrame({"a": [100.0, 200.0, 202.0]}, index=dates)

        reversal = stock_reversal_20_score(
            close,
            window=1,
            min_periods=1,
        )
        maximum = stock_max_return_20_score(
            close,
            window=1,
            min_periods=1,
        )

        self.assertTrue(pd.isna(reversal.iloc[1, 0]))
        self.assertTrue(pd.isna(maximum.iloc[1, 0]))
        self.assertAlmostEqual(reversal.iloc[2, 0], 0.01, places=12)

    def test_lowvol_max_and_skew_have_common_axes(self):
        dates = pd.date_range("2024-01-01", periods=80, freq="D")
        close = pd.DataFrame({
            "steady": 100.0 * 1.001 ** np.arange(80),
            "jumpy": 100.0 * np.cumprod(
                np.where(np.arange(80) % 2 == 0, 1.02, 0.98)
            ),
        }, index=dates)

        lowvol = stock_lowvol_60_score(close, window=20, min_periods=15)
        maximum = stock_max_return_20_score(close, window=20, min_periods=15)
        skew = stock_skewness_60_score(close, window=20, min_periods=15)

        self.assertEqual(lowvol.shape, close.shape)
        self.assertEqual(maximum.shape, close.shape)
        self.assertEqual(skew.shape, close.shape)
        self.assertLess(lowvol.iloc[-1]["steady"], lowvol.iloc[-1]["jumpy"])
        self.assertLess(maximum.iloc[-1]["steady"], maximum.iloc[-1]["jumpy"])

    def test_future_prices_cannot_rewrite_past_scores(self):
        dates = pd.bdate_range("2022-01-03", periods=330)
        base = pd.DataFrame({
            "a": 100.0 * np.exp(np.linspace(0.0, 0.3, len(dates))),
            "b": 100.0 * np.exp(np.linspace(0.0, -0.2, len(dates))),
        }, index=dates)
        changed = base.copy()
        cutoff = dates[280]
        changed.loc[changed.index > cutoff, "a"] *= 1.15
        changed.loc[changed.index > cutoff, "b"] *= 0.85

        original = build_stock_classic_factor_signals(base)
        mutated = build_stock_classic_factor_signals(changed)

        self.assertEqual(tuple(original), FACTOR_NAMES)
        for name in FACTOR_NAMES:
            assert_frame_equal(
                original[name].loc[:cutoff],
                mutated[name].loc[:cutoff],
            )

    def test_invalid_compound_parameters_fail_closed(self):
        frame = pd.DataFrame([[0.0]])

        with self.assertRaises(ValueError):
            compounded_return(frame, window=0, min_periods=1)
        with self.assertRaises(ValueError):
            compounded_return(frame, window=2, min_periods=3)
        with self.assertRaises(ValueError):
            compounded_return(frame, window=2, min_periods=1, skip=-1)


if __name__ == "__main__":
    unittest.main()
