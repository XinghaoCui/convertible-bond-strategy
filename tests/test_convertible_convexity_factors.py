import unittest

import numpy as np
import pandas as pd

from src.strategy.convertible_convexity_factors import (
    FACTOR_NAMES,
    parity_floor_balance_distance,
    realized_convexity_asymmetry_60,
)


def _close_from_returns(returns: np.ndarray) -> np.ndarray:
    return 100.0 * np.r_[1.0, np.cumprod(1.0 + returns)]


def _convexity_frames(
    up_beta: float,
    down_beta: float,
    *,
    periods: int = 60,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    stock_returns = np.resize(np.array([0.01, -0.01]), periods - 1)
    cb_returns = np.where(
        stock_returns > 0.0,
        up_beta * stock_returns,
        down_beta * stock_returns,
    )
    index = pd.bdate_range("2026-01-01", periods=periods)
    return (
        pd.DataFrame({"110001": _close_from_returns(cb_returns)}, index=index),
        pd.DataFrame({"110001": _close_from_returns(stock_returns)}, index=index),
    )


class ConvertibleConvexityFactorTest(unittest.TestCase):
    def test_realized_convexity_uses_fixed_60_close_day_window_and_formula(self):
        cb_close, stock_close = _convexity_frames(0.8, 1.2)

        score = realized_convexity_asymmetry_60(cb_close, stock_close)

        self.assertTrue(score.iloc[:-1].isna().all().all())
        self.assertAlmostEqual(score.iloc[-1, 0], 0.4, places=12)

    def test_lower_asymmetry_score_is_preferred(self):
        cb_a, stock = _convexity_frames(0.9, 0.3)
        cb_b, _ = _convexity_frames(0.5, 1.1)
        cb_close = pd.concat(
            [cb_a.rename(columns={"110001": "low"}), cb_b.rename(columns={"110001": "high"})],
            axis=1,
        )
        stock_close = pd.concat(
            [stock.rename(columns={"110001": "low"}), stock.rename(columns={"110001": "high"})],
            axis=1,
        )

        score = realized_convexity_asymmetry_60(cb_close, stock_close)

        self.assertLess(score.iloc[-1]["low"], score.iloc[-1]["high"])

    def test_window_does_not_reach_across_long_suspension(self):
        cb_close, stock_close = _convexity_frames(0.8, 1.2, periods=120)
        cb_close.iloc[70:91, 0] = np.nan
        stock_close.iloc[70:91, 0] = np.nan

        score = realized_convexity_asymmetry_60(cb_close, stock_close)

        self.assertTrue(np.isnan(score.iloc[-1, 0]))

    def test_resumption_and_large_stock_moves_are_not_return_pairs(self):
        cb_close, stock_close = _convexity_frames(0.8, 1.2)
        # Fourteen missing return pairs leave exactly 45 valid pairs.
        cb_close.iloc[10:23, 0] = np.nan
        self.assertTrue(
            np.isfinite(realized_convexity_asymmetry_60(cb_close, stock_close).iloc[-1, 0]),
        )
        # This above-22% stock jump is excluded rather than treated as an
        # ordinary observation.
        guarded_stock = stock_close.copy()
        guarded_stock.iloc[40, 0] *= 1.25

        score = realized_convexity_asymmetry_60(cb_close, guarded_stock)

        self.assertTrue(np.isnan(score.iloc[-1, 0]))

    def test_one_sided_or_zero_denominator_input_has_no_score(self):
        index = pd.bdate_range("2026-01-01", periods=60)
        stock = pd.DataFrame({"110001": np.linspace(100.0, 159.0, 60)}, index=index)
        cb = stock.copy()

        score = realized_convexity_asymmetry_60(cb, stock)

        self.assertTrue(np.isnan(score.iloc[-1, 0]))

    def test_future_rows_do_not_change_a_historical_score(self):
        cb_close, stock_close = _convexity_frames(0.8, 1.2, periods=80)
        signal_date = cb_close.index[65]
        before = realized_convexity_asymmetry_60(cb_close, stock_close)
        changed_cb = cb_close.copy()
        changed_stock = stock_close.copy()
        changed_cb.iloc[66:, 0] *= 5.0
        changed_stock.iloc[66:, 0] *= 0.5

        after = realized_convexity_asymmetry_60(changed_cb, changed_stock)

        self.assertEqual(before.at[signal_date, "110001"], after.at[signal_date, "110001"])

    def test_axes_must_be_identical_unique_and_ordered(self):
        cb_close, stock_close = _convexity_frames(0.8, 1.2)
        with self.assertRaises(ValueError):
            realized_convexity_asymmetry_60(cb_close, stock_close.iloc[:-1])
        with self.assertRaises(ValueError):
            realized_convexity_asymmetry_60(cb_close.iloc[::-1], stock_close.iloc[::-1])

    def test_parity_floor_distance_rejects_invalid_values_and_prefers_balance(self):
        index = pd.bdate_range("2026-01-01", periods=3)
        parity = pd.DataFrame({"balanced": [100.0, np.inf, 90.0], "far": [200.0, 0.0, 90.0]}, index=index)
        floor = pd.DataFrame({"balanced": [100.0, 100.0, 0.0], "far": [100.0, 100.0, np.nan]}, index=index)

        score = parity_floor_balance_distance(parity, floor)

        self.assertEqual(score.iloc[0]["balanced"], 0.0)
        self.assertLess(score.iloc[0]["balanced"], score.iloc[0]["far"])
        self.assertTrue(score.iloc[1:].isna().all().all())
        self.assertEqual(FACTOR_NAMES, (
            "realized_convexity_asymmetry_60",
            "parity_floor_balance_distance",
        ))


if __name__ == "__main__":
    unittest.main()
