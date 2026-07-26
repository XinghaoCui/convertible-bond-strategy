from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.strategy.external_alpha import (
    cross_sectional_rank_residual,
    premium_volume_confirmation_score,
    stock_cb_gap_signal,
    trailing_compounded_return,
    volume_acceleration,
)


class ExternalAlphaTest(unittest.TestCase):
    def test_trailing_return_uses_only_current_and_past_rows(self):
        idx = pd.date_range("2025-01-01", periods=8, freq="D")
        original = pd.DataFrame({"A": np.arange(100.0, 108.0)}, index=idx)
        changed = original.copy()
        changed.loc[idx[-1], "A"] = 500.0

        left = trailing_compounded_return(original, window=3, min_periods=3)
        right = trailing_compounded_return(changed, window=3, min_periods=3)

        pd.testing.assert_series_equal(left.loc[:idx[-2], "A"], right.loc[:idx[-2], "A"])
        self.assertNotEqual(left.loc[idx[-1], "A"], right.loc[idx[-1], "A"])

    def test_rank_residual_is_orthogonal_to_control_rank(self):
        idx = pd.to_datetime(["2025-01-03"])
        signal = pd.DataFrame([[0.03, -0.02, -0.01, 0.01]], index=idx, columns=list("ABCD"))
        control = pd.DataFrame([[10.0, 40.0, 20.0, 30.0]], index=idx, columns=list("ABCD"))

        residual = cross_sectional_rank_residual(signal, control, min_count=4).loc[idx[0]]
        control_rank = control.loc[idx[0]].rank(pct=True)

        self.assertAlmostEqual(float(residual.corr(control_rank)), 0.0, places=12)

    def test_stock_cb_gap_prefers_bond_that_lagged_its_stock(self):
        idx = pd.date_range("2025-01-01", periods=6, freq="D")
        columns = ["A", "B", "C"]
        cb = pd.DataFrame({
            "A": [100, 100, 100, 101, 101, 101],
            "B": [100, 100, 100, 104, 104, 104],
            "C": [100, 100, 100, 102, 102, 102],
        }, index=idx, dtype=float)
        stock = pd.DataFrame({
            "A": [100, 100, 100, 110, 110, 110],
            "B": [100, 100, 100, 105, 105, 105],
            "C": [100, 100, 100, 106, 106, 106],
        }, index=idx, dtype=float)
        premium = pd.DataFrame(20.0, index=idx, columns=columns)

        score = stock_cb_gap_signal(
            stock, cb, premium,
            window=3,
            min_periods=3,
            neutralization_min_count=3,
        )

        self.assertLess(score.loc[idx[-1], "A"], score.loc[idx[-1], "C"])
        self.assertLess(score.loc[idx[-1], "C"], score.loc[idx[-1], "B"])

    def test_volume_acceleration_excludes_recent_window_from_baseline(self):
        idx = pd.date_range("2025-01-01", periods=9, freq="D")
        volume = pd.DataFrame({"A": [1, 1, 1, 1, 1, 1, 3, 3, 3]}, index=idx, dtype=float)

        result = volume_acceleration(
            volume,
            fast_window=3,
            slow_window=3,
            slow_min_periods=3,
        )

        self.assertAlmostEqual(float(result.loc[idx[-1], "A"]), np.log(3.0))

    def test_premium_volume_score_rewards_low_premium_and_high_acceleration(self):
        idx = pd.date_range("2025-01-01", periods=25, freq="D")
        premium = pd.DataFrame({
            "A": [10.0] * 25,
            "B": [30.0] * 25,
        }, index=idx)
        volume = pd.DataFrame({
            "A": [1.0] * 20 + [4.0] * 5,
            "B": [2.0] * 25,
        }, index=idx)

        score = premium_volume_confirmation_score(premium, volume)

        self.assertLess(score.loc[idx[-1], "A"], score.loc[idx[-1], "B"])

    def test_invalid_parameters_raise(self):
        frame = pd.DataFrame({"A": [1.0, 2.0]})
        with self.assertRaises(ValueError):
            trailing_compounded_return(frame, window=0, min_periods=1)
        with self.assertRaises(ValueError):
            cross_sectional_rank_residual(frame, frame, min_count=1)
        with self.assertRaises(ValueError):
            volume_acceleration(frame, fast_window=0)


if __name__ == "__main__":
    unittest.main()
