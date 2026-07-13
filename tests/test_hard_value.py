import unittest

import numpy as np
import pandas as pd

from src.strategy.hard_value import hard_value_residual_from_wides


class HardValueResidualTest(unittest.TestCase):
    def _frame(self, values):
        return pd.DataFrame([values], index=pd.to_datetime(["2025-01-03"]),
                            columns=["A", "B", "C"])

    def test_uses_stronger_of_floor_and_conversion_value(self):
        price = self._frame([110.0, 110.0, 100.0])
        floor = self._frame([100.0, 100.0, 100.0])
        conv = self._frame([120.0, 80.0, 100.0])
        score = hard_value_residual_from_wides(price, floor, conv)

        self.assertAlmostEqual(score.loc[score.index[0], "A"], -10.0 / 110.0)
        self.assertAlmostEqual(score.loc[score.index[0], "B"], 10.0 / 110.0)
        self.assertAlmostEqual(score.loc[score.index[0], "C"], 0.0)
        self.assertLess(score.loc[score.index[0], "A"], score.loc[score.index[0], "B"])

    def test_floor_health_guard_rejects_credit_gap(self):
        price = self._frame([89.9, 90.0, 110.0])
        floor = self._frame([100.0, 100.0, 100.0])
        conv = self._frame([80.0, 80.0, 80.0])
        score = hard_value_residual_from_wides(price, floor, conv)

        self.assertTrue(np.isnan(score.loc[score.index[0], "A"]))
        self.assertAlmostEqual(score.loc[score.index[0], "B"], -10.0 / 90.0)

    def test_score_is_scale_invariant(self):
        price = self._frame([110.0, 120.0, 130.0])
        floor = self._frame([100.0, 100.0, 100.0])
        conv = self._frame([120.0, 100.0, 140.0])
        score = hard_value_residual_from_wides(price, floor, conv)
        scaled = hard_value_residual_from_wides(price * 2, floor * 2, conv * 2)
        pd.testing.assert_frame_equal(score, scaled)

    def test_invalid_inputs_remain_missing(self):
        price = self._frame([0.0, 110.0, 110.0])
        floor = self._frame([100.0, np.nan, 100.0])
        conv = self._frame([120.0, 120.0, np.nan])
        score = hard_value_residual_from_wides(price, floor, conv)
        self.assertTrue(score.isna().all(axis=None))

    def test_guard_parameter_is_validated(self):
        frame = self._frame([100.0, 100.0, 100.0])
        with self.assertRaises(ValueError):
            hard_value_residual_from_wides(frame, frame, frame, floor_health_ratio=0)


if __name__ == "__main__":
    unittest.main()
