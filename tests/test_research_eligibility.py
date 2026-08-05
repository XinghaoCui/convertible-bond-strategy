from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.backtest.research_eligibility import observed_signal_day_mask


class ResearchEligibilityTest(unittest.TestCase):
    def test_requires_current_finite_raw_score_and_positive_close(self) -> None:
        index = pd.to_datetime(["2026-01-05", "2026-01-06"])
        raw = pd.DataFrame(
            {
                "valid": [100.0, 101.0],
                "missing_raw": [100.0, np.nan],
                "missing_close": [100.0, 101.0],
                "infinite": [100.0, np.inf],
            },
            index=index,
        )
        close = pd.DataFrame(
            {
                "valid": [100.0, 101.0],
                "missing_raw": [100.0, 101.0],
                "missing_close": [100.0, np.nan],
                "infinite": [100.0, 101.0],
            },
            index=index,
        )

        mask = observed_signal_day_mask(raw, close)

        self.assertTrue(mask.iloc[-1]["valid"])
        self.assertFalse(mask.iloc[-1]["missing_raw"])
        self.assertFalse(mask.iloc[-1]["missing_close"])
        self.assertFalse(mask.iloc[-1]["infinite"])

    def test_reindexes_close_to_raw_axes(self) -> None:
        raw = pd.DataFrame(
            {"a": [100.0], "b": [101.0]},
            index=pd.to_datetime(["2026-01-05"]),
        )
        close = pd.DataFrame(
            {"b": [101.0], "extra": [99.0]},
            index=pd.to_datetime(["2026-01-05"]),
        )

        mask = observed_signal_day_mask(raw, close)

        self.assertEqual(mask.columns.tolist(), ["a", "b"])
        self.assertFalse(mask.iloc[0]["a"])
        self.assertTrue(mask.iloc[0]["b"])
