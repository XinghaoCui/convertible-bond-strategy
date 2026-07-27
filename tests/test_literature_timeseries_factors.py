import unittest

import numpy as np
import pandas as pd

from src.strategy.literature_timeseries_factors import (
    FACTOR_NAMES,
    build_literature_timeseries_signals,
    parity_floor_ratio,
    rolling_observed_zscore,
)


class LiteratureTimeseriesFactorTest(unittest.TestCase):
    def test_zscore_uses_population_std_and_current_observation(self):
        values = pd.DataFrame({"A": [1.0, 2.0, 3.0]})

        result = rolling_observed_zscore(values, window=3, min_periods=3)

        self.assertAlmostEqual(result.at[2, "A"], np.sqrt(1.5), places=10)
        self.assertTrue(result.loc[:1, "A"].isna().all())

    def test_zscore_counts_valid_observations_not_missing_dates(self):
        values = pd.DataFrame({"A": [1.0, np.nan, 2.0, 3.0]})

        result = rolling_observed_zscore(values, window=3, min_periods=3)

        self.assertTrue(np.isnan(result.at[1, "A"]))
        self.assertAlmostEqual(result.at[3, "A"], np.sqrt(1.5), places=10)

    def test_constant_window_has_no_artificial_signal(self):
        values = pd.DataFrame({"A": [2.0, 2.0, 2.0]})

        result = rolling_observed_zscore(values, window=3, min_periods=3)

        self.assertTrue(np.isnan(result.at[2, "A"]))

    def test_parity_floor_ratio_rejects_invalid_floor(self):
        parity = pd.DataFrame({"A": [80.0, 90.0, -1.0]})
        floor = pd.DataFrame({"A": [100.0, 0.0, 100.0]})

        result = parity_floor_ratio(parity, floor)

        self.assertAlmostEqual(result.at[0, "A"], 0.8)
        self.assertTrue(result.loc[1:, "A"].isna().all())

    def test_future_rows_do_not_change_historical_zscores(self):
        before = pd.DataFrame({"A": [1.0, 2.0, 4.0, 3.0]})
        after = pd.concat(
            [before, pd.DataFrame({"A": [1000.0]}, index=[4])],
        )

        old = rolling_observed_zscore(before, window=3, min_periods=2)
        extended = rolling_observed_zscore(after, window=3, min_periods=2)

        pd.testing.assert_series_equal(old["A"], extended.loc[old.index, "A"])

    def test_builder_returns_frozen_registry_and_alignment(self):
        index = pd.date_range("2025-01-01", periods=130, freq="B")
        columns = ["A", "B"]
        base = pd.DataFrame(
            np.arange(260, dtype=float).reshape(130, 2) + 100.0,
            index=index,
            columns=columns,
        )

        signals = build_literature_timeseries_signals(
            base,
            base / 10.0,
            base * 0.8,
            base * 0.7,
        )

        self.assertEqual(tuple(signals), FACTOR_NAMES)
        for signal in signals.values():
            self.assertTrue(signal.index.equals(index))
            self.assertTrue(signal.columns.equals(pd.Index(columns)))

    def test_invalid_window_is_rejected(self):
        values = pd.DataFrame({"A": [1.0]})

        with self.assertRaises(ValueError):
            rolling_observed_zscore(values, window=2, min_periods=3)

    def test_unsorted_and_duplicate_dates_are_rejected(self):
        unsorted = pd.DataFrame(
            {"A": [1.0, 2.0]},
            index=pd.to_datetime(["2025-01-02", "2025-01-01"]),
        )
        duplicate = pd.DataFrame(
            {"A": [1.0, 2.0]},
            index=pd.to_datetime(["2025-01-01", "2025-01-01"]),
        )

        with self.assertRaises(ValueError):
            rolling_observed_zscore(unsorted, window=2, min_periods=2)
        with self.assertRaises(ValueError):
            rolling_observed_zscore(duplicate, window=2, min_periods=2)


if __name__ == "__main__":
    unittest.main()
