from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.strategy.literature_ohlc_factors import (
    amplitude_gap_score,
    build_literature_ohlc_signals,
    daily_amplitude,
    ideal_amplitude_score,
    stock_price_to_high_score,
)


class LiteratureOhlcFactorTest(unittest.TestCase):
    def test_daily_amplitude_uses_high_over_low_and_rejects_bad_ohlc(self):
        idx = pd.date_range("2025-01-01", periods=3, freq="B")
        high = pd.DataFrame({"A": [11.0, 9.0, 10.0]}, index=idx)
        low = pd.DataFrame({"A": [10.0, 10.0, 0.0]}, index=idx)

        result = daily_amplitude(high, low)

        self.assertAlmostEqual(float(result.iloc[0, 0]), 0.10)
        self.assertTrue(np.isnan(result.iloc[1, 0]))
        self.assertTrue(np.isnan(result.iloc[2, 0]))

    def test_amplitude_gap_prefers_stock_with_more_room_than_bond(self):
        idx = pd.date_range("2025-01-01", periods=3, freq="B")
        cb_low = pd.DataFrame({"A": [100.0] * 3, "B": [100.0] * 3}, index=idx)
        cb_high = pd.DataFrame({"A": [101.0] * 3, "B": [105.0] * 3}, index=idx)
        stock_low = pd.DataFrame({"A": [10.0] * 3, "B": [10.0] * 3}, index=idx)
        stock_high = pd.DataFrame({"A": [11.0] * 3, "B": [10.6] * 3}, index=idx)

        score = amplitude_gap_score(
            cb_high,
            cb_low,
            stock_high,
            stock_low,
            window=3,
            min_periods=3,
        )

        self.assertLess(float(score.iloc[-1]["A"]), float(score.iloc[-1]["B"]))

    def test_ideal_amplitude_is_high_price_tail_minus_low_price_tail(self):
        idx = pd.date_range("2025-01-01", periods=4, freq="B")
        close = pd.DataFrame({"A": [10.01, 10.05, 10.10, 10.15]}, index=idx)
        low = pd.DataFrame({"A": [10.0] * 4}, index=idx)
        high = pd.DataFrame({"A": [12.0, 11.0, 10.5, 10.2]}, index=idx)

        score = ideal_amplitude_score(
            high,
            low,
            close,
            window=4,
            min_periods=4,
            tail_fraction=0.25,
        )

        self.assertAlmostEqual(float(score.iloc[-1, 0]), 0.02 - 0.20)

    def test_amplitude_gap_uses_common_observed_dates(self):
        idx = pd.date_range("2025-01-01", periods=4, freq="B")
        cb_low = pd.DataFrame({"A": [100.0, np.nan, 100.0, 100.0]}, index=idx)
        cb_high = pd.DataFrame({"A": [110.0, np.nan, 120.0, 130.0]}, index=idx)
        stock_low = pd.DataFrame({"A": [10.0, 10.0, np.nan, 10.0]}, index=idx)
        stock_high = pd.DataFrame({"A": [12.0, 14.0, np.nan, 15.0]}, index=idx)

        score = amplitude_gap_score(
            cb_high,
            cb_low,
            stock_high,
            stock_low,
            window=2,
            min_periods=2,
        )

        # Common observations are day 1 (0.20 - 0.10) and day 4
        # (0.50 - 0.30), so the trailing mean difference is 0.15.
        self.assertAlmostEqual(float(score.iloc[-1, 0]), -0.15)
        self.assertTrue(score.iloc[1:3, 0].isna().all())

    def test_price_to_high_prefers_nearer_high_and_guards_split_window(self):
        idx = pd.date_range("2025-01-01", periods=5, freq="B")
        clean = pd.DataFrame(
            {
                "near": [10.0, 11.0, 12.0, 11.8, 12.0],
                "far": [10.0, 11.0, 12.0, 10.0, 9.0],
                "split": [10.0, 10.1, 5.0, 5.1, 5.2],
            },
            index=idx,
        )

        score = stock_price_to_high_score(
            clean,
            window=5,
            min_periods=4,
            max_abs_return=0.22,
        )

        self.assertLess(float(score.iloc[-1]["near"]), float(score.iloc[-1]["far"]))
        self.assertTrue(np.isnan(score.iloc[-1]["split"]))

    def test_price_to_high_does_not_treat_suspension_gap_as_one_day_jump(self):
        idx = pd.date_range("2025-01-01", periods=5, freq="B")
        close = pd.DataFrame(
            {"A": [10.0, np.nan, np.nan, 13.0, 13.2]},
            index=idx,
        )

        score = stock_price_to_high_score(
            close,
            window=3,
            min_periods=2,
            max_abs_return=0.22,
        )

        self.assertAlmostEqual(float(score.iloc[-1, 0]), -1.0)

    def test_ideal_amplitude_rejects_bad_close_and_flat_price_state(self):
        idx = pd.date_range("2025-01-01", periods=4, freq="B")
        low = pd.DataFrame({"A": [9.0] * 4, "B": [9.0] * 4}, index=idx)
        high = pd.DataFrame({"A": [11.0] * 4, "B": [11.0] * 4}, index=idx)
        close = pd.DataFrame(
            {
                "A": [10.0, 10.2, 12.0, 10.4],
                "B": [10.0] * 4,
            },
            index=idx,
        )

        score = ideal_amplitude_score(
            high,
            low,
            close,
            window=4,
            min_periods=4,
        )

        self.assertTrue(score.iloc[-1].isna().all())

    def test_unsorted_or_duplicate_dates_are_rejected(self):
        unsorted = pd.DataFrame(
            {"A": [10.0, 11.0]},
            index=pd.to_datetime(["2025-01-02", "2025-01-01"]),
        )
        duplicate = pd.DataFrame(
            {"A": [10.0, 11.0]},
            index=pd.to_datetime(["2025-01-01", "2025-01-01"]),
        )

        with self.assertRaises(ValueError):
            stock_price_to_high_score(unsorted, window=2, min_periods=2)
        with self.assertRaises(ValueError):
            daily_amplitude(duplicate, duplicate)

    def test_builder_requires_stock_data_already_mapped_to_bond_axes(self):
        idx = pd.date_range("2025-01-01", periods=4, freq="B")
        bond = pd.DataFrame({"110001": [10.0] * 4}, index=idx)
        stock = pd.DataFrame({"000001": [10.0] * 4}, index=idx)

        with self.assertRaisesRegex(ValueError, "map stock codes"):
            build_literature_ohlc_signals(
                bond,
                bond,
                bond,
                stock,
                stock,
                stock,
            )

    def test_future_rows_do_not_change_past_factor_values(self):
        idx = pd.date_range("2025-01-01", periods=5, freq="B")
        close = pd.DataFrame({"A": [10.0, 10.5, 11.0, 10.8, 11.2]}, index=idx)
        low = close * 0.98
        high = close * 1.02
        before_gap = amplitude_gap_score(
            high,
            low,
            high * 1.01,
            low,
            window=4,
            min_periods=3,
        )
        before_ideal = ideal_amplitude_score(
            high,
            low,
            close,
            window=4,
            min_periods=3,
        )
        before_pth = stock_price_to_high_score(
            close,
            window=4,
            min_periods=3,
        )

        future = idx[-1] + pd.offsets.BDay(1)
        close_later = pd.concat(
            [close, pd.DataFrame({"A": [1000.0]}, index=[future])],
        )
        low_later = pd.concat(
            [low, pd.DataFrame({"A": [1.0]}, index=[future])],
        )
        high_later = pd.concat(
            [high, pd.DataFrame({"A": [2000.0]}, index=[future])],
        )
        after_gap = amplitude_gap_score(
            high_later,
            low_later,
            high_later * 1.01,
            low_later,
            window=4,
            min_periods=3,
        )
        after_ideal = ideal_amplitude_score(
            high_later,
            low_later,
            close_later,
            window=4,
            min_periods=3,
        )
        after_pth = stock_price_to_high_score(
            close_later,
            window=4,
            min_periods=3,
        )

        pd.testing.assert_frame_equal(
            before_gap, after_gap.loc[idx], check_freq=False,
        )
        pd.testing.assert_frame_equal(
            before_ideal, after_ideal.loc[idx], check_freq=False,
        )
        pd.testing.assert_frame_equal(
            before_pth, after_pth.loc[idx], check_freq=False,
        )


if __name__ == "__main__":
    unittest.main()
