import unittest

import numpy as np
import pandas as pd

from src.strategy.option_linkage_factors import (
    bs_call_value,
    bs_return_gamma,
    build_option_linkage_signals,
    cb_stock_correlation_score,
    implied_volatility,
    observed_simple_returns,
)


class BlackScholesFactorTest(unittest.TestCase):
    def test_implied_volatility_round_trip(self):
        expected = np.array([0.18, 0.35, 0.70])
        s = np.array([80.0, 100.0, 130.0])
        t = np.array([2.0, 3.0, 1.5])
        r = np.array([0.025, 0.025, 0.025])
        option = bs_call_value(s, t, r, expected)

        actual = implied_volatility(option, s, t, r)

        np.testing.assert_allclose(actual, expected, atol=1e-6)

    def test_implied_volatility_rejects_model_bound_violations(self):
        result = implied_volatility(
            np.array([120.0, -1.0]),
            np.array([100.0, 100.0]),
            np.array([2.0, 2.0]),
            np.array([0.02, 0.02]),
        )
        self.assertTrue(np.isnan(result).all())

    def test_return_gamma_is_positive_and_peaks_near_the_money(self):
        s = np.array([55.0, 100.0, 170.0])
        result = bs_return_gamma(
            np.array([110.0, 110.0, 110.0]),
            s,
            np.array([2.0, 2.0, 2.0]),
            np.array([0.02, 0.02, 0.02]),
            np.array([0.30, 0.30, 0.30]),
        )
        self.assertTrue((result > 0).all())
        self.assertGreater(result[1], result[0])
        self.assertGreater(result[1], result[2])


class LinkageFactorTest(unittest.TestCase):
    def test_observed_returns_do_not_turn_suspension_or_resumption_into_one_day_return(self):
        index = pd.date_range("2026-01-01", periods=3, freq="D")
        prices = pd.DataFrame({"x": [100.0, np.nan, 110.0]}, index=index)
        returns = observed_simple_returns(prices)
        self.assertTrue(np.isnan(returns.loc[index[1], "x"]))
        self.assertTrue(np.isnan(returns.loc[index[2], "x"]))

    def test_high_correlation_gets_lower_score(self):
        index = pd.date_range("2026-01-01", periods=8, freq="D")
        stock = pd.DataFrame(
            {"high": [100, 102, 101, 104, 103, 106, 105, 108]},
            index=index,
        )
        cb = pd.DataFrame(
            {
                "high": [100, 101, 100.5, 102, 101.5, 103, 102.5, 104],
                "low": [100, 99, 101, 98, 102, 97, 103, 96],
            },
            index=index,
        )
        stock_two = pd.concat([stock, stock.rename(columns={"high": "low"})], axis=1)
        score = cb_stock_correlation_score(
            cb,
            stock_two,
            window=5,
            min_periods=4,
            stock_return_guard=1.0,
        )
        self.assertLess(score.iloc[-1]["high"], score.iloc[-1]["low"])

    def test_correlation_window_is_market_days_not_valid_observations(self):
        index = pd.bdate_range("2026-01-01", periods=30)
        values = 100.0 * np.cumprod(1.0 + np.tile([0.01, -0.005], 15))
        stock = pd.DataFrame({"x": values}, index=index)
        cb = stock.copy()
        # The final 20 market days contain only 14 adjacent paired returns.
        # A dropna-before-rolling implementation would reach back before the
        # gap, collect 20 observations, and incorrectly emit a signal.
        stock.loc[index[12:18], "x"] = np.nan
        cb.loc[index[12:18], "x"] = np.nan

        score = cb_stock_correlation_score(
            cb, stock, window=20, min_periods=15, stock_return_guard=1.0,
        )

        self.assertTrue(np.isnan(score.loc[index[-1], "x"]))

    def test_builder_uses_only_requested_signal_dates(self):
        index = pd.date_range("2026-01-01", periods=30, freq="D")
        columns = pd.Index(["110001"])
        stock = pd.DataFrame(
            np.linspace(10.0, 13.0, len(index)),
            index=index,
            columns=columns,
        )
        cb = pd.DataFrame(
            np.linspace(105.0, 112.0, len(index)),
            index=index,
            columns=columns,
        )
        floor = pd.DataFrame(95.0, index=index, columns=columns)
        conversion = pd.DataFrame(
            np.linspace(90.0, 110.0, len(index)),
            index=index,
            columns=columns,
        )
        signal_date = index[-2]
        result = build_option_linkage_signals(
            cb,
            floor,
            conversion,
            cb,
            stock,
            pd.Series({"110001": pd.Timestamp("2028-01-01")}),
            pd.Series(0.02, index=index),
            signal_dates=pd.Index([signal_date]),
        )
        self.assertEqual(
            int(result["iv_realized_vol_gap_20"].notna().sum().sum()),
            1,
        )
        self.assertTrue(
            result["iv_realized_vol_gap_20"].loc[
                index.difference(pd.Index([signal_date]))
            ].isna().all().all()
        )

    def test_future_price_change_does_not_change_prior_signal(self):
        index = pd.date_range("2026-01-01", periods=30, freq="D")
        columns = pd.Index(["110001"])
        stock = pd.DataFrame(
            np.linspace(10.0, 13.0, len(index)),
            index=index,
            columns=columns,
        )
        cb = pd.DataFrame(
            np.linspace(105.0, 112.0, len(index)),
            index=index,
            columns=columns,
        )
        floor = pd.DataFrame(95.0, index=index, columns=columns)
        conversion = pd.DataFrame(
            np.linspace(90.0, 110.0, len(index)),
            index=index,
            columns=columns,
        )
        signal_date = index[-2]

        def build(stock_frame):
            return build_option_linkage_signals(
                cb,
                floor,
                conversion,
                cb,
                stock_frame,
                pd.Series({"110001": pd.Timestamp("2028-01-01")}),
                pd.Series(0.02, index=index),
                signal_dates=pd.Index([signal_date]),
            )

        before = build(stock)
        changed = stock.copy()
        changed.iloc[-1, 0] = 1000.0
        after = build(changed)
        for factor in before:
            self.assertEqual(
                before[factor].loc[signal_date, "110001"],
                after[factor].loc[signal_date, "110001"],
            )


if __name__ == "__main__":
    unittest.main()
