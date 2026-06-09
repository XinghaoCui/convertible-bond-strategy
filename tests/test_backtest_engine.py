import unittest

import pandas as pd

from src.backtest.engine import run_backtest


def _frame(index, data):
    return pd.DataFrame(data, index=pd.to_datetime(index), dtype=float)


class BacktestEngineTest(unittest.TestCase):
    def test_rebalance_sizes_positions_with_execution_open_not_close(self):
        dates = ["2024-01-01", "2024-01-02", "2024-01-08", "2024-01-09", "2024-01-15"]
        score = _frame(dates, {"A": [1, 1, 1, 1, 1]})
        open_w = _frame(dates, {"A": [100, 100, 100, 100, 100]})
        close_w = _frame(dates, {"A": [100, 100, 100, 100, 200]})

        result = run_backtest(score, open_w, close_w, n_hold=1, freq="W", cost_bps=0)

        self.assertAlmostEqual(result.nav.loc[pd.Timestamp("2024-01-15")], 2.0)
        self.assertAlmostEqual(result.turnover.loc[pd.Timestamp("2024-01-15")], 0.0)

    def test_eligibility_uses_signal_day_not_execution_day(self):
        dates = ["2024-01-01", "2024-01-02", "2024-01-08"]
        score = _frame(dates, {"A": [1, 1, 1], "B": [2, 2, 2]})
        open_w = _frame(dates, {"A": [100, 100, 100], "B": [100, 100, 100]})
        close_w = _frame(dates, {"A": [100, 100, 110], "B": [100, 100, 90]})
        eligible = pd.DataFrame(
            {"A": [True, True, False], "B": [True, True, True]},
            index=pd.to_datetime(dates),
        )

        result = run_backtest(score, open_w, close_w, n_hold=1, freq="W", cost_bps=0,
                              eligible_wide=eligible)

        self.assertAlmostEqual(result.nav.loc[pd.Timestamp("2024-01-08")], 1.1)

    def test_suspended_holding_is_not_used_to_fund_new_buys(self):
        dates = ["2024-01-01", "2024-01-02", "2024-01-08", "2024-01-09", "2024-01-15"]
        score = _frame(
            dates,
            {
                "A": [1, 1, 1, 3, 3],
                "B": [2, 2, 2, 1, 1],
            },
        )
        open_w = _frame(
            dates,
            {
                "A": [100, 100, 100, 100, float("nan")],
                "B": [100, 100, 100, 100, 100],
            },
        )
        close_w = _frame(
            dates,
            {
                "A": [100, 100, 100, 100, float("nan")],
                "B": [100, 100, 100, 100, 100],
            },
        )

        result = run_backtest(score, open_w, close_w, n_hold=1, freq="W", cost_bps=0)

        self.assertAlmostEqual(result.nav.loc[pd.Timestamp("2024-01-15")], 1.0)
        self.assertAlmostEqual(result.turnover.loc[pd.Timestamp("2024-01-15")], 0.0)

    def test_custom_weight_below_one_keeps_cash(self):
        dates = ["2024-01-01", "2024-01-02", "2024-01-08"]
        score = _frame(dates, {"A": [1, 1, 1]})
        open_w = _frame(dates, {"A": [100, 100, 100]})
        close_w = _frame(dates, {"A": [100, 100, 100]})
        weights = _frame(dates, {"A": [0.5, 0.5, 0.5]})

        result = run_backtest(score, open_w, close_w, n_hold=1, freq="W", cost_bps=0,
                              target_weight_wide=weights)

        self.assertAlmostEqual(result.nav.loc[pd.Timestamp("2024-01-08")], 1.0)
        self.assertAlmostEqual(result.turnover.loc[pd.Timestamp("2024-01-08")], 0.5)


if __name__ == "__main__":
    unittest.main()
