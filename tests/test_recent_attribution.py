import unittest

import numpy as np
import pandas as pd

from src.backtest.recent_attribution import (
    build_opportunity_rows,
    complete_signal_windows,
    factor_quintile_returns,
    rank_ic_by_week,
    weekly_portfolio_returns,
    weekly_series_summary,
)


class RecentAttributionTest(unittest.TestCase):
    def test_complete_windows_exclude_unfinished_tail(self):
        calendar = pd.bdate_range("2025-01-06", "2025-01-31")
        windows = complete_signal_windows(calendar)

        self.assertEqual(len(windows), 2)
        self.assertEqual(windows.iloc[0]["signal_date"], pd.Timestamp("2025-01-10"))
        self.assertEqual(windows.iloc[0]["entry_date"], pd.Timestamp("2025-01-13"))
        self.assertEqual(windows.iloc[0]["exit_date"], pd.Timestamp("2025-01-20"))
        self.assertNotIn(pd.Timestamp("2025-01-24"), set(windows["signal_date"]))

    def test_buffer_retain_path_and_next_open_label(self):
        calendar = pd.bdate_range("2025-01-06", "2025-02-07")
        cols = list("ABCDEF")
        score = pd.DataFrame(np.nan, index=calendar, columns=cols)
        score.loc["2025-01-10"] = [1, 2, 3, 4, 5, 6]
        score.loc["2025-01-17"] = [3, 4, 1, 2, 5, 6]
        score.loc["2025-01-24"] = [3, 4, 1, 2, 5, 6]
        score.loc["2025-01-31"] = [3, 4, 1, 2, 5, 6]
        opens = pd.DataFrame(100.0, index=calendar, columns=cols)
        closes = opens.copy()
        opens.loc["2025-01-20", "A"] = 110.0
        opens.loc["2025-01-20", "B"] = 90.0
        eligible = pd.DataFrame(True, index=calendar, columns=cols)
        windows = complete_signal_windows(calendar)

        rows = build_opportunity_rows(
            score, opens, closes, eligible, windows,
            n_hold=2, buffer_mult=2.0,
        )
        first = rows[rows["signal_date"].eq(pd.Timestamp("2025-01-10"))]
        second = rows[rows["signal_date"].eq(pd.Timestamp("2025-01-17"))]

        self.assertEqual(set(first.loc[first["selected"], "bond_code"]), {"A", "B"})
        self.assertAlmostEqual(
            float(first.loc[first["bond_code"].eq("A"), "forward_return"].iloc[0]),
            0.10,
        )
        self.assertEqual(set(second.loc[second["selected"], "bond_code"]), {"A", "B"})
        self.assertTrue(second.loc[second["bond_code"].eq("A"), "buffer_only"].iloc[0])
        self.assertTrue(second.loc[second["bond_code"].eq("A"), "retained"].iloc[0])
        self.assertEqual(set(second.loc[second["strict_topn"], "bond_code"]), {"C", "D"})

    def test_missing_exit_open_is_not_filled_with_zero(self):
        calendar = pd.bdate_range("2025-01-06", "2025-01-31")
        cols = list("ABCDE")
        score = pd.DataFrame(1.0, index=calendar, columns=cols)
        opens = pd.DataFrame(100.0, index=calendar, columns=cols)
        closes = opens.copy()
        opens.loc["2025-01-20", "E"] = np.nan
        windows = complete_signal_windows(calendar)

        rows = build_opportunity_rows(
            score, opens, closes, None, windows, n_hold=2, buffer_mult=1.0,
        )
        row = rows[(rows["signal_date"].eq(pd.Timestamp("2025-01-10")))
                   & rows["bond_code"].eq("E")].iloc[0]

        self.assertFalse(bool(row["label_complete"]))
        self.assertTrue(np.isnan(row["forward_return"]))

    def test_missing_entry_open_remains_visible_as_execution_failure(self):
        calendar = pd.bdate_range("2025-01-06", "2025-01-31")
        score = pd.DataFrame(
            {"A": 1.0, "B": 2.0},
            index=calendar,
        )
        opens = pd.DataFrame(100.0, index=calendar, columns=["A", "B"])
        closes = opens.copy()
        opens.loc["2025-01-13", "A"] = np.nan
        windows = complete_signal_windows(calendar)

        rows = build_opportunity_rows(
            score,
            opens,
            closes,
            None,
            windows,
            n_hold=1,
            buffer_mult=1.0,
        )
        row = rows[
            rows["signal_date"].eq(pd.Timestamp("2025-01-10"))
            & rows["bond_code"].eq("A")
        ].iloc[0]

        self.assertFalse(bool(row["entry_tradable"]))
        self.assertFalse(bool(row["selected"]))
        self.assertFalse(bool(row["label_complete"]))
        self.assertTrue(np.isnan(row["forward_return"]))

    def test_missing_exit_open_can_use_disclosed_prior_close_mark(self):
        calendar = pd.bdate_range("2025-01-06", "2025-01-31")
        cols = list("ABCDE")
        score = pd.DataFrame(1.0, index=calendar, columns=cols)
        opens = pd.DataFrame(100.0, index=calendar, columns=cols)
        closes = opens.copy()
        opens.loc["2025-01-20", "E"] = np.nan
        closes.loc["2025-01-17", "E"] = 80.0
        windows = complete_signal_windows(calendar)

        rows = build_opportunity_rows(
            score, opens, closes, None, windows,
            n_hold=2, buffer_mult=1.0,
            missing_exit_policy="prior_close_mark",
        )
        row = rows[(rows["signal_date"].eq(pd.Timestamp("2025-01-10")))
                   & rows["bond_code"].eq("E")].iloc[0]

        self.assertTrue(bool(row["label_complete"]))
        self.assertTrue(bool(row["label_is_proxy"]))
        self.assertEqual(row["exit_price_source"], "prior_close_mark")
        self.assertAlmostEqual(float(row["forward_return"]), -0.20)

    def test_future_resumption_does_not_erase_frozen_holding(self):
        calendar = pd.bdate_range("2025-01-06", periods=50)
        cols = ["A", "B"]
        score = pd.DataFrame({"A": 1.0, "B": 2.0}, index=calendar)
        opens = pd.DataFrame(100.0, index=calendar, columns=cols)
        closes = opens.copy()
        opens.loc[calendar[6:36], "A"] = np.nan
        closes.loc[calendar[6:36], "A"] = np.nan
        windows = complete_signal_windows(calendar)

        rows = build_opportunity_rows(
            score, opens, closes, None, windows,
            n_hold=1, buffer_mult=2.0,
        )
        after_long_gap = rows[
            rows["signal_date"].eq(pd.Timestamp("2025-02-07"))
        ]

        self.assertFalse(after_long_gap.empty)
        self.assertEqual(int(after_long_gap["stuck_holdings_count"].iloc[0]), 1)

    def test_rejects_unknown_missing_exit_policy(self):
        calendar = pd.bdate_range("2025-01-06", "2025-01-31")
        wide = pd.DataFrame(100.0, index=calendar, columns=["A"])
        windows = complete_signal_windows(calendar)
        with self.assertRaises(ValueError):
            build_opportunity_rows(
                wide, wide, wide, None, windows,
                missing_exit_policy="invent_fill",
            )

    def test_factor_quintiles_equal_weight_weeks(self):
        rows = pd.DataFrame({
            "signal_date": ([pd.Timestamp("2025-01-03")] * 5
                            + [pd.Timestamp("2025-01-10")] * 10),
            "feature": list(range(1, 6)) + list(range(1, 11)),
            "forward_return": ([0.10, 0, 0, 0, 0]
                               + [0.00] * 9 + [0.50]),
        })

        out = factor_quintile_returns(rows, ["feature"])
        q1 = out[(out["feature"].eq("feature")) & out["quintile"].eq(1)].iloc[0]

        # Week one q1=10%; week two q1=0%; equal-week mean=5%.
        self.assertAlmostEqual(float(q1["mean_weekly_return"]), 0.05)
        self.assertEqual(int(q1["n_weeks"]), 2)

    def test_weekly_sleeves_and_rank_ic(self):
        rows = pd.DataFrame({
            "signal_date": [pd.Timestamp("2025-01-03")] * 5,
            "entry_date": [pd.Timestamp("2025-01-06")] * 5,
            "exit_date": [pd.Timestamp("2025-01-13")] * 5,
            "score": [1, 2, 3, 4, 5],
            "forward_return": [0.05, 0.04, 0.03, 0.02, 0.01],
            "selected": [True, True, False, False, False],
            "strict_topn": [True, True, False, False, False],
            "realized_topn": [True, True, False, False, False],
            "buffer_only": [False] * 5,
            "retained": [False] * 5,
            "new_entry": [True, True, False, False, False],
            "stuck_holdings_count": [0] * 5,
        })

        weekly = weekly_portfolio_returns(rows)
        ic = rank_ic_by_week(rows)
        summary = weekly_series_summary(weekly, "selected_return")

        self.assertAlmostEqual(float(weekly.iloc[0]["selected_return"]), 0.045)
        self.assertAlmostEqual(float(weekly.iloc[0]["universe_return"]), 0.03)
        self.assertAlmostEqual(float(ic.iloc[0]["rank_ic"]), 1.0)
        self.assertEqual(summary["n_weeks"], 1)


if __name__ == "__main__":
    unittest.main()
