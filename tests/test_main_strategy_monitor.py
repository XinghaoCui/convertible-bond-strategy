import unittest

import numpy as np
import pandas as pd

from src.backtest.main_strategy_monitor import (
    all_window_metrics,
    assess_monitor_status,
    classify_state,
    freshness_summary,
    last_observed_date,
    strategy_config_hash,
    summarize_paper_account,
    trailing_window_metrics,
)


class MainStrategyMonitorTest(unittest.TestCase):
    def test_window_uses_common_end_and_does_not_forward_fill_stale_benchmark(self):
        dates = pd.bdate_range("2025-01-01", periods=300)
        nav = pd.Series(np.linspace(1.0, 1.4, len(dates)), index=dates)
        benchmark = pd.Series(np.linspace(100.0, 115.0, len(dates) - 3), index=dates[:-3])

        row = trailing_window_metrics(nav, benchmark, weeks=13)

        self.assertTrue(row["available"])
        self.assertEqual(row["end"], str(dates[-4].date()))
        self.assertGreaterEqual(row["calendar_days"], 13 * 7)
        self.assertLessEqual(row["calendar_days"], 13 * 7 + 7)

    def test_turnover_excludes_start_day_already_embedded_in_starting_nav(self):
        dates = pd.bdate_range("2025-01-01", periods=100)
        nav = pd.Series(np.linspace(1.0, 1.2, len(dates)), index=dates)
        benchmark = pd.Series(np.linspace(100.0, 105.0, len(dates)), index=dates)
        target = dates[-1] - pd.Timedelta(weeks=13)
        start = dates[dates.searchsorted(target, side="right") - 1]
        turnover = pd.Series([1.0, 0.25], index=[start, dates[-1]])

        row = trailing_window_metrics(nav, benchmark, weeks=13, turnover=turnover)

        self.assertEqual(row["turnover_pct"], 25.0)
        self.assertEqual(row["rebalance_count"], 1)

    def test_strategy_drawdown_keeps_day_missing_from_benchmark(self):
        dates = pd.bdate_range("2025-01-01", periods=100)
        nav = pd.Series(1.0, index=dates)
        crash_day = dates[-20]
        nav.loc[crash_day] = 0.5
        benchmark_dates = dates.delete(dates.get_loc(crash_day))
        benchmark = pd.Series(100.0, index=benchmark_dates)

        row = trailing_window_metrics(nav, benchmark, weeks=13)

        self.assertTrue(row["available"])
        self.assertEqual(row["max_drawdown_pct"], -50.0)
        self.assertEqual(
            row["strategy_observations"],
            row["common_observations"] + 1,
        )

    def test_active_returns_use_identical_intervals_when_benchmark_misses_day(self):
        dates = pd.bdate_range("2025-01-01", periods=100)
        growth = 1.01 ** np.arange(len(dates))
        nav = pd.Series(growth, index=dates)
        benchmark = pd.Series(100 * growth, index=dates).drop(dates[-20])

        row = trailing_window_metrics(nav, benchmark, weeks=13)

        self.assertEqual(row["tracking_error_pct"], 0.0)
        self.assertIsNone(row["information_ratio"])

    def test_last_observed_date_ignores_reindex_only_tail(self):
        dates = pd.bdate_range("2026-07-20", periods=5)
        frame = pd.DataFrame({"a": [1.0, 2.0, np.nan, np.nan, np.nan]}, index=dates)
        self.assertEqual(last_observed_date(frame), dates[1])

    def test_short_history_is_not_mislabeled_as_fixed_window(self):
        dates = pd.bdate_range("2026-01-01", periods=20)
        nav = pd.Series(np.linspace(1.0, 1.1, len(dates)), index=dates)
        benchmark = pd.Series(np.linspace(100.0, 101.0, len(dates)), index=dates)

        row = trailing_window_metrics(nav, benchmark, weeks=13)

        self.assertFalse(row["available"])

    def test_non_positive_nav_is_rejected_instead_of_silently_dropped(self):
        dates = pd.bdate_range("2025-01-01", periods=100)
        nav = pd.Series(1.0, index=dates)
        nav.iloc[-10] = 0.0
        benchmark = pd.Series(100.0, index=dates)

        with self.assertRaisesRegex(ValueError, "非正值"):
            trailing_window_metrics(nav, benchmark, weeks=13)

    def test_strategy_config_hash_is_stable_across_key_order(self):
        left = strategy_config_hash({"n": 20, "cost": 10.0})
        right = strategy_config_hash({"cost": 10.0, "n": 20})
        self.assertEqual(left, right)

    def test_state_requires_both_26_and_52_week_confirmation_for_red(self):
        windows = {
            "13": {"available": True, "strategy_return_pct": -1, "geometric_excess_pct": -2},
            "26": {"available": True, "strategy_return_pct": 2, "geometric_excess_pct": -1},
            "52": {"available": True, "strategy_return_pct": 5, "geometric_excess_pct": 1},
        }
        self.assertEqual(classify_state(windows)["state"], "YELLOW")
        windows["26"].update(strategy_return_pct=-1, geometric_excess_pct=-1)
        windows["52"].update(strategy_return_pct=-2, geometric_excess_pct=-1)
        self.assertEqual(classify_state(windows)["state"], "RED")

    def test_state_uses_unrounded_returns_near_zero(self):
        windows = {
            "13": {
                "available": True,
                "strategy_return_pct": -0.0,
                "geometric_excess_pct": -0.0,
                "strategy_return_decimal": -0.000001,
                "geometric_excess_decimal": -0.000001,
            },
            "26": {
                "available": True,
                "strategy_return_pct": 1.0,
                "geometric_excess_pct": 1.0,
            },
            "52": {
                "available": True,
                "strategy_return_pct": 1.0,
                "geometric_excess_pct": 1.0,
            },
        }

        self.assertEqual(classify_state(windows)["state"], "YELLOW")

    def test_all_windows_reports_insufficient_state_when_one_window_missing(self):
        dates = pd.bdate_range("2025-01-01", periods=180)
        nav = pd.Series(np.linspace(1.0, 1.2, len(dates)), index=dates)
        benchmark = pd.Series(np.linspace(100.0, 110.0, len(dates)), index=dates)
        windows = all_window_metrics(nav, benchmark)
        self.assertFalse(windows["52"]["available"])
        self.assertEqual(classify_state(windows)["state"], "INSUFFICIENT")

    def test_freshness_requires_historical_and_paper_alignment(self):
        aligned = freshness_summary(
            panel_end="2026-07-24",
            benchmark_end="2026-07-24",
            paper_end="2026-07-24",
            signal_end="2026-07-24",
        )
        self.assertEqual(aligned["status"], "ALIGNED")
        stale = freshness_summary(
            panel_end="2026-07-24",
            benchmark_end="2026-07-24",
            paper_end="2026-07-17",
            signal_end="2026-07-24",
        )
        self.assertEqual(stale["status"], "MISMATCH")
        self.assertTrue(stale["historical_aligned"])
        self.assertFalse(stale["paper_aligned"])

    def test_monitor_status_checks_data_before_strategy(self):
        state = {
            "state": "GREEN",
            "reason": "strategy looks fine",
        }
        stale = {"status": "MISMATCH"}
        self.assertEqual(
            assess_monitor_status(stale, state)["status"],
            "DATA_STALE",
        )
        aligned = {"status": "ALIGNED"}
        paper = {"failed_orders": 2}
        self.assertEqual(
            assess_monitor_status(aligned, state, paper)["status"],
            "EXECUTION_ALERT",
        )

    def test_paper_summary_reports_actual_coverage_and_open_orders(self):
        nav = pd.DataFrame(
            [
                {"date": "2026-07-09", "strategy": "baseline_buffer", "nav": 100000, "cash": 10000},
                {"date": "2026-07-17", "strategy": "baseline_buffer", "nav": 99000, "cash": 15000},
                {"date": "2026-07-17", "strategy": "baseline_buffer", "nav": 99500, "cash": 15000},
            ]
        )
        pending = pd.DataFrame(
            [
                {"strategy": "baseline_buffer", "status": "PLANNED", "remaining_shares": 10},
                {"strategy": "baseline_buffer", "status": "FILLED", "remaining_shares": 0},
                {"strategy": "other", "status": "PLANNED", "remaining_shares": 20},
            ]
        )

        fills = pd.DataFrame(
            [
                {
                    "strategy": "baseline_buffer",
                    "status": "FILLED",
                    "order_id": "o1",
                    "action": "BUY",
                    "price": 101,
                    "gross_amount": 1010,
                    "evidence_class": "LIVE_PUBLIC_QUOTE_PROXY",
                },
            ]
        )
        pending.loc[0, "order_id"] = "o_active"
        pending.loc[0, "planned_price"] = 100
        pending.loc[1, "order_id"] = "o1"
        pending.loc[1, "planned_price"] = 100
        pending.loc[2, "order_id"] = "o3"
        pending.loc[2, "planned_price"] = 100

        row = summarize_paper_account(nav, pending, fills)

        self.assertTrue(row["available"])
        self.assertEqual(row["nav"], 99500.0)
        self.assertEqual(row["active_orders"], 1)
        self.assertEqual(row["active_remaining_shares"], 10)
        self.assertEqual(row["filled_orders"], 1)
        self.assertEqual(row["fill_records"], 1)
        self.assertEqual(row["weighted_implementation_shortfall_bp"], 100.0)
        self.assertFalse(row["fixed_windows_available"])
        self.assertFalse(row["fixed_windows"]["13"]["available"])

    def test_sell_implementation_shortfall_uses_planned_price_denominator(self):
        nav = pd.DataFrame(
            [{"date": "2026-07-09", "strategy": "baseline_buffer", "nav": 100000, "cash": 10000}]
        )
        pending = pd.DataFrame(
            [{
                "strategy": "baseline_buffer",
                "status": "FILLED",
                "order_id": "sell1",
                "planned_price": 100,
                "remaining_shares": 0,
            }]
        )
        fills = pd.DataFrame(
            [{
                "strategy": "baseline_buffer",
                "status": "FILLED",
                "order_id": "sell1",
                "action": "SELL",
                "price": 99,
                "gross_amount": 990,
                "evidence_class": "LIVE_PUBLIC_QUOTE_PROXY",
            }]
        )

        row = summarize_paper_account(nav, pending, fills)

        self.assertEqual(row["weighted_implementation_shortfall_bp"], 100.0)

    def test_partial_fill_is_counted_as_real_execution(self):
        nav = pd.DataFrame(
            [{"date": "2026-07-09", "strategy": "baseline_buffer", "nav": 100000, "cash": 10000}]
        )
        pending = pd.DataFrame(
            [{
                "strategy": "baseline_buffer",
                "status": "PARTIAL",
                "order_id": "partial1",
                "planned_price": 100,
                "remaining_shares": 10,
            }]
        )
        fills = pd.DataFrame(
            [{
                "strategy": "baseline_buffer",
                "status": "PARTIAL",
                "order_id": "partial1",
                "action": "BUY",
                "price": 101,
                "gross_amount": 1010,
                "evidence_class": "LIVE_PUBLIC_QUOTE_PROXY",
            }]
        )

        row = summarize_paper_account(nav, pending, fills)

        self.assertEqual(row["fill_records"], 1)
        self.assertEqual(row["filled_orders"], 1)
        self.assertEqual(row["weighted_implementation_shortfall_bp"], 100.0)

    def test_fill_timing_reports_calendar_lag_without_calling_it_slippage(self):
        nav = pd.DataFrame(
            [{"date": "2026-07-15", "strategy": "baseline_buffer", "nav": 100000, "cash": 10000}]
        )
        pending = pd.DataFrame(
            [{
                "strategy": "baseline_buffer",
                "status": "FILLED",
                "order_id": "delayed",
                "planned_price": 100,
                "remaining_shares": 0,
            }]
        )
        fills = pd.DataFrame(
            [{
                "strategy": "baseline_buffer",
                "status": "FILLED",
                "order_id": "delayed",
                "signal_date": "2026-07-10",
                "execution_date": "2026-07-15",
                "action": "BUY",
                "price": 102,
                "gross_amount": 1020,
                "evidence_class": "LIVE_PUBLIC_QUOTE_PROXY",
            }]
        )

        row = summarize_paper_account(nav, pending, fills)

        self.assertEqual(row["latest_execution_date"], "2026-07-15")
        self.assertEqual(row["median_calendar_lag_days"], 5.0)
        self.assertEqual(row["max_calendar_lag_days"], 5)
        self.assertEqual(row["weighted_implementation_shortfall_bp"], 200.0)

    def test_historical_open_reconstruction_is_not_execution_evidence(self):
        nav = pd.DataFrame(
            [{"date": "2026-08-04", "strategy": "baseline_buffer",
              "nav": 100000, "cash": 10000}]
        )
        pending = pd.DataFrame([
            {
                "strategy": "baseline_buffer", "status": "FILLED",
                "order_id": "spot", "planned_price": 100,
                "remaining_shares": 0,
            },
            {
                "strategy": "baseline_buffer", "status": "FILLED",
                "order_id": "open", "planned_price": 100,
                "remaining_shares": 0,
            },
        ])
        fills = pd.DataFrame([
            {
                "strategy": "baseline_buffer", "status": "FILLED",
                "order_id": "spot", "signal_date": "2026-07-10",
                "execution_date": "2026-07-15", "action": "BUY",
                "price": 101, "gross_amount": 1010,
                "evidence_class": "LIVE_PUBLIC_QUOTE_PROXY",
            },
            {
                "strategy": "baseline_buffer", "status": "FILLED",
                "order_id": "open", "signal_date": "2026-07-31",
                "execution_date": "2026-08-03", "action": "BUY",
                "price": 100, "gross_amount": 1000,
                "evidence_class": "HISTORICAL_OPEN_RECONSTRUCTION",
            },
        ])

        row = summarize_paper_account(nav, pending, fills)

        self.assertEqual(row["ledger_fill_records"], 2)
        self.assertEqual(row["live_proxy_fill_records"], 1)
        self.assertEqual(row["reconstruction_fill_records"], 1)
        self.assertEqual(row["unclassified_fill_records"], 0)
        self.assertEqual(row["fill_records"], 1)
        self.assertEqual(row["filled_orders"], 1)
        self.assertEqual(row["latest_execution_date"], "2026-07-15")
        self.assertEqual(row["weighted_implementation_shortfall_bp"], 100.0)

    def test_old_failed_order_is_history_not_current_alert(self):
        nav = pd.DataFrame(
            [{"date": "2026-07-09", "strategy": "baseline_buffer", "nav": 100000, "cash": 10000}]
        )
        pending = pd.DataFrame(
            [
                {
                    "strategy": "baseline_buffer",
                    "signal_date": "2026-07-03",
                    "status": "FAILED",
                    "order_id": "old",
                    "remaining_shares": 10,
                },
                {
                    "strategy": "baseline_buffer",
                    "signal_date": "2026-07-10",
                    "status": "PLANNED",
                    "order_id": "new",
                    "remaining_shares": 10,
                },
            ]
        )

        row = summarize_paper_account(nav, pending)

        self.assertEqual(row["failed_orders"], 0)
        self.assertEqual(row["historical_failed_orders"], 1)

    def test_non_positive_paper_nav_fails_loudly(self):
        nav = pd.DataFrame(
            [
                {"date": "2026-07-09", "strategy": "baseline_buffer", "nav": 100000, "cash": 10000},
                {"date": "2026-07-10", "strategy": "baseline_buffer", "nav": 0, "cash": 0},
            ]
        )

        with self.assertRaisesRegex(ValueError, "非正值"):
            summarize_paper_account(nav)

    def test_paper_summary_computes_window_only_after_enough_history(self):
        dates = pd.date_range("2025-01-03", periods=60, freq="W-FRI")
        nav = pd.DataFrame(
            {
                "date": dates,
                "strategy": "baseline_buffer",
                "nav": np.linspace(100000, 120000, len(dates)),
                "cash": 10000,
            }
        )

        row = summarize_paper_account(nav)

        self.assertTrue(row["fixed_windows"]["13"]["available"])
        self.assertTrue(row["fixed_windows"]["26"]["available"])
        self.assertTrue(row["fixed_windows"]["52"]["available"])
        self.assertTrue(row["fixed_windows_available"])


if __name__ == "__main__":
    unittest.main()
