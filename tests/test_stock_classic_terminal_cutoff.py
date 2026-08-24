import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from src.backtest.run_stock_classic_factor_scan import _run_strict_accounts


def _frames(signal_dates, price_dates):
    columns = [f"{number:06d}" for number in range(20)]
    raw = pd.DataFrame(1.0, index=signal_dates, columns=columns)
    prices = pd.DataFrame(100.0, index=price_dates, columns=columns)
    eligible = pd.DataFrame(True, index=signal_dates, columns=columns)
    score = pd.DataFrame(1.0, index=signal_dates, columns=columns)
    return raw, prices, eligible, score


class StockClassicTerminalCutoffTest(unittest.TestCase):
    @patch("src.backtest.run_stock_classic_factor_scan.run_cb_backtest")
    @patch("src.backtest.run_stock_classic_factor_scan.load_formal_terminal_context")
    def test_terminal_gate_covers_later_price_calendar_not_only_last_signal(
        self,
        load_context,
        run_backtest,
    ):
        signal_dates = pd.to_datetime(["2024-01-02", "2024-01-03"])
        price_dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-06"])
        raw, prices, eligible, score = _frames(signal_dates, price_dates)
        requested = []

        def terminal_context(index):
            requested.append(pd.DatetimeIndex(index))
            if pd.Timestamp(index.max()) > pd.Timestamp("2024-01-03"):
                raise RuntimeError("terminal evidence gate does not cover the requested history")
            return {}

        load_context.side_effect = terminal_context

        result = _run_strict_accounts(raw, prices, prices, eligible, score)

        self.assertEqual(result["status"], "BLOCKED_TERMINAL_DATA")
        self.assertEqual(requested[0].max(), pd.Timestamp("2024-01-06"))
        self.assertIn("does not cover", result["errors"][0])
        run_backtest.assert_not_called()

    @patch("src.backtest.run_stock_classic_factor_scan.account_segments")
    @patch("src.backtest.run_stock_classic_factor_scan.run_cb_backtest")
    @patch("src.backtest.run_stock_classic_factor_scan.load_formal_terminal_context")
    def test_nav_cannot_extend_past_terminal_gated_input_cutoff(
        self,
        load_context,
        run_backtest,
        segments,
    ):
        dates = pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-06"])
        raw, prices, eligible, score = _frames(dates, dates)
        load_context.return_value = {
            "corporate_actions": pd.DataFrame(),
            "account_dependent_recovery": pd.DataFrame(),
            "last_trade_date": {},
        }
        run_backtest.return_value = SimpleNamespace(
            nav=pd.Series([1.0, 1.01], index=pd.to_datetime(["2024-01-06", "2024-01-07"])),
            turnover=pd.Series([0.0, 0.1], index=pd.to_datetime(["2024-01-06", "2024-01-07"])),
        )

        result = _run_strict_accounts(raw, prices, prices, eligible, score)

        self.assertEqual(result["status"], "BLOCKED_TERMINAL_OR_BACKTEST")
        self.assertEqual(result["costs"], {})
        self.assertEqual(result["discarded_cost_results"], 0)
        self.assertTrue(all("净值超过终值闸门已验证截止" in error for error in result["errors"]))
        segments.assert_not_called()


if __name__ == "__main__":
    unittest.main()
