import unittest
from unittest.mock import patch

import pandas as pd

from src.backtest import run_main_strategy_monitor as report


class MainStrategyMonitorBlockedReportTest(unittest.TestCase):
    def test_terminal_blocked_payload_never_formats_fake_performance(self):
        benchmark = pd.Series(
            [490.0, 499.68],
            index=pd.to_datetime(["2026-07-30", "2026-07-31"]),
        )
        paper = {
            "available": True,
            "end": "2026-07-31",
            "start": "2026-07-09",
            "covered_days": 22,
            "nav": 100896.62,
            "return_since_start_pct": 0.90,
            "cash": 13619.20,
            "cash_weight_pct": 13.50,
            "active_orders": 15,
            "active_remaining_shares": 430,
            "failed_orders": 0,
            "historical_failed_orders": 0,
            "fill_records": 11,
            "filled_orders": 11,
            "filled_gross_amount": 37722.27,
            "latest_execution_date": "2026-07-15",
            "median_calendar_lag_days": 5,
            "max_calendar_lag_days": 5,
            "weighted_implementation_shortfall_bp": 230.03,
            "fixed_windows_note": "覆盖不足，不计算固定窗口。",
            "fixed_windows": {},
        }
        reason = (
            "终值证据闸门未通过，拒绝输出历史净值："
            "110001:long_missing_without_cash_evidence, "
            "110002:long_missing_without_cash_evidence, "
            "110003:formal_exit_unresolved, "
            "110004:long_missing_without_cash_evidence, "
            "110005:long_missing_without_cash_evidence, "
            "110006:long_missing_without_cash_evidence"
        )
        with (
            patch.object(report, "_paper_summary", return_value=paper),
            patch.object(report, "_latest_signal_date", return_value="2026-07-31"),
            patch.object(report, "_git_state", return_value={"commit": "test", "dirty": True}),
        ):
            payload = report._blocked_terminal_payload(
                cutoff=pd.Timestamp("2026-07-31"),
                panel_end=pd.Timestamp("2026-07-31"),
                benchmark=benchmark,
                reason=reason,
            )

        text = report.render_markdown(payload)
        self.assertEqual(payload["monitor_status"]["status"], "BLOCKED_TERMINAL_DATA")
        self.assertFalse(payload["full_history"]["available"])
        self.assertIn("拒绝生成历史净值与绩效指标", text)
        self.assertNotIn("CAGR：None", text)
        self.assertNotIn("夏普：None", text)
        self.assertIn("当前净值金额：100896.62 元", text)


if __name__ == "__main__":
    unittest.main()
