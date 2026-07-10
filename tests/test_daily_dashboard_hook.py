"""run_daily 末尾自动重建仪表盘的钩子 _maybe_build_dashboard 测试。

契约（用 mock 隔离 dashboard.run，因为这里要断言的就是"是否调用""失败是否被吞"）：
  - enabled=True：调用 dashboard.run() 一次
  - enabled=False：完全不调用
  - dashboard.run() 抛错：不向上传播（日报已经写好，仪表盘失败不能拖垮它），返回 None
"""
from __future__ import annotations

import unittest
import tempfile
from pathlib import Path
from unittest import mock

from src.paper_trading import run_daily


class TestMaybeBuildDashboard(unittest.TestCase):
    def test_enabled_calls_dashboard(self):
        with mock.patch("src.reports.dashboard.run", return_value="reports/dashboard_x.html") as m:
            path = run_daily._maybe_build_dashboard(enabled=True)
        m.assert_called_once()
        self.assertEqual(path, "reports/dashboard_x.html")

    def test_disabled_skips_dashboard(self):
        with mock.patch("src.reports.dashboard.run") as m:
            path = run_daily._maybe_build_dashboard(enabled=False)
        m.assert_not_called()
        self.assertIsNone(path)

    def test_failure_does_not_propagate(self):
        with mock.patch("src.reports.dashboard.run", side_effect=RuntimeError("boom")):
            # 不该抛错，日报已经写好，仪表盘失败只能降级
            path = run_daily._maybe_build_dashboard(enabled=True)
        self.assertIsNone(path)


class TestDailyAccountOrdering(unittest.TestCase):
    def test_realistic_account_is_marked_before_signal_generation(self):
        events = []
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "reports").mkdir()
            signal_paths = {
                "orders": root / "paper" / "2026-07-09" / "s" / "orders.csv",
                "candidates": root / "candidates.csv",
                "trades_template": root / "trades_template.csv",
                "summary": root / "summary.md",
            }

            def generate(**_kwargs):
                self.assertTrue(_kwargs["weekly_only"])
                events.append("signal")
                return signal_paths

            row = {"signal_date": "2026-07-09", "strategy": "s"}
            with (mock.patch.object(run_daily, "PAPER_DIR", root / "paper"),
                  mock.patch.object(run_daily, "REPORTS_DIR", root / "reports"),
                  mock.patch.object(run_daily, "ensure_dirs"),
                  mock.patch.object(run_daily, "_mark_realistic_accounts",
                                    side_effect=lambda _date: events.append("mark")),
                  mock.patch.object(run_daily.generate_signals, "run", side_effect=generate),
                  mock.patch.object(run_daily, "_strategy_row", return_value=row),
                  mock.patch.object(run_daily, "_plot_daily", return_value={}),
                  mock.patch.object(run_daily, "_render_summary", return_value="ok")):
                run_daily.run(strategies=["s"], date="2026-07-09",
                              skip_review=True, build_dashboard=False)

        self.assertEqual(events, ["mark", "signal"])

if __name__ == "__main__":
    unittest.main()
