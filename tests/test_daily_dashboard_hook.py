"""run_daily 末尾自动重建仪表盘的钩子 _maybe_build_dashboard 测试。

契约（用 mock 隔离 dashboard.run，因为这里要断言的就是"是否调用""失败是否被吞"）：
  - enabled=True：调用 dashboard.run() 一次
  - enabled=False：完全不调用
  - dashboard.run() 抛错：不向上传播（日报已经写好，仪表盘失败不能拖垮它），返回 None
"""
from __future__ import annotations

import unittest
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
            # 不该抛错——日报已经写好，仪表盘失败只能降级
            path = run_daily._maybe_build_dashboard(enabled=True)
        self.assertIsNone(path)


if __name__ == "__main__":
    unittest.main()
