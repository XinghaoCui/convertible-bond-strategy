"""evening_loop 晚间闭环编排器的单元测试。

锁定契约：
  - STEPS 是完整六步链（fetch_cb_list -> fetch_redemption_announcements -> fetch_daily -> build_panel ->
    build_double_low -> run_daily），顺序不能乱：信号读的 double_low_panel.csv
    只有 build_double_low 会写，缺了重建步会把信号建在旧面板上（项目经典病）。
  - 两条强赎发现线路总是各自尝试；任一失败后不再跑行情、面板和信号。
  - 后续某一步失败（非零返回码）立即停链（坏数据不往下传）。
  - 非交易日只跑强赎风险刷新，不重建行情面板或常规信号；force=True 跑全链。
"""
from __future__ import annotations

import datetime as dt
import unittest

from src.paper_trading import evening_loop


class TestSteps(unittest.TestCase):
    def test_full_chain_in_order(self):
        mods = [m for m, _ in evening_loop.STEPS]
        self.assertEqual(mods, [
            "src.data.fetch_cb_list",
            "src.data.fetch_redemption_announcements",
            "src.data.fetch_daily",
            "src.data.build_panel",
            "src.data.build_double_low",
            "src.paper_trading.run_daily",
        ])

    def test_run_daily_flags(self):
        args = dict(evening_loop.STEPS)["src.paper_trading.run_daily"]
        self.assertIn("--assume-paper-filled", args)
        self.assertIn("--update-positions", args)

    def test_build_double_low_keeps_historical(self):
        # 必须带 --include-historical：不带就只用现存券重建面板，935 只的真全历史
        # 面板会塌回 315 只、2019 年横截面剩 1 只，幸存者灾难复发（2026-07-06 实测踩雷）
        args = dict(evening_loop.STEPS)["src.data.build_double_low"]
        self.assertIn("--include-historical", args)


class TestRun(unittest.TestCase):
    def _runner(self, fail_at=None):
        calls = []

        def runner(module, args):
            calls.append(module)
            return 1 if module == fail_at else 0
        return runner, calls

    def test_all_steps_run_on_success(self):
        runner, calls = self._runner()
        out = evening_loop.run(runner=runner, trading_day=True)
        self.assertEqual(len(calls), len(evening_loop.STEPS))
        self.assertTrue(out["ok"])

    def test_stops_at_first_failure(self):
        runner, calls = self._runner(fail_at="src.data.build_panel")
        out = evening_loop.run(runner=runner, trading_day=True)
        # fetch_cb_list、fetch_daily、build_panel 跑了，后面两步没跑
        self.assertEqual(calls, ["src.data.fetch_cb_list",
                                 "src.data.fetch_redemption_announcements",
                                 "src.data.fetch_daily", "src.data.build_panel"])
        self.assertFalse(out["ok"])
        self.assertEqual(out["failed_step"], "src.data.build_panel")

    def test_non_trading_day_skips(self):
        runner, calls = self._runner()
        out = evening_loop.run(runner=runner, trading_day=False)
        self.assertEqual(calls, [m for m, _ in evening_loop.RISK_STEPS])
        self.assertEqual(out["reason"], "risk_refresh_only")
        self.assertTrue(out["ok"])

    def test_non_trading_risk_refresh_stops_on_failure(self):
        runner, calls = self._runner(fail_at="src.data.fetch_cb_list")
        out = evening_loop.run(runner=runner, trading_day=False)
        self.assertEqual(calls, ["src.data.fetch_cb_list",
                                 "src.data.fetch_redemption_announcements"])
        self.assertFalse(out["ok"])

    def test_cninfo_still_runs_after_jsl_failure_on_trading_day(self):
        runner, calls = self._runner(fail_at="src.data.fetch_cb_list")
        out = evening_loop.run(runner=runner, trading_day=True)
        self.assertEqual(calls, ["src.data.fetch_cb_list",
                                 "src.data.fetch_redemption_announcements"])
        self.assertFalse(out["ok"])
        self.assertEqual(out["failed_step"], "src.data.fetch_cb_list")

    def test_force_overrides_guard(self):
        runner, calls = self._runner()
        out = evening_loop.run(runner=runner, trading_day=False, force=True)
        self.assertEqual(len(calls), len(evening_loop.STEPS))
        self.assertTrue(out["ok"])


if __name__ == "__main__":
    unittest.main()
