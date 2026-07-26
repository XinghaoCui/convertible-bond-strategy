"""纸面盘盈亏（P&L）纯函数测试。

pnl 模块把盈亏计算从展示中剥离，是可精确断言的纯函数：
口径 A 持仓区间盈亏给定权重+价格应得确定数值；口径 B 盯市净值走引擎。
"""
from __future__ import annotations

import unittest

import pandas as pd

from src.paper_trading import pnl
from src.backtest.calendar import rebalance_dates


class TestHoldingPeriodReturn(unittest.TestCase):
    """口径 A 的核心算式：组合区间收益 = Σ wᵢ·rᵢ（买入持有）。"""

    def test_weighted_return_basic(self):
        # 50% 仓位涨 10% + 50% 仓位涨 0% = +5%
        weights = {"A": 0.5, "B": 0.5}
        start_px = {"A": 100.0, "B": 100.0}
        end_px = {"A": 110.0, "B": 100.0}
        ret, _ = pnl._period_return(weights, start_px, end_px)
        self.assertAlmostEqual(ret, 5.0, places=4)

    def test_missing_end_price_skipped_and_renormalized(self):
        # B 末价缺失 → 跳过 B，组合收益按剩余券 A 归一（A 涨 10% → +10%）
        weights = {"A": 0.5, "B": 0.5}
        start_px = {"A": 100.0, "B": 100.0}
        end_px = {"A": 110.0}  # B 缺
        ret, skipped = pnl._period_return(weights, start_px, end_px)
        self.assertAlmostEqual(ret, 10.0, places=4)
        self.assertEqual(skipped, 1)

    def test_empty_weights_returns_zero(self):
        ret, skipped = pnl._period_return({}, {}, {})
        self.assertEqual(ret, 0.0)
        self.assertEqual(skipped, 0)

    def test_zero_end_price_skipped_not_counted_as_total_loss(self):
        # 面板里存在价格为 0 的退市/违约券（数据缺陷），末价 0 应跳过该券，
        # 不能当成真实的 -100% 收益计入组合
        weights = {"A": 0.5, "B": 0.5}
        start_px = {"A": 100.0, "B": 100.0}
        end_px = {"A": 110.0, "B": 0.0}
        ret, skipped = pnl._period_return(weights, start_px, end_px)
        self.assertAlmostEqual(ret, 10.0, places=4)
        self.assertEqual(skipped, 1)


class TestWeeklySignalDates(unittest.TestCase):
    def test_keeps_only_each_weeks_last_available_trading_day(self):
        signal_calendar = pd.to_datetime([
            "2026-06-01", "2026-06-02", "2026-06-03", "2026-06-04", "2026-06-05",
            "2026-06-08", "2026-06-09", "2026-06-10", "2026-06-11",
        ])
        # 06-12 假设休市；未来日历里的 06-15 证明 06-11 是该缩短周最后交易日。
        trade_calendar = signal_calendar.append(pd.DatetimeIndex(["2026-06-15"]))
        signal_dates = [day.strftime("%Y-%m-%d") for day in signal_calendar]
        self.assertEqual(
            pnl._weekly_signal_dates(signal_dates, trade_calendar),
            ["2026-06-05", "2026-06-11"],
        )

    def test_recorded_weekly_history_keeps_last_snapshot_in_each_week(self):
        # 06-24 虽不是周末，却是该周唯一真实留存快照，不能事后删除；
        # 07-06~07-10 同周多次补跑则只采用最后的 07-10。
        signal_dates = [
            "2026-06-24", "2026-07-03", "2026-07-06",
            "2026-07-07", "2026-07-08", "2026-07-09", "2026-07-10",
        ]
        self.assertEqual(
            pnl._last_recorded_signal_each_week(signal_dates),
            ["2026-06-24", "2026-07-03", "2026-07-10"],
        )

    def test_daily_rebalance_calendar_supports_explicit_signal_replay(self):
        calendar = pd.bdate_range("2026-06-22", periods=5)
        self.assertEqual(rebalance_dates(calendar, "D"), list(calendar))


class TestSignalWeightsToTargetWide(unittest.TestCase):
    """口径 B 的权重铺表：信号日权重要落到引擎会真正读取的周调仓日上。

    引擎只在自己的周调仓日（每周最后交易日）读 target_weight_wide；
    纸面信号日往往不是周调仓日，直接按信号日填表引擎一行都读不到，
    权重行全 NaN 时旧引擎还会回退成按分数选 top-N（假信号）。
    正确做法：每个信号日的权重放到其后第一个周调仓日，其余日保持 NaN
    （新引擎语义：NaN 行 = 无指令 = 持仓不动，等价买入持有）。
    """

    def test_signal_lands_on_next_weekly_rebalance_day(self):
        index = pd.bdate_range("2026-06-01", periods=15)  # 06-01 ~ 06-19
        cols = ["A", "B"]
        wide = pnl._signal_weights_to_target_wide(
            {"2026-06-03": {"A": 0.5}}, index, cols, start="2026-06-03")
        # 06-03 是周三，所在周最后交易日为 06-05 → 权重应落在 06-05
        self.assertAlmostEqual(wide.loc[pd.Timestamp("2026-06-05"), "A"], 0.5)
        self.assertTrue(wide.loc[pd.Timestamp("2026-06-03")].isna().all())
        # 其后没有新信号的周调仓日应保持 NaN（无指令=持仓不动）
        self.assertTrue(wide.loc[pd.Timestamp("2026-06-12")].isna().all())
        self.assertTrue(wide.loc[pd.Timestamp("2026-06-19")].isna().all())

    def test_two_signals_map_to_their_own_weeks(self):
        index = pd.bdate_range("2026-06-01", periods=15)
        cols = ["A", "B"]
        wide = pnl._signal_weights_to_target_wide(
            {"2026-06-03": {"A": 1.0}, "2026-06-10": {"B": 1.0}},
            index, cols, start="2026-06-03")
        self.assertAlmostEqual(wide.loc[pd.Timestamp("2026-06-05"), "A"], 1.0)
        self.assertAlmostEqual(wide.loc[pd.Timestamp("2026-06-12"), "B"], 1.0)
        # 新信号行用显式 0 打底：A=0 是"卖出 A"的明确指令，不是 NaN（无指令）
        self.assertAlmostEqual(wide.loc[pd.Timestamp("2026-06-12"), "A"], 0.0)

    def test_executable_replay_keeps_original_signal_date(self):
        index = pd.bdate_range("2026-06-22", periods=8)
        wide = pnl._signal_weights_to_daily_target_wide(
            {"2026-06-24": {"A": 0.6}}, index, ["A", "B"],
        )
        self.assertAlmostEqual(wide.loc[pd.Timestamp("2026-06-24"), "A"], 0.6)
        self.assertAlmostEqual(wide.loc[pd.Timestamp("2026-06-24"), "B"], 0.0)
        self.assertTrue(wide.loc[pd.Timestamp("2026-06-25")].isna().all())


class TestHoldingPeriodPnl(unittest.TestCase):
    def test_no_positions_does_not_raise(self):
        # 不存在的策略 → 返回空列表，不抛错
        result = pnl.holding_period_pnl("does_not_exist_strategy")
        self.assertIsInstance(result, list)


class TestPaperNav(unittest.TestCase):
    def test_returns_none_or_dict(self):
        # 无持仓返回 None；有持仓返回含 nav 序列的 dict，绝不抛错
        result = pnl.paper_nav("does_not_exist_strategy")
        self.assertTrue(result is None or isinstance(result, dict))
        if isinstance(result, dict):
            self.assertIn("nav", result)
            self.assertIsInstance(result["nav"], pd.Series)


if __name__ == "__main__":
    unittest.main()
