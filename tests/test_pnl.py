"""纸面盘盈亏（P&L）纯函数测试。

pnl 模块把盈亏计算从展示中剥离，是可精确断言的纯函数：
口径 A 持仓区间盈亏给定权重+价格应得确定数值；口径 B 盯市净值走引擎。
"""
from __future__ import annotations

import unittest

import pandas as pd

from src.paper_trading import pnl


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
