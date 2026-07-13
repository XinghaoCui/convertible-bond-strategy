"""weekly_report 滑点统计的单元测试。

锁定契约：
  - _slippage_series：优先用手填 slippage_bp，缺失时用计划价/实际价按方向算；丢弃 NaN。
  - 周报同时报中位数与均值：单笔极端滑点会污染均值，中位数更能反映"典型执行成本"，
    两者都要有（2026-07-09 加中位数）。
"""
from __future__ import annotations

import unittest

import pandas as pd

from src.paper_trading import weekly_report as wr


def _trades(rows):
    cols = ["planned_price", "actual_price", "action", "slippage_bp", "status"]
    return pd.DataFrame([{c: r.get(c, "") for c in cols} for r in rows])


class TestSlippageSeries(unittest.TestCase):
    def test_buy_and_sell_direction(self):
        trades = _trades([
            {"planned_price": 100.0, "actual_price": 101.0, "action": "BUY"},   # +100bp 不利
            {"planned_price": 100.0, "actual_price": 101.0, "action": "SELL"},  # -100bp 有利
        ])
        slip = wr._slippage_series(trades)
        self.assertAlmostEqual(slip.iloc[0], 100.0)
        self.assertAlmostEqual(slip.iloc[1], -100.0)

    def test_manual_overrides_calc(self):
        trades = _trades([
            {"planned_price": 100.0, "actual_price": 101.0, "action": "BUY", "slippage_bp": 5.0},
        ])
        self.assertAlmostEqual(wr._slippage_series(trades).iloc[0], 5.0)

    def test_review_only_rows_are_excluded(self):
        trades = _trades([
            {"planned_price": 100.0, "actual_price": 100.0, "action": "SELL",
             "status": "REVIEW_ONLY"},
            {"planned_price": 100.0, "actual_price": 101.0, "action": "BUY",
             "status": "FILLED"},
        ])
        slip = wr._slippage_series(trades)
        self.assertEqual(len(slip), 1)
        self.assertAlmostEqual(float(slip.iloc[0]), 100.0)


class TestMedianVsMean(unittest.TestCase):
    """B 的核心价值：一笔几百 bp 的极端滑点带飞均值，中位数不受影响。"""

    def test_outlier_pollutes_mean_not_median(self):
        trades = _trades([
            {"planned_price": 100.0, "actual_price": 100.1, "action": "BUY"},   # 10bp
            {"planned_price": 100.0, "actual_price": 100.12, "action": "BUY"},  # 12bp
            {"planned_price": 100.0, "actual_price": 100.15, "action": "BUY"},  # 15bp
            {"planned_price": 100.0, "actual_price": 104.0, "action": "BUY"},   # 400bp 极端
        ])
        slip = wr._slippage_series(trades)
        self.assertGreater(float(slip.mean()), 100.0)      # 均值被 400bp 带飞
        self.assertLess(float(slip.median()), 15.0)         # 中位数仍反映典型水平
        self.assertAlmostEqual(float(slip.median()), 13.5)  # (12+15)/2


if __name__ == "__main__":
    unittest.main()
