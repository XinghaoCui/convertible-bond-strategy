"""regime 信号灯纯函数 current_regime_snapshot 的单元测试。

锁定可断言契约（用合成 Series，不依赖真实数据文件）：
  - 绿灯条件：中位溢价率 < 近 1 年基线 且 因子动量 > 0
  - 红灯条件：任一不满足
  - 返回字段齐全、light 取值合法、取的是最新一日
  - 无未来函数：快照只反映最新可用日，缺失值优雅处理
"""
import unittest

import numpy as np
import pandas as pd

from src.backtest.run_regime_monitor import current_regime_snapshot, weekly_light


def _series(vals, start="2025-01-01"):
    idx = pd.date_range(start, periods=len(vals), freq="B")
    return pd.Series(vals, index=idx, dtype=float)


class TestCurrentRegimeSnapshot(unittest.TestCase):
    def test_green_when_cheap_and_factor_up(self):
        # 最新日：中位溢价率 30 < 基线 40，且因子动量 +0.05 > 0 → 绿灯
        prem = _series([50, 45, 30])
        base = _series([42, 41, 40])
        vol = _series([0.15, 0.16, 0.17])
        mom = _series([-0.01, 0.02, 0.05])
        snap = current_regime_snapshot(prem, base, vol, mom)
        self.assertEqual(snap["light"], "绿灯")
        self.assertEqual(snap["date"], "2025-01-03")

    def test_red_when_expensive(self):
        # 最新日：中位溢价率 60 > 基线 40 → 红灯（即便因子动量为正）
        prem = _series([50, 45, 60])
        base = _series([42, 41, 40])
        vol = _series([0.15, 0.16, 0.17])
        mom = _series([0.01, 0.02, 0.05])
        snap = current_regime_snapshot(prem, base, vol, mom)
        self.assertEqual(snap["light"], "红灯")

    def test_red_when_factor_down(self):
        # 便宜但因子动量为负 → 红灯
        prem = _series([50, 45, 30])
        base = _series([42, 41, 40])
        vol = _series([0.15, 0.16, 0.17])
        mom = _series([0.01, 0.02, -0.03])
        snap = current_regime_snapshot(prem, base, vol, mom)
        self.assertEqual(snap["light"], "红灯")

    def test_fields_present_and_valid(self):
        prem = _series([50, 45, 30])
        base = _series([42, 41, 40])
        vol = _series([0.15, 0.16, 0.17])
        mom = _series([0.01, 0.02, 0.05])
        snap = current_regime_snapshot(prem, base, vol, mom)
        for key in ("date", "prem_median", "prem_baseline", "mkt_vol_ann_pct",
                    "factor_mom_pct", "light"):
            self.assertIn(key, snap)
        self.assertIn(snap["light"], ("绿灯", "红灯"))
        # 数值字段口径：波动和动量按百分比给（×100）
        self.assertAlmostEqual(snap["mkt_vol_ann_pct"], 17.0, places=1)
        self.assertAlmostEqual(snap["factor_mom_pct"], 5.0, places=1)

    def test_handles_trailing_nan(self):
        # 最新日基线为 NaN（不足 1 年）→ 不该崩，应回退到最近一个可判定日
        prem = _series([50, 45, 30])
        base = pd.Series([42.0, 41.0, np.nan], index=prem.index)
        vol = _series([0.15, 0.16, 0.17])
        mom = _series([0.01, 0.02, 0.05])
        snap = current_regime_snapshot(prem, base, vol, mom)
        # 回退到 2025-01-02（基线 41，溢价率 45 > 41 → 红灯），不抛错
        self.assertEqual(snap["date"], "2025-01-02")
        self.assertIn(snap["light"], ("绿灯", "红灯"))


class TestWeeklyLight(unittest.TestCase):
    """周灯色对齐：给周收益分组必须用"该周起点（上周末）"已知的灯色。

    旧实现 green.resample("W").last() 直接对齐同标签周收益，等于用本周末
    （含本周自身数据算出）的灯色给本周收益分组，是前视。正确做法 shift(1)。
    """

    def test_week_return_uses_previous_week_end_light(self):
        # 第 1 周（01-05~01-09）灯全绿，第 2 周全红
        days = pd.bdate_range("2026-01-05", periods=10)
        green = pd.Series([True] * 5 + [False] * 5, index=days)
        wk_index = pd.DatetimeIndex([pd.Timestamp("2026-01-11"),
                                     pd.Timestamp("2026-01-18")])  # W-SUN 标签
        out = weekly_light(green, wk_index)
        # 第 1 周收益的分组灯 = 上周末（无数据）→ False；
        # 第 2 周收益的分组灯 = 第 1 周末的绿灯 → True
        self.assertFalse(bool(out.loc[pd.Timestamp("2026-01-11")]))
        self.assertTrue(bool(out.loc[pd.Timestamp("2026-01-18")]))


if __name__ == "__main__":
    unittest.main()
