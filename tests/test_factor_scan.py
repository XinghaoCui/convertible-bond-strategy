"""2026-07-05 因子研究新增纯函数的单元测试。

锁定契约：
  - stock_quality_mask：正股 < K 剔除；缺正股数据从宽保留（不 NaN 误杀）
  - amplitude_signal：低振幅券得低信号值（越小越优），无前视（rolling 均值）
  - cumulative_revisions_wide：只计生效日 ≤ 当日的下修，无前视
"""
from __future__ import annotations

import unittest
from unittest import mock

import numpy as np
import pandas as pd


class TestStockQualityMask(unittest.TestCase):
    def test_penny_excluded_missing_lenient(self):
        from src.strategy import filters

        idx = pd.date_range("2024-01-01", periods=3, freq="B")
        cols = ["110001", "110002", "110003"]  # A penny, B normal, C missing
        fake_wide = pd.DataFrame({
            "110001": [0.8, 0.9, 0.7],   # 仙股 <2
            "110002": [5.0, 5.1, 5.2],   # 正常
            "110003": [np.nan] * 3,      # 缺正股数据
        }, index=idx)
        with mock.patch.object(filters, "_stock_close_wide", return_value=fake_wide):
            m = filters.stock_quality_mask(idx, cols, min_stock_price=2.0)
        # A 剔除、B 保留、C 缺数据从宽保留
        self.assertFalse(bool(m.loc[idx[0], "110001"]))
        self.assertTrue(bool(m.loc[idx[0], "110002"]))
        self.assertTrue(bool(m.loc[idx[0], "110003"]))
        # 全部为布尔、无 NaN
        self.assertEqual(m.isna().sum().sum(), 0)

    def test_threshold_boundary(self):
        from src.strategy import filters

        idx = pd.date_range("2024-01-01", periods=1, freq="B")
        cols = ["110001", "110002"]
        fake = pd.DataFrame({"110001": [2.0], "110002": [1.99]}, index=idx)
        with mock.patch.object(filters, "_stock_close_wide", return_value=fake):
            m = filters.stock_quality_mask(idx, cols, min_stock_price=2.0)
        # 恰好 2.0 不 <2.0 → 保留；1.99 <2.0 → 剔除
        self.assertTrue(bool(m.loc[idx[0], "110001"]))
        self.assertFalse(bool(m.loc[idx[0], "110002"]))


class TestMainStrategyEligible(unittest.TestCase):
    def test_ands_stock_quality_into_maturity(self):
        """主策略资格 = 到期过滤 AND 正股质量筛。正股仙股券即使到期合格也被剔除。"""
        from src.strategy import filters

        idx = pd.date_range("2024-01-01", periods=2, freq="B")
        cols = ["110001", "110002"]
        score = pd.DataFrame(1.0, index=idx, columns=cols)
        maturity = pd.DataFrame({"110001": [True, True], "110002": [True, True]}, index=idx)
        # 110002 正股是仙股 → 质量筛剔除
        quality = pd.DataFrame({"110001": [True, True], "110002": [False, False]}, index=idx)
        with mock.patch.object(filters, "build_filter_masks", return_value={"maturity": maturity}), \
             mock.patch.object(filters, "stock_quality_mask", return_value=quality):
            elig = filters.main_strategy_eligible(score)
        self.assertTrue(bool(elig.loc[idx[0], "110001"]))
        self.assertFalse(bool(elig.loc[idx[0], "110002"]))  # 到期合格但正股仙股 → 剔除


class TestAmplitudeSignal(unittest.TestCase):
    def test_low_amplitude_gets_lower_value(self):
        from src.strategy import signals

        idx = pd.date_range("2024-01-01", periods=15, freq="B")
        # A 窄幅（high-low 小），B 宽幅
        rows = []
        for d in idx:
            rows.append({"date": d, "bond_code": "110001", "high": 101.0, "low": 100.0, "close": 100.0})
            rows.append({"date": d, "bond_code": "110002", "high": 110.0, "low": 100.0, "close": 100.0})
        cb = pd.DataFrame(rows)
        with mock.patch.object(signals, "load_all", return_value=cb) if hasattr(signals, "load_all") else \
                mock.patch("src.data.panel.load_all", return_value=cb):
            sig = signals.amplitude_signal(idx, ["110001", "110002"], window=5, min_periods=3)
        last = sig.iloc[-1]
        # 窄幅 A 的振幅信号应低于宽幅 B（越小越优）
        self.assertLess(float(last["110001"]), float(last["110002"]))
        self.assertAlmostEqual(float(last["110001"]), 0.01, places=4)  # 1/100
        self.assertAlmostEqual(float(last["110002"]), 0.10, places=4)  # 10/100


class TestDeepValueSignal(unittest.TestCase):
    def test_prefers_low_convvalue_and_near_floor(self):
        """深度价值篮子：低转股价值 + 价格贴近债底的券得低分（越小越优）。"""
        from src.strategy import signals

        idx = pd.date_range("2024-01-01", periods=2, freq="B")
        cols = ["A", "B", "C"]
        # A: 低 conv_value + 价贴债底(优)；C: 高 conv_value + 价远高于债底(劣)
        panel = pd.DataFrame({
            "date": list(idx) * 3,
            "bond_code": ["A"] * 2 + ["B"] * 2 + ["C"] * 2,
            "conv_value_em": [60, 60, 90, 90, 130, 130],
            "bond_price": [101, 101, 110, 110, 140, 140],
            "bond_floor": [100, 100, 100, 100, 100, 100],
        })
        with mock.patch.object(signals, "_panel", return_value=panel):
            sig = signals.deep_value_signal(idx, cols)
        last = sig.iloc[-1]
        self.assertLess(float(last["A"]), float(last["C"]))  # A 更优（分更低）
        self.assertLess(float(last["A"]), float(last["B"]))


class TestCumulativeRevisionsCausal(unittest.TestCase):
    def test_only_counts_past_revisions(self):
        from src.strategy import downward

        idx = pd.date_range("2024-01-01", periods=6, freq="B")
        cols = ["110001"]
        # 一次下修生效日在第 4 天
        ev = pd.DataFrame({"bond_code": ["110001"],
                           "eff_date": [pd.Timestamp(idx[3])]})
        with mock.patch.object(downward, "load_events", return_value=ev):
            rev = downward.cumulative_revisions_wide(idx, cols)
        # 生效日之前为 0，生效日起为 1（无前视：第 1~3 天看不到未来的下修）
        self.assertEqual(float(rev.loc[idx[0], "110001"]), 0.0)
        self.assertEqual(float(rev.loc[idx[2], "110001"]), 0.0)
        self.assertEqual(float(rev.loc[idx[3], "110001"]), 1.0)
        self.assertEqual(float(rev.loc[idx[5], "110001"]), 1.0)


if __name__ == "__main__":
    unittest.main()
