"""业绩预告困境筛事件研究闸门的核心计算回归测试。

闸门结论取决于前瞻收益与尾部检测算得对，这里锁住这两个纯函数。
"""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.backtest.run_earnings_distress import _forward_return, _forward_tail


class TestForwardReturn(unittest.TestCase):
    def test_forward_return_h2(self):
        idx = pd.date_range("2023-01-02", periods=5, freq="D")
        price = pd.DataFrame({"A": [100.0, 101.0, 110.0, 120.0, 90.0]}, index=idx)
        fr = _forward_return(price, 2)
        self.assertAlmostEqual(fr["A"].iloc[0], 0.10)          # 110/100-1
        self.assertAlmostEqual(fr["A"].iloc[2], 90 / 110 - 1)  # 90/110-1
        self.assertTrue(np.isnan(fr["A"].iloc[3]))             # 末端不足 h
        self.assertTrue(np.isnan(fr["A"].iloc[4]))

    def test_delisted_uses_last_traded_price_not_nan(self):
        # 券在窗口内退市（T+h 处无价，但窗口内有过成交），要用停牌前最后成交价当终值，
        # 不能丢弃（丢弃会把最惨的退市结局剔出、把困境组均值幸存者偏差往上顶）。
        # 面板有 6 行是因为别的券还在交易；A 在第 3 行后退市。
        idx = pd.date_range("2023-01-02", periods=6, freq="D")
        price = pd.DataFrame({"A": [100.0, 95.0, 30.0, np.nan, np.nan, np.nan]}, index=idx)
        fr = _forward_return(price, 3)
        # i=0: T+3 无价, 但窗口 [95,30,nan] 最后有效价是 30 -> 30/100-1 = -0.70
        self.assertAlmostEqual(fr["A"].iloc[0], 30 / 100 - 1)
        # i=3: i+h=6 >= n=6, 真末端截断 -> NaN
        self.assertTrue(np.isnan(fr["A"].iloc[3]))

    def test_disappearance_immediately_after_base_carries_base_price(self):
        idx = pd.date_range("2023-01-02", periods=4, freq="D")
        price = pd.DataFrame({"A": [70.0, np.nan, np.nan, np.nan]}, index=idx)
        fr = _forward_return(price, 2)
        self.assertEqual(fr["A"].iloc[0], 0.0)


class TestForwardTail(unittest.TestCase):
    def test_detects_dip_within_window(self):
        idx = pd.date_range("2023-01-02", periods=5, freq="D")
        price = pd.DataFrame({"A": [100.0, 101.0, 79.0, 120.0, 90.0]}, index=idx)
        tail = _forward_tail(price, 2, level=80.0)
        self.assertEqual(tail["A"].iloc[0], 1.0)   # 未来两日含 79 < 80
        self.assertEqual(tail["A"].iloc[2], 0.0)   # 未来两日 [120,90] 无跌破
        self.assertTrue(np.isnan(tail["A"].iloc[3]))  # 末端不足 h

    def test_disappearance_uses_last_known_base_for_tail_state(self):
        idx = pd.date_range("2023-01-02", periods=4, freq="D")
        price = pd.DataFrame({
            "low": [70.0, np.nan, np.nan, np.nan],
            "high": [100.0, np.nan, np.nan, np.nan],
        }, index=idx)
        tail = _forward_tail(price, 2, level=80.0)
        self.assertEqual(tail["low"].iloc[0], 1.0)
        self.assertEqual(tail["high"].iloc[0], 0.0)


if __name__ == "__main__":
    unittest.main()
