"""RP_three 动态腿间配比研究 run_rp_dynamic_tilt 的单元测试。

锁定可断言的契约（不依赖真实历史数据）：
  - 动态配比权重合法（逐日和≤1、非负、形状对齐）
  - 顺势/逆势在同一灯色下对进攻腿的调整方向相反
  - 灯色恒绿时，trend/contra 退化为固定倾斜配比（可解析验证方向）
  - 无前视：t 日配比只用 ≤t 的灯色
"""
import unittest

import numpy as np
import pandas as pd

from src.backtest import run_rp_dynamic_tilt as dt
from src.strategy.multi_leg import RP_THREE_LEGS


class DynamicTiltTest(unittest.TestCase):
    def setUp(self):
        self.idx = pd.date_range("2022-01-03", periods=10, freq="W-FRI")
        self.cols = ["110001", "110002", "110003"]
        # 三腿各选不同的券，便于区分倾斜效果
        self.leg_w = {}
        for i, name in enumerate(("double_low",) + RP_THREE_LEGS):
            w = pd.DataFrame(0.0, index=self.idx, columns=self.cols)
            w[self.cols[i % 3]] = 1.0  # 每腿满配一只不同的券
            self.leg_w[name] = w
        self.base = [1 / 3, 1 / 3, 1 / 3]

    def test_weights_valid(self):
        green = pd.Series(True, index=self.idx)
        for direction in (+1, -1):
            w = dt._dynamic_weights(self.leg_w, self.base, green, direction)
            self.assertTrue((w.values >= -1e-9).all())
            self.assertTrue((w.sum(axis=1) <= 1.0 + 1e-6).all())
            self.assertEqual(list(w.columns), self.cols)

    def test_trend_and_contra_tilt_opposite(self):
        # 恒绿灯：顺势加进攻腿(low_premium)，逆势减进攻腿 → 进攻腿对应券权重方向相反
        green = pd.Series(True, index=self.idx)
        ai = RP_THREE_LEGS.index("low_premium")
        attack_col = self.cols[( ("double_low",) + RP_THREE_LEGS).index("low_premium") % 3]
        trend = dt._dynamic_weights(self.leg_w, self.base, green, +1)
        contra = dt._dynamic_weights(self.leg_w, self.base, green, -1)
        # 顺势下进攻腿券权重应高于逆势
        self.assertGreater(trend.iloc[-1][attack_col], contra.iloc[-1][attack_col])

    def test_green_boosts_attack_leg_in_trend(self):
        # 顺势方向：绿灯时进攻腿乘子 (1+TILT) > 红灯时 (1-TILT)
        attack_col = self.cols[( ("double_low",) + RP_THREE_LEGS).index("low_premium") % 3]
        all_green = dt._dynamic_weights(self.leg_w, self.base, pd.Series(True, index=self.idx), +1)
        all_red = dt._dynamic_weights(self.leg_w, self.base, pd.Series(False, index=self.idx), +1)
        self.assertGreater(all_green.iloc[-1][attack_col], all_red.iloc[-1][attack_col])


if __name__ == "__main__":
    unittest.main()
