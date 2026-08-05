"""持仓配权研究 run_holding_weight_study 的单元测试。

锁定可断言的契约（不依赖真实历史数据）：
  - 四种配权方案都产出合法权重（逐日和≈1、非负）
  - 选券复刻与主策略同构：同一批券在所有方案中一致
  - 单券上限方案确实封顶
  - 反波动加权：低波券拿到更高权重
"""
import unittest

import numpy as np
import pandas as pd

from src.backtest import run_holding_weight_study as hw


class HoldingWeightSchemesTest(unittest.TestCase):
    def setUp(self):
        # 40 个交易日：够 _weights_inv_vol 的 rolling(60,min_periods=30) 算出波动率，
        # 不落进"无波动数据退化等权"的分支（该分支只在历史很短的早期触发）。
        self.idx = pd.date_range("2022-01-03", periods=40, freq="B")
        self.cols = ["110001", "110002", "110003", "110004"]
        # picks：每期选前 3 只（模拟 baseline 选券结果）
        self.picks = {d: ["110001", "110002", "110003"] for d in self.idx}
        rng = np.random.RandomState(0)
        self.raw_score = pd.DataFrame(rng.rand(40, 4), index=self.idx, columns=self.cols)
        # 110001 波动最小、110003 波动最大
        ret = pd.DataFrame({
            "110001": rng.normal(0, 0.002, 40),
            "110002": rng.normal(0, 0.010, 40),
            "110003": rng.normal(0, 0.030, 40),
            "110004": rng.normal(0, 0.010, 40),
        }, index=self.idx)
        self.ctx = {"daily_ret": ret, "raw_score": self.raw_score}

    def _valid(self, w):
        self.assertTrue((w.values >= -1e-9).all(), "权重出现负值")
        sums = w.sum(axis=1)
        nonzero = sums[sums > 1e-9]
        self.assertTrue((abs(nonzero - 1.0) < 1e-6).all(), "选券日权重和不为 1")

    def test_all_schemes_produce_valid_weights(self):
        # 选 20 只券（等权 5% < 8% 上限），保证 cap8 不误触发、权重和为 1
        cols = [f"1100{i:02d}" for i in range(24)]
        idx = self.idx
        picks = {d: cols[:20] for d in idx}
        rng = np.random.RandomState(9)
        ctx = {
            "daily_ret": pd.DataFrame(rng.normal(0, 0.01, (len(idx), 24)), index=idx, columns=cols),
            "raw_score": pd.DataFrame(rng.rand(len(idx), 24), index=idx, columns=cols),
        }
        for name, fn in hw.WEIGHT_SCHEMES.items():
            w = fn(picks, cols, idx, **ctx)
            with self.subTest(scheme=name):
                self._valid(w)

    def test_equal_is_uniform(self):
        w = hw._weights_equal(self.picks, self.cols, self.idx)
        row = w.iloc[-1]
        held = row[row > 0]
        self.assertEqual(len(held), 3)
        self.assertTrue((abs(held - 1.0 / 3) < 1e-9).all())

    def test_cap8_never_exceeds_cap(self):
        # 用 20 只里选 5 只（等权 20% > 8%）触发封顶
        cols = [f"1100{i:02d}" for i in range(20)]
        picks = {d: cols[:5] for d in self.idx}
        w = hw._weights_cap8(picks, cols, self.idx)
        self.assertLessEqual(float(w.max().max()), 0.08 + 1e-9)

    def test_inv_vol_favors_low_vol_bond(self):
        w = hw._weights_inv_vol(self.picks, self.cols, self.idx, **self.ctx)
        last = w.iloc[-1]
        # 低波 110001 权重应高于高波 110003
        self.assertGreater(last["110001"], last["110003"])

    def test_selection_matches_baseline_shape(self):
        # 选券复刻：产出应逐日给出 <=N_HOLD 只、来自 eligible 的券
        idx = pd.date_range("2022-01-03", periods=5, freq="W-FRI")
        cols = [f"1100{i:02d}" for i in range(30)]
        rng = np.random.RandomState(3)
        raw = pd.DataFrame(rng.rand(5, 30), index=idx, columns=cols)
        eligible = pd.DataFrame(True, index=idx, columns=cols)
        picks = hw._baseline_selection(raw, eligible)
        for d, codes in picks.items():
            self.assertLessEqual(len(codes), hw.N_HOLD)
            self.assertEqual(len(codes), len(set(codes)), "选券出现重复")

    def test_weekly_selection_ignores_midweek_phantom_targets(self):
        """缓冲带的 prev 必须是上周真实目标，不能被周中未成交排名改写。"""
        idx = pd.bdate_range("2024-01-01", periods=10)
        cols = [f"B{i:02d}" for i in range(50)]
        raw = pd.DataFrame(
            np.tile(np.arange(1.0, 51.0), (len(idx), 1)),
            index=idx,
            columns=cols,
        )
        # 第一周周五 B00 入选；第二周周中跌出 top40，周五回到第30名。
        # 周频缓冲应继续保留 B00；逐日更新的旧实现会在周中把它丢掉。
        raw.loc[idx[5:9], "B00"] = 100.0
        second_friday = pd.Series(
            np.arange(1.0, 51.0), index=cols,
        )
        second_friday.loc["B00"] = 30.5
        raw.loc[idx[-1]] = second_friday
        eligible = pd.DataFrame(True, index=idx, columns=cols)

        weekly = hw._baseline_selection(raw, eligible, rebalance_freq="W")
        daily = hw._baseline_selection(raw, eligible, rebalance_freq="D")

        self.assertIn("B00", weekly[idx[-1]])
        self.assertNotIn("B00", daily[idx[-1]])


if __name__ == "__main__":
    unittest.main()
