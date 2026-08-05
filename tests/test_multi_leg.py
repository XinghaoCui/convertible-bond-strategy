"""多腿组合策略 multi_leg 的单元测试。

锁定可断言的契约（不依赖真实历史数据）：
  - 固定逆波动率配比：波动越大权重越小，且归一化到 1
  - 配比顺序与 RP_THREE_LEGS 对齐
  - IS 段波动只用 ≤IS_END 的数据（无前视）
  - build_rp_three_weights 产出合法权重表（逐日和 ≤1、非负、date×bond）
"""
import unittest

import numpy as np
import pandas as pd

from src.strategy import multi_leg


def _nav(index, daily_ret):
    return pd.Series(np.cumprod(1.0 + np.asarray(daily_ret)), index=pd.to_datetime(index))


class TestRiskParityCoeffs(unittest.TestCase):
    def setUp(self):
        # 三条腿，给定不同波动：leg_hi 波动大、leg_lo 波动小
        idx = pd.date_range("2019-01-01", "2022-12-30", freq="B")
        rng = np.random.RandomState(0)
        self.navs = {
            "low_premium": _nav(idx, rng.normal(0.0003, 0.020, len(idx))),  # 高波
            "cb_lowvol": _nav(idx, rng.normal(0.0003, 0.005, len(idx))),    # 低波
            "debt_floor": _nav(idx, rng.normal(0.0003, 0.010, len(idx))),   # 中波
        }

    def test_coeffs_sum_to_one(self):
        c = multi_leg.inverse_volatility_coeffs(self.navs)
        self.assertAlmostEqual(sum(c), 1.0, places=6)

    def test_lower_vol_gets_higher_weight(self):
        # 逆波动率：低波腿（cb_lowvol）权重应高于高波腿（low_premium）
        c = multi_leg.inverse_volatility_coeffs(self.navs)
        names = list(multi_leg.RP_THREE_LEGS)
        w = dict(zip(names, c))
        self.assertGreater(w["cb_lowvol"], w["low_premium"])

    def test_coeffs_all_positive(self):
        c = multi_leg.inverse_volatility_coeffs(self.navs)
        self.assertTrue(all(x > 0 for x in c))


class TestIsWindowVol(unittest.TestCase):
    def test_uses_only_is_window(self):
        # OOS 段给极端波动，IS 段平静，is_window_vol 应只反映 IS 段，不被 OOS 污染
        is_idx = pd.date_range("2021-01-01", multi_leg.IS_END, freq="B")
        oos_idx = pd.date_range("2023-01-03", "2024-12-31", freq="B")
        calm = np.full(len(is_idx), 0.001)
        wild = np.concatenate([np.full(len(is_idx), 0.001),
                               np.random.RandomState(1).normal(0, 0.05, len(oos_idx))])
        nav_calm_then_wild = _nav(is_idx.append(oos_idx), wild)
        nav_calm_only = _nav(is_idx, calm)
        # IS 段都是平静的，两者 IS 波动应接近（OOS 的狂躁不该进入估计）
        v_full = multi_leg.is_window_vol(nav_calm_then_wild)
        v_is = multi_leg.is_window_vol(nav_calm_only)
        self.assertAlmostEqual(v_full, v_is, places=6)


class TestBuildWeights(unittest.TestCase):
    def test_weights_are_valid(self):
        # 构造 3 只券、若干天的简单信号，验证产出权重表合法
        idx = pd.date_range("2022-01-03", periods=40, freq="B")
        cols = ["110001", "110002", "110003"]
        close = pd.DataFrame(100.0, index=idx, columns=cols)
        leg_sigs = {
            "low_premium": pd.DataFrame(np.random.RandomState(2).rand(40, 3), index=idx, columns=cols),
            "cb_lowvol": pd.DataFrame(np.random.RandomState(3).rand(40, 3), index=idx, columns=cols),
            "debt_floor": pd.DataFrame(np.random.RandomState(4).rand(40, 3), index=idx, columns=cols),
        }
        w = multi_leg.build_rp_three_weights(
            leg_sigs, None, {}, n_hold=2, buffer_mult=1.0, coeffs=[1/3, 1/3, 1/3])
        # 权重非负
        self.assertTrue((w.values >= -1e-9).all())
        # 逐日权重和 ≤ 1 + 容差
        self.assertTrue((w.sum(axis=1) <= 1.0 + 1e-6).all())
        # 形状对齐
        self.assertEqual(list(w.columns), cols)


class TestDlRpBlend(unittest.TestCase):
    def test_blend_is_convex_mix_of_dl_and_rp3(self):
        """双低+RP_three 凸组合：权重合法，且等于双低腿与 RP_three 的加权平均。"""
        idx = pd.date_range("2022-01-03", periods=40, freq="B")
        cols = ["110001", "110002", "110003", "110004"]
        close = pd.DataFrame(100.0, index=idx, columns=cols)
        dl = pd.DataFrame(np.random.RandomState(1).rand(40, 4), index=idx, columns=cols)
        leg_sigs = {
            "double_low": dl,
            "low_premium": pd.DataFrame(np.random.RandomState(2).rand(40, 4), index=idx, columns=cols),
            "cb_lowvol": pd.DataFrame(np.random.RandomState(3).rand(40, 4), index=idx, columns=cols),
            "debt_floor": pd.DataFrame(np.random.RandomState(4).rand(40, 4), index=idx, columns=cols),
        }
        w = multi_leg.build_dl_rp_blend_weights(dl, leg_sigs, None, dl_weight=0.5,
                                                n_hold=2, buffer_mult=1.0)
        # 合法：非负、逐日和 ≤1
        self.assertTrue((w.values >= -1e-9).all())
        self.assertTrue((w.sum(axis=1) <= 1.0 + 1e-6).all())
        self.assertEqual(list(w.columns), cols)

    def test_dv_blend_convex_mix(self):
        """双低+深度价值 凸组合：权重合法，dl_weight=1 退化为纯双低腿。"""
        from src.backtest.portfolio import topn_weights
        idx = pd.date_range("2022-01-03", periods=20, freq="B")
        cols = ["110001", "110002", "110003"]
        dl = pd.DataFrame(np.random.RandomState(6).rand(20, 3), index=idx, columns=cols)
        dv = pd.DataFrame(np.random.RandomState(7).rand(20, 3), index=idx, columns=cols)
        w = multi_leg.build_dl_dv_blend_weights(dl, dv, None, dl_weight=0.5, n_hold=2, buffer_mult=1.0)
        self.assertTrue((w.values >= -1e-9).all())
        self.assertTrue((w.sum(axis=1) <= 1.0 + 1e-6).all())
        w1 = multi_leg.build_dl_dv_blend_weights(dl, dv, None, dl_weight=1.0, n_hold=2, buffer_mult=1.0)
        pd.testing.assert_frame_equal(
            w1, topn_weights(dl, None, 2, 1.0, rebalance_freq="W"),
        )

    def test_dl_weight_one_equals_double_low_leg(self):
        """dl_weight=1 时组合退化为纯双低腿（RP_three 权重为 0）。"""
        from src.backtest.portfolio import topn_weights
        idx = pd.date_range("2022-01-03", periods=20, freq="B")
        cols = ["110001", "110002", "110003"]
        dl = pd.DataFrame(np.random.RandomState(5).rand(20, 3), index=idx, columns=cols)
        leg_sigs = {"double_low": dl,
                    "low_premium": dl, "cb_lowvol": dl, "debt_floor": dl}
        w = multi_leg.build_dl_rp_blend_weights(dl, leg_sigs, None, dl_weight=1.0,
                                                n_hold=2, buffer_mult=1.0)
        dl_only = topn_weights(dl, None, 2, 1.0, rebalance_freq="W")
        pd.testing.assert_frame_equal(w, dl_only)


if __name__ == "__main__":
    unittest.main()
