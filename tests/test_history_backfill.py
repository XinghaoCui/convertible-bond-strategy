"""历史全域回补的单元测试。

背景（2026-07-04 发现）：面板只回溯当前可交易券，2019 年中横截面只剩 1 只券，
2018~2019 回测实际只持有 1 只券。涨到强赎退市的赢家全不在样本里，早年数字被
系统性压低。回补退市券历史是证据基座级修复。

锁定契约：
  - _targets(include_historical=True) 把历史券并进目标，conv_price 缺失也保留
  - 历史券的价值序列缓存永久有效（券已退市，序列是最终态，不许按新鲜度反复重抓）
  - 历史券跳过校验口径重建（无快照转股价，主口径单腿走）
  - 面板裁剪到 PANEL_START，防止老券把回测日历拖回 2015
  - fetch_history 只挑 11x/12x 前缀（其余映射不到交易所）
"""
from __future__ import annotations

import unittest
from unittest import mock

import pandas as pd

from src.data import build_double_low as bdl
from src.data import fetch_history


def _uni():
    # 128100 模拟搜特：被新浪实时表挂着（判活跃）但 conv_price 缺失。
    # 老实现会把它 dropna 丢掉，历史分支又轮不到它，八大爆雷券就这样静默消失。
    return pd.DataFrame({
        "bond_code": ["111001", "123001", "110030", "128015", "400001", "128100"],
        "stock_code": ["600001", "300001", "600519", "002415", "000001", "002503"],
        "conv_price": [10.0, 20.0, None, None, None, None],
        "conv_premium_rate": [5.0, 8.0, None, None, None, None],
        "in_spot_universe": [True, True, False, False, False, True],
        "in_redeem_universe": [True, True, False, False, False, False],
        "double_low_score": [120.0, 130.0, None, None, None, None],
    })


class TestTargets(unittest.TestCase):
    def test_default_targets_active_only(self):
        with mock.patch.object(bdl, "load_latest_universe", return_value=_uni()):
            t = bdl._targets(None)
        # 活跃券全保留：缺 conv_price 的（搜特型）不许被静默丢弃，
        # 主口径（东财价值序列）不需要转股价
        self.assertEqual(set(t["bond_code"]), {"111001", "123001", "128100"})

    def test_active_without_conv_price_kept_with_nan(self):
        with mock.patch.object(bdl, "load_latest_universe", return_value=_uni()):
            t = bdl._targets(None)
        row = t[t["bond_code"] == "128100"].iloc[0]
        self.assertTrue(pd.isna(row["conv_price"]))
        self.assertFalse(bool(row["is_hist"]))

    def test_include_historical_keeps_rows_without_conv_price(self):
        with mock.patch.object(bdl, "load_latest_universe", return_value=_uni()):
            t = bdl._targets(None, include_historical=True)
        codes = set(t["bond_code"])
        self.assertIn("110030", codes)
        self.assertIn("128015", codes)
        # is_hist 标记正确
        flags = t.set_index("bond_code")["is_hist"]
        self.assertFalse(bool(flags["111001"]))
        self.assertTrue(bool(flags["110030"]))


class TestHistoricalCachePolicy(unittest.TestCase):
    def test_hist_bond_uses_permanent_cache_and_skips_recon(self):
        calls = {}

        def fake_va(code, use_cache=True, min_last_date=None):
            calls["va_floor"] = min_last_date
            return pd.DataFrame({"date": pd.to_datetime(["2020-01-02"]),
                                 "conv_value_em": [100.0], "premium_em_pct": [5.0],
                                 "bond_floor": [92.0]})

        def fake_adj(code, use_cache=True, max_age_days=7.0):
            calls["adj_ttl"] = max_age_days
            return pd.DataFrame()

        def fake_recon(*a, **k):
            calls["recon"] = True
            return None

        cb = pd.DataFrame({"date": pd.to_datetime(["2020-01-02"]), "close": [101.0]})
        with mock.patch.object(bdl, "fetch_value_analysis", side_effect=fake_va), \
             mock.patch.object(bdl, "fetch_adj_logs", side_effect=fake_adj), \
             mock.patch.object(bdl, "reconstruct_bond", side_effect=fake_recon), \
             mock.patch.object(bdl, "load_daily", return_value=cb):
            df, _ = bdl._build_one("110030", "600519", float("nan"),
                                   value_floor="2026-07-03", is_hist=True)
        # 先断言"确实被调用"，再断言参数：calls.get() 无法区分"以 None 调用"和
        # "根本没调用"，若历史券被重构成完全跳过取数，旧断言照样通过（假阴性）
        self.assertIn("va_floor", calls, "历史券必须仍取价值序列（主口径单腿走）")
        self.assertIsNone(calls["va_floor"], "历史券必须用永久缓存（min_last_date=None）")
        self.assertIn("adj_ttl", calls, "历史券必须仍取下修记录")
        self.assertIsNone(calls["adj_ttl"], "历史券下修缓存必须永久有效")
        self.assertNotIn("recon", calls, "历史券应跳过校验口径重建")
        self.assertIsNotNone(df)


class TestReconSkipWithoutConvPrice(unittest.TestCase):
    def test_active_bond_without_conv_price_skips_recon(self):
        # conv_price 缺失时校验口径无从重建，必须跳过而不是拿 NaN 硬算
        calls = {}

        def fake_recon(*a, **k):
            calls["recon"] = True
            return None

        cb = pd.DataFrame({"date": pd.to_datetime(["2022-01-04"]), "close": [50.0]})
        va = pd.DataFrame({"date": pd.to_datetime(["2022-01-04"]),
                           "conv_value_em": [40.0], "premium_em_pct": [25.0],
                           "bond_floor": [60.0]})
        with mock.patch.object(bdl, "fetch_value_analysis", return_value=va), \
             mock.patch.object(bdl, "fetch_adj_logs", return_value=pd.DataFrame()), \
             mock.patch.object(bdl, "reconstruct_bond", side_effect=fake_recon), \
             mock.patch.object(bdl, "load_daily", return_value=cb):
            df, _ = bdl._build_one("128100", "002503", float("nan"), is_hist=False)
        self.assertNotIn("recon", calls)
        self.assertIsNotNone(df)


class TestPanelClip(unittest.TestCase):
    def test_clip_drops_rows_before_panel_start(self):
        df = pd.DataFrame({
            "date": pd.to_datetime(["2015-06-01", "2018-09-04", "2020-01-02"]),
            "bond_code": ["110030"] * 3, "double_low": [100.0, 110.0, 120.0],
        })
        out = bdl._clip_panel(df)
        self.assertEqual(len(out), 2)
        self.assertEqual(str(out["date"].min().date()), "2018-09-04")


class TestAlignedWidesClip(unittest.TestCase):
    def test_calendar_does_not_extend_before_panel_start(self):
        # 历史券日线可回到 2015：若价格侧日历不裁剪，回测会从 2015 起步、
        # 前三年全空仓吃年化稀释。对齐后的日历必须从 PANEL_START 起。
        from src.backtest import loader

        idx_old = pd.to_datetime(["2015-06-01", "2018-09-04", "2020-01-02"])
        score = pd.DataFrame({"110030": [None, 110.0, 120.0]}, index=idx_old[1:].union(idx_old[:1]))
        px = pd.DataFrame({"110030": [95.0, 100.0, 105.0]}, index=idx_old)
        with mock.patch.object(loader, "load_score_wide", return_value=score), \
             mock.patch.object(loader, "load_price_wide", return_value=(px, px)):
            s, o, c = loader.aligned_wides()
        self.assertGreaterEqual(str(c.index.min().date()), "2018-09-04")
        self.assertGreaterEqual(str(s.index.min().date()), "2018-09-04")


class TestHistoryCodes(unittest.TestCase):
    def test_only_exchange_mappable_prefixes(self):
        uni = _uni()
        codes = fetch_history._history_codes(uni)
        self.assertIn("110030", codes)
        self.assertIn("128015", codes)
        self.assertNotIn("400001", codes)   # 40x 映射不到沪深，放弃
        self.assertNotIn("111001", codes)   # 活跃券不属于历史回补


if __name__ == "__main__":
    unittest.main()
