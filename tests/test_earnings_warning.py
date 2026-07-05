"""业绩预告困境数据层与无前视困境掩码的单元测试。

锁定契约：
  - report_periods 生成季度报告期串，到给定日期为止。
  - _finalized 判定报告期预告窗口是否已关闭（关闭才可永久缓存，未关闭要重抓）。
  - load_distress_events 拼全部缓存、只留真恶化类（首亏/续亏/增亏），排除扭亏/减亏/预增。
  - filters.earnings_distress_mask 无前视：困境标记从公告日生效、active_days 后过期，
    公告日之前一律保留（不能用未来的预告去剔历史持仓）。
"""
from __future__ import annotations

import datetime as dt
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.data import fetch_earnings_warning as ew


class TestReportPeriods(unittest.TestCase):
    def test_quarter_ends_through_date(self):
        self.assertEqual(ew.report_periods(2018, dt.date(2019, 2, 1)),
                         ["20180331", "20180630", "20180930", "20181231"])

    def test_partial_year(self):
        self.assertEqual(ew.report_periods(2018, dt.date(2018, 7, 1)),
                         ["20180331", "20180630"])


class TestFinalized(unittest.TestCase):
    def test_old_period_finalized(self):
        # 2022 年报预告窗口早已关闭，可永久缓存
        self.assertTrue(ew._finalized("20221231", dt.date(2026, 7, 6)))

    def test_current_open_period_not_finalized(self):
        # 一季报期末 2026-03-31，加约 5 个月窗口还没到今天，未定稿要重抓
        self.assertFalse(ew._finalized("20260331", dt.date(2026, 7, 6)))

    def test_future_period_not_finalized(self):
        self.assertFalse(ew._finalized("20261231", dt.date(2026, 7, 6)))


class TestLoadDistressEvents(unittest.TestCase):
    def test_concats_and_filters_to_distress(self):
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            pd.DataFrame({
                "股票代码": ["000001", "000002", "000004"],
                "预告类型": ["首亏", "预增", "扭亏"],
                "公告日期": ["2023-01-31", "2023-01-31", "2023-01-31"],
                "report_period": ["20221231"] * 3,
            }).to_csv(d / "20221231.csv", index=False, encoding="utf-8-sig")
            pd.DataFrame({
                "股票代码": ["000003"],
                "预告类型": ["续亏"],
                "公告日期": ["2024-01-31"],
                "report_period": ["20231231"],
            }).to_csv(d / "20231231.csv", index=False, encoding="utf-8-sig")
            ev = ew.load_distress_events(cache_dir=d)
        # 只留真恶化（首亏/续亏），预增与扭亏剔除
        self.assertEqual(set(ev["股票代码"]), {"000001", "000003"})
        self.assertEqual(len(ev), 2)
        self.assertTrue(pd.api.types.is_datetime64_any_dtype(ev["公告日期"]))


class TestEarningsDistressMask(unittest.TestCase):
    def test_mask_lags_to_announcement_and_expires(self):
        from src.strategy import filters

        idx = pd.to_datetime(["2023-01-01", "2023-02-01", "2024-03-01"])
        cols = ["113001"]
        events = pd.DataFrame({"股票代码": ["000070"],
                               "公告日期": [pd.Timestamp("2023-01-15")]})
        b2s = {"113001": "000070"}
        m = filters.earnings_distress_mask(idx, cols, active_days=365, events=events, b2s=b2s)
        # 公告前(01-01)保留；公告后一年内(02-01)剔除；超一年(2024-03-01)恢复保留
        self.assertEqual(list(m["113001"].astype(bool)), [True, False, True])

    def test_unmapped_or_no_event_kept(self):
        from src.strategy import filters

        idx = pd.to_datetime(["2023-06-01"])
        cols = ["113001", "113002"]
        events = pd.DataFrame({"股票代码": ["000070"], "公告日期": [pd.Timestamp("2023-01-15")]})
        b2s = {"113001": "000999"}  # 113001 映射到无困境事件的正股；113002 无映射
        m = filters.earnings_distress_mask(idx, cols, active_days=365, events=events, b2s=b2s)
        # 无困境事件或无映射的券一律从宽保留
        self.assertTrue(bool(m.loc[idx[0], "113001"]))
        self.assertTrue(bool(m.loc[idx[0], "113002"]))


if __name__ == "__main__":
    unittest.main()
