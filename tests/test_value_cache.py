"""value_analysis / adj_logs 缓存新鲜度的单元测试。

背景（2026-07-03 发现）：fetch_value_analysis 的缓存是永久的，文件存在就直接读，
premium/bond_floor 字段因此冻结在 6 月初。这是 rp_three 信号日回退到 06-04、
layered 塌缩事故的共同根源，与 fetch_daily 06-10 修过的新鲜度 bug 同类。

锁定契约：
  - min_last_date=None：保持旧行为，缓存永久有效（研究脚本离线复现要用）
  - 缓存最新日期 >= min_last_date：直接用缓存，不联网
  - 缓存落后于 min_last_date：重抓并覆盖缓存
  - adj_logs 用 mtime TTL：文件够新不重抓，过期重抓（mtime 恒增长，
    不会像固定日期窗口那样把更新冻死）
"""
from __future__ import annotations

import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from src.data import double_low


def _write_cache(dirpath: Path, code: str, dates: list[str]) -> Path:
    path = dirpath / f"{code}.csv"
    pd.DataFrame({
        "date": dates,
        "bond_floor": [90.0] * len(dates),
        "conv_value_em": [100.0] * len(dates),
        "premium_em_pct": [10.0] * len(dates),
    }).to_csv(path, index=False)
    return path


class TestValueAnalysisFreshness(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.dir = Path(self._td.name)
        self._old = double_low.VALUE_ANALYSIS_DIR
        double_low.VALUE_ANALYSIS_DIR = self.dir

    def tearDown(self):
        double_low.VALUE_ANALYSIS_DIR = self._old
        self._td.cleanup()

    def test_fresh_cache_used_without_network(self):
        _write_cache(self.dir, "113001", ["2026-07-01", "2026-07-02"])
        with mock.patch.object(double_low.ak, "bond_zh_cov_value_analysis",
                               side_effect=AssertionError("不该联网")):
            df = double_low.fetch_value_analysis("113001", min_last_date="2026-07-02")
        self.assertEqual(len(df), 2)

    def test_stale_cache_triggers_refetch_and_overwrite(self):
        _write_cache(self.dir, "113001", ["2026-06-04"])
        fresh = pd.DataFrame({
            "日期": ["2026-07-02"], "纯债价值": [92.0], "转股价值": [101.0],
            "纯债溢价率": [5.0], "转股溢价率": [8.0],
        })
        with mock.patch.object(double_low.ak, "bond_zh_cov_value_analysis",
                               return_value=fresh):
            df = double_low.fetch_value_analysis("113001", min_last_date="2026-07-01")
        self.assertEqual(str(df["date"].max().date()), "2026-07-02")
        # 缓存被覆盖：再读一次（无网络）应是新数据
        with mock.patch.object(double_low.ak, "bond_zh_cov_value_analysis",
                               side_effect=AssertionError("不该联网")):
            again = double_low.fetch_value_analysis("113001", min_last_date="2026-07-01")
        self.assertEqual(str(again["date"].max().date()), "2026-07-02")

    def test_none_floor_keeps_legacy_behavior(self):
        _write_cache(self.dir, "113001", ["2026-06-04"])
        with mock.patch.object(double_low.ak, "bond_zh_cov_value_analysis",
                               side_effect=AssertionError("不该联网")):
            df = double_low.fetch_value_analysis("113001", min_last_date=None)
        self.assertEqual(len(df), 1)


class TestAdjLogsTtl(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.dir = Path(self._td.name)
        self._old = double_low.ADJ_LOGS_DIR
        double_low.ADJ_LOGS_DIR = self.dir

    def tearDown(self):
        double_low.ADJ_LOGS_DIR = self._old
        self._td.cleanup()

    def _write_adj(self, code: str) -> Path:
        path = self.dir / f"{code}.csv"
        pd.DataFrame({"eff_date": ["2025-01-01"], "price_before": [10.0],
                      "price_after": [8.0]}).to_csv(path, index=False)
        return path

    def test_recent_cache_not_refetched(self):
        self._write_adj("113001")
        with mock.patch.object(double_low.ak, "bond_cb_adj_logs_jsl",
                               side_effect=AssertionError("不该联网")):
            df = double_low.fetch_adj_logs("113001")
        self.assertEqual(len(df), 1)

    def test_expired_cache_refetched(self):
        path = self._write_adj("113001")
        old = time.time() - 30 * 86400
        os.utime(path, (old, old))
        fresh = pd.DataFrame({"新转股价生效日期": ["2026-06-20"],
                              "下修前转股价": [9.0], "下修后转股价": [7.0]})
        with mock.patch.object(double_low.ak, "bond_cb_adj_logs_jsl",
                               return_value=fresh):
            df = double_low.fetch_adj_logs("113001")
        self.assertIn("2026-06-20", set(df["eff_date"].astype(str)))


if __name__ == "__main__":
    unittest.main()
