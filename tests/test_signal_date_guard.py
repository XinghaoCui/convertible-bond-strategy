"""信号日横截面覆盖度护栏的单元测试。

回归锁定：个别新券或滞后券会让某交易日只有极少数券有数据（例如新券上市
头几天独占面板）。直接选这种稀疏日当信号日会清掉整组持仓换成一两只券，
产生假信号。护栏要求信号日的有效券数不低于近期常态的 60%，否则回退到最近
一个覆盖完整的交易日。
"""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.paper_trading.generate_signals import (
    _choose_date,
    _choose_weekly_date,
    _is_weekly_signal_day,
    _rp_three_signal_date,
)


def _make_panels():
    """造一个面板：前 10 天 300 只券，最后 3 天只有 1 只新券有数据。"""
    dates = pd.bdate_range("2026-06-01", periods=13)
    bonds = [f"1230{i:02d}" for i in range(300)]
    score = pd.DataFrame(index=dates, columns=bonds, dtype=float)
    close = pd.DataFrame(index=dates, columns=bonds, dtype=float)
    # 前 10 天全市场有数据
    score.iloc[:10, :] = 100.0
    close.iloc[:10, :] = 110.0
    # 最后 3 天只有第 1 只券（模拟独占面板的新券）
    score.iloc[10:, 0] = 358.0
    close.iloc[10:, 0] = 203.0
    return score, close, dates


class TestSignalDateGuard(unittest.TestCase):
    def test_sparse_new_bond_day_skipped(self):
        score, close, dates = _make_panels()
        chosen = _choose_date(score, close, None)
        # 应回退到最后一个全市场完整日（第 10 个交易日，index 9），而不是稀疏的末日
        self.assertEqual(chosen, dates[9])

    def test_explicit_date_overrides_guard(self):
        score, close, dates = _make_panels()
        target = dates[12].strftime("%Y-%m-%d")
        chosen = _choose_date(score, close, target)
        # 显式指定日期时不应用护栏，按用户指定返回
        self.assertEqual(chosen, dates[12])

    def test_persistent_sparse_tail_still_skipped(self):
        # 稀疏期一旦拖长（超过近期窗口一半），旧的 tail(20) 中位数会被稀疏日
        # 自身拉低到稀疏水平，护栏失效。护栏基线必须只由"正常日"构成。
        dates = pd.bdate_range("2026-05-01", periods=32)
        bonds = [f"1230{i:02d}" for i in range(300)]
        score = pd.DataFrame(index=dates, columns=bonds, dtype=float)
        close = pd.DataFrame(index=dates, columns=bonds, dtype=float)
        score.iloc[:20, :] = 100.0
        close.iloc[:20, :] = 110.0
        # 后 12 天只有 1 只券有数据（字段/数据源持续塌缩）
        score.iloc[20:, 0] = 358.0
        close.iloc[20:, 0] = 203.0
        chosen = _choose_date(score, close, None)
        self.assertEqual(chosen, dates[19])

    def test_full_coverage_picks_latest(self):
        dates = pd.bdate_range("2026-06-01", periods=5)
        bonds = [f"1230{i:02d}" for i in range(50)]
        score = pd.DataFrame(100.0, index=dates, columns=bonds)
        close = pd.DataFrame(110.0, index=dates, columns=bonds)
        chosen = _choose_date(score, close, None)
        # 覆盖一直完整时，正常选最后一个交易日
        self.assertEqual(chosen, dates[-1])


class TestRpThreeSignalDateGuard(unittest.TestCase):
    def test_persistent_sparse_premium_tail_falls_back(self):
        # premium 字段塌缩期超过窗口一半时，旧的 tail(40) 中位数基线会被稀疏日
        # 拉低到稀疏水平、护栏失效。基线必须只由正常日构成。
        dates = pd.bdate_range("2026-04-01", periods=40)
        bonds = [f"1230{i:02d}" for i in range(300)]
        prem = pd.DataFrame(index=dates, columns=bonds, dtype=float)
        prem.iloc[:15, :] = 20.0          # 前 15 天全市场有 premium
        prem.iloc[15:, 0] = 30.0          # 后 25 天只剩 1 只新券有值（字段塌缩）
        chosen = _rp_three_signal_date(prem, prefer=dates[-1])
        self.assertEqual(chosen, dates[14])

    def test_full_coverage_returns_prefer(self):
        dates = pd.bdate_range("2026-04-01", periods=10)
        bonds = [f"1230{i:02d}" for i in range(50)]
        prem = pd.DataFrame(20.0, index=dates, columns=bonds)
        chosen = _rp_three_signal_date(prem, prefer=dates[-1])
        self.assertEqual(chosen, dates[-1])


class TestWeeklySignalDate(unittest.TestCase):
    def test_regular_thursday_is_not_signal_day_but_friday_is(self):
        calendar = list(pd.bdate_range("2026-07-06", "2026-07-13"))
        self.assertFalse(_is_weekly_signal_day(pd.Timestamp("2026-07-09"), calendar))
        self.assertTrue(_is_weekly_signal_day(pd.Timestamp("2026-07-10"), calendar))

    def test_holiday_shortened_thursday_is_signal_day(self):
        calendar = list(pd.to_datetime([
            "2026-07-06", "2026-07-07", "2026-07-08", "2026-07-09", "2026-07-13",
        ]))
        self.assertTrue(_is_weekly_signal_day(pd.Timestamp("2026-07-09"), calendar))

    def test_non_week_end_latest_data_rolls_back_to_previous_friday(self):
        dates = pd.bdate_range("2026-06-29", "2026-07-09")
        score = pd.DataFrame(100.0, index=dates, columns=["A", "B"])
        close = pd.DataFrame(110.0, index=dates, columns=["A", "B"])
        calendar = list(pd.bdate_range("2026-06-29", "2026-07-13"))
        chosen = _choose_weekly_date(score, close, None, trade_dates=calendar)
        self.assertEqual(chosen, pd.Timestamp("2026-07-03"))

    def test_friday_latest_data_is_used(self):
        dates = pd.bdate_range("2026-06-29", "2026-07-10")
        score = pd.DataFrame(100.0, index=dates, columns=["A", "B"])
        close = pd.DataFrame(110.0, index=dates, columns=["A", "B"])
        calendar = list(pd.bdate_range("2026-06-29", "2026-07-13"))
        chosen = _choose_weekly_date(score, close, None, trade_dates=calendar)
        self.assertEqual(chosen, pd.Timestamp("2026-07-10"))


if __name__ == "__main__":
    unittest.main()
