"""绩效指标的单元测试。

锁定 _by_year 的跨年基准：某年的收益要以上一年最后一个净值为基数，
否则每年第一个交易日的收益会被静默丢掉（旧实现用 g.iloc[0] 做基数，
一年丢一天，长样本累计偏差可观）。
"""
from __future__ import annotations

import unittest

import pandas as pd

from src.backtest.metrics import _by_year


class TestByYear(unittest.TestCase):
    def test_year_return_uses_prior_year_end_as_base(self):
        idx = pd.to_datetime(["2023-12-28", "2023-12-29", "2024-01-02", "2024-12-30"])
        nav = pd.Series([1.0, 1.1, 1.21, 1.21], index=idx)
        out = _by_year(nav)
        # 2023：年内 1.0 → 1.1 = +10%
        self.assertAlmostEqual(out[2023], 10.0, places=2)
        # 2024：以 2023 年末 1.1 为基数，1.1 → 1.21 = +10%
        # （旧实现用 2024 年首日 1.21 做基数，会错报 0%）
        self.assertAlmostEqual(out[2024], 10.0, places=2)

    def test_first_year_uses_own_first_value(self):
        idx = pd.to_datetime(["2023-06-01", "2023-12-29"])
        nav = pd.Series([1.0, 1.2], index=idx)
        out = _by_year(nav)
        self.assertAlmostEqual(out[2023], 20.0, places=2)


if __name__ == "__main__":
    unittest.main()
