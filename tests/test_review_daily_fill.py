"""日终复盘成交比例 _fill_ratio 的单元测试。

锁定契约：
  - FILLED 缺 actual_amount：纸面口径按计划全额成交（fill_ratio=1.0）
  - PARTIAL 缺 actual_amount：矛盾数据，按未成交处理（0.0）并提醒补录，
    绝不能当全额成交（那会把部分成交伪装成到位、污染持仓）
  - PARTIAL 带 actual_amount：按 actual/planned 截断到 [0,1]
"""
from __future__ import annotations

import unittest

import pandas as pd

from src.paper_trading.review_daily import _fill_ratio


class TestFillRatio(unittest.TestCase):
    def test_filled_without_actual_assumes_full_fill(self):
        row = pd.Series({"order_id": "x", "status": "FILLED",
                         "planned_amount": 5000.0, "actual_amount": ""})
        self.assertAlmostEqual(_fill_ratio(row), 1.0)

    def test_partial_without_actual_treated_as_unfilled(self):
        row = pd.Series({"order_id": "x", "status": "PARTIAL",
                         "planned_amount": 5000.0, "actual_amount": ""})
        self.assertAlmostEqual(_fill_ratio(row), 0.0)

    def test_partial_with_actual_uses_ratio(self):
        row = pd.Series({"order_id": "x", "status": "PARTIAL",
                         "planned_amount": 5000.0, "actual_amount": 2000.0})
        self.assertAlmostEqual(_fill_ratio(row), 0.4)

    def test_ratio_capped_at_one(self):
        row = pd.Series({"order_id": "x", "status": "FILLED",
                         "planned_amount": 5000.0, "actual_amount": 9000.0})
        self.assertAlmostEqual(_fill_ratio(row), 1.0)


class TestPositionsAfterHold(unittest.TestCase):
    def test_hold_keeps_current_weight(self):
        # HOLD 的语义是"不交易"，复盘后权重应保持 current_weight，
        # 不能悄悄改成 target_weight（那是把没发生的交易当成发生了）
        from src.paper_trading.review_daily import _positions_after

        review = pd.DataFrame([{
            "strategy": "baseline_buffer", "bond_code": "113001",
            "current_weight": 0.050, "target_weight": 0.0515,
            "status": "HOLD", "planned_price": 110.0, "actual_price": float("nan"),
        }])
        out = _positions_after(pd.DataFrame(), review)
        self.assertAlmostEqual(float(out.iloc[0]["current_weight"]), 0.050, places=6)


class TestSavePositionsAtomic(unittest.TestCase):
    def test_other_strategy_rows_survive(self):
        # 覆盖式写入必须保留其他策略的持仓行，且写入走临时文件原子替换
        import tempfile
        from pathlib import Path

        from src.paper_trading import review_daily

        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "positions.csv"
            pd.DataFrame([
                {"strategy": "baseline_buffer", "bond_code": "113001",
                 "current_weight": 0.05, "target_weight": 0.05, "shares": "",
                 "last_price": 110.0, "updated_at": "2026-07-01"},
                {"strategy": "rp_three", "bond_code": "123001",
                 "current_weight": 0.02, "target_weight": 0.02, "shares": "",
                 "last_price": 105.0, "updated_at": "2026-07-01"},
            ]).to_csv(path, index=False, encoding="utf-8-sig")
            old = review_daily.POSITIONS_PATH
            review_daily.POSITIONS_PATH = path
            try:
                new_rows = pd.DataFrame([
                    {"strategy": "baseline_buffer", "bond_code": "113002",
                     "current_weight": 0.06, "target_weight": 0.06, "shares": "",
                     "last_price": 108.0, "updated_at": "2026-07-03"},
                ])
                review_daily._save_positions("baseline_buffer", new_rows)
                after = pd.read_csv(path, dtype={"bond_code": str})
                leftovers = list(Path(td).glob("*.tmp"))
            finally:
                review_daily.POSITIONS_PATH = old
        self.assertIn("rp_three", set(after["strategy"]))
        self.assertNotIn("113001", set(after["bond_code"]))
        self.assertIn("113002", set(after["bond_code"]))
        # 名副其实地锁"原子替换"：写完不许留 .tmp 半截文件
        self.assertFalse(leftovers, "原子写完成后不应残留 .tmp 文件")


if __name__ == "__main__":
    unittest.main()
