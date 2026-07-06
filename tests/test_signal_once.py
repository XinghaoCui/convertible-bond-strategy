"""信号日只生成一次的守门测试。

契约：同一 (信号日, 策略) 的 orders.csv 已存在时，generate_signals 跳过重新生成
（regenerate=True 可强制）。背景：2026-07-06 实测发现，价值字段日内刷新会让同一
信号日重跑时重新排序、生成第二版订单，订单号与已记账成交撞车，滑点记录出现静默
缺口。纪律与引擎一致：一个信号日只调仓一次。
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.paper_trading.generate_signals import _should_skip_existing


class TestSignalOnce(unittest.TestCase):
    def test_skip_when_orders_exist(self):
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            (out_dir / "orders.csv").write_text("order_id\n", encoding="utf-8")
            self.assertTrue(_should_skip_existing(out_dir, regenerate=False))

    def test_no_skip_when_absent(self):
        with tempfile.TemporaryDirectory() as td:
            self.assertFalse(_should_skip_existing(Path(td), regenerate=False))

    def test_regenerate_forces(self):
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td)
            (out_dir / "orders.csv").write_text("order_id\n", encoding="utf-8")
            self.assertFalse(_should_skip_existing(out_dir, regenerate=True))


if __name__ == "__main__":
    unittest.main()
