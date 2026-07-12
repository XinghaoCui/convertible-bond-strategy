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
from unittest import mock

import pandas as pd

from src.paper_trading.generate_signals import _repair_realistic_orders, _should_skip_existing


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

    def test_missing_realistic_sidecar_is_rebuilt_from_frozen_legacy_orders(self):
        from src.paper_trading import realistic_account

        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "2026-07-09" / "s"
            out_dir.mkdir(parents=True)
            pd.DataFrame([{
                "signal_date": "2026-07-09", "bond_code": "110001", "bond_name": "A",
                "target_weight": 0.5, "planned_price": 100.0,
                "order_id": "2026-07-09_s_110001_redeem_ab12cd34",
            }]).to_csv(out_dir / "orders.csv", index=False)
            pd.DataFrame([{"bond_code": "110001"}]).to_csv(
                out_dir / "redemption_alerts.csv", index=False,
            )
            staged = pd.DataFrame(columns=realistic_account.PENDING_COLUMNS)

            with (mock.patch.object(realistic_account, "is_initialized", return_value=True),
                  mock.patch.object(realistic_account, "stage_orders", return_value=staged) as stage):
                _repair_realistic_orders(out_dir, "s")

            self.assertTrue((out_dir / "orders_realistic.csv").exists())
            args = stage.call_args.args
            self.assertEqual(args[0:2], ("s", "2026-07-09"))
            self.assertEqual(float(args[2]["110001"]), 0.5)
            self.assertEqual(stage.call_args.kwargs["order_revision"], "redeem_ab12cd34")
            self.assertEqual(stage.call_args.kwargs["risk_codes"], {"110001"})


if __name__ == "__main__":
    unittest.main()
