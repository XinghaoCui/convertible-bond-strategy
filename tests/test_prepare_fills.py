"""prepare_fills 成交待填工具的单元测试。

锁定契约（降低真实成交记录的填写门槛）：
  - gather_pending：把各策略最新 trades_template.csv 的待成交行汇成一张待填表，
    剔除 trades.csv 里已记录的 order_id，actual 列留空、status=PLANNED。
  - commit_fills：只把用户填了实际成交价（或标了未成交状态）的行并进 trades.csv，
    按 order_id 去重替换、走临时文件原子替换，不残留 .tmp。
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.paper_trading import prepare_fills
from src.paper_trading.generate_signals import TRADE_COLUMNS


def _write_template(paper_dir: Path, date: str, strategy: str, rows: list[dict]) -> Path:
    """按 generate_signals._trade_template 的口径写一份 trades_template.csv。"""
    out_dir = paper_dir / date / strategy
    out_dir.mkdir(parents=True, exist_ok=True)
    full = []
    for r in rows:
        base = {c: "" for c in TRADE_COLUMNS}
        base.update({
            "signal_date": date,
            "strategy": strategy,
            "status": "PLANNED",
        })
        base.update(r)
        full.append(base)
    df = pd.DataFrame(full, columns=TRADE_COLUMNS)
    path = out_dir / "trades_template.csv"
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return path


def _write_trades(trades_path: Path, rows: list[dict]) -> None:
    full = []
    for r in rows:
        base = {c: "" for c in TRADE_COLUMNS}
        base.update(r)
        full.append(base)
    pd.DataFrame(full, columns=TRADE_COLUMNS).to_csv(trades_path, index=False, encoding="utf-8-sig")


class TestGatherPending(unittest.TestCase):
    def test_gathers_actionable_rows_blank_actuals(self):
        with tempfile.TemporaryDirectory() as td:
            paper = Path(td) / "paper"
            trades = paper / "trades.csv"
            paper.mkdir(parents=True)
            _write_trades(trades, [])
            _write_template(paper, "2026-07-03", "baseline_buffer", [
                {"order_id": "2026-07-03_baseline_buffer_113001", "bond_code": "113001",
                 "action": "BUY", "planned_price": 118.0, "planned_amount": 5000.0},
                {"order_id": "2026-07-03_baseline_buffer_123002", "bond_code": "123002",
                 "action": "SELL", "planned_price": 130.0, "planned_amount": 5000.0},
            ])
            out = prepare_fills.gather_pending(paper_dir=paper, trades_path=trades)
        self.assertEqual(len(out), 2)
        self.assertEqual(list(out.columns), TRADE_COLUMNS)
        # 计划价保留、实际价留空、状态 PLANNED
        self.assertEqual(set(out["order_id"]),
                         {"2026-07-03_baseline_buffer_113001", "2026-07-03_baseline_buffer_123002"})
        self.assertTrue((out["actual_price"].astype(str).str.strip() == "").all())
        self.assertTrue((out["status"].astype(str).str.upper() == "PLANNED").all())
        self.assertEqual(float(out.iloc[0]["planned_price"]), 118.0)

    def test_excludes_already_logged_order_ids(self):
        with tempfile.TemporaryDirectory() as td:
            paper = Path(td) / "paper"
            trades = paper / "trades.csv"
            paper.mkdir(parents=True)
            _write_trades(trades, [
                {"order_id": "2026-07-03_baseline_buffer_113001", "strategy": "baseline_buffer",
                 "signal_date": "2026-07-03", "bond_code": "113001", "action": "BUY",
                 "actual_price": 118.5, "status": "FILLED"},
            ])
            _write_template(paper, "2026-07-03", "baseline_buffer", [
                {"order_id": "2026-07-03_baseline_buffer_113001", "bond_code": "113001",
                 "action": "BUY", "planned_price": 118.0, "planned_amount": 5000.0},
                {"order_id": "2026-07-03_baseline_buffer_123002", "bond_code": "123002",
                 "action": "BUY", "planned_price": 130.0, "planned_amount": 5000.0},
            ])
            out = prepare_fills.gather_pending(paper_dir=paper, trades_path=trades)
        # 已记录的 113001 不再出现，只剩未记录的 123002
        self.assertEqual(set(out["order_id"]), {"2026-07-03_baseline_buffer_123002"})

    def test_picks_latest_date_per_strategy(self):
        with tempfile.TemporaryDirectory() as td:
            paper = Path(td) / "paper"
            trades = paper / "trades.csv"
            paper.mkdir(parents=True)
            _write_trades(trades, [])
            _write_template(paper, "2026-06-24", "baseline_buffer", [
                {"order_id": "2026-06-24_baseline_buffer_113001", "bond_code": "113001",
                 "action": "BUY", "planned_price": 100.0, "planned_amount": 5000.0},
            ])
            _write_template(paper, "2026-07-03", "baseline_buffer", [
                {"order_id": "2026-07-03_baseline_buffer_113009", "bond_code": "113009",
                 "action": "BUY", "planned_price": 120.0, "planned_amount": 5000.0},
            ])
            out = prepare_fills.gather_pending(paper_dir=paper, trades_path=trades)
        # 只取最新信号日 2026-07-03 的待填行，不把旧日期的历史订单翻出来
        self.assertEqual(set(out["order_id"]), {"2026-07-03_baseline_buffer_113009"})

    def test_default_scopes_to_tracked_strategies(self):
        # 缺省只汇总当前跟踪的规范策略集，不把已退休（dl_rp_blend）或观察版
        # （layered_ma60）等历史上写过模板的策略翻出来污染待填表
        with tempfile.TemporaryDirectory() as td:
            paper = Path(td) / "paper"
            trades = paper / "trades.csv"
            paper.mkdir(parents=True)
            _write_trades(trades, [])
            _write_template(paper, "2026-07-03", "dl_dv_blend", [
                {"order_id": "2026-07-03_dl_dv_blend_127001", "bond_code": "127001",
                 "action": "BUY", "planned_price": 105.0, "planned_amount": 2500.0},
            ])
            _write_template(paper, "2026-07-03", "dl_rp_blend", [
                {"order_id": "2026-07-03_dl_rp_blend_128001", "bond_code": "128001",
                 "action": "BUY", "planned_price": 112.0, "planned_amount": 2500.0},
            ])
            out = prepare_fills.gather_pending(paper_dir=paper, trades_path=trades)
        self.assertEqual(set(out["strategy"]), {"dl_dv_blend"})

    def test_multiple_strategies_combined(self):
        with tempfile.TemporaryDirectory() as td:
            paper = Path(td) / "paper"
            trades = paper / "trades.csv"
            paper.mkdir(parents=True)
            _write_trades(trades, [])
            _write_template(paper, "2026-07-03", "baseline_buffer", [
                {"order_id": "2026-07-03_baseline_buffer_113001", "bond_code": "113001",
                 "action": "BUY", "planned_price": 118.0, "planned_amount": 5000.0},
            ])
            _write_template(paper, "2026-07-03", "dl_dv_blend", [
                {"order_id": "2026-07-03_dl_dv_blend_127001", "bond_code": "127001",
                 "action": "BUY", "planned_price": 105.0, "planned_amount": 2500.0},
            ])
            out = prepare_fills.gather_pending(paper_dir=paper, trades_path=trades)
        self.assertEqual(set(out["strategy"]), {"baseline_buffer", "dl_dv_blend"})
        self.assertEqual(len(out), 2)


class TestCommitFills(unittest.TestCase):
    def test_commits_only_filled_rows(self):
        with tempfile.TemporaryDirectory() as td:
            paper = Path(td) / "paper"
            paper.mkdir(parents=True)
            trades = paper / "trades.csv"
            _write_trades(trades, [])
            staging = paper / "fills_todo.csv"
            _write_trades(staging, [
                {"order_id": "o1", "strategy": "baseline_buffer", "signal_date": "2026-07-03",
                 "bond_code": "113001", "action": "BUY", "planned_price": 118.0,
                 "actual_price": 118.6, "status": "FILLED"},
                {"order_id": "o2", "strategy": "baseline_buffer", "signal_date": "2026-07-03",
                 "bond_code": "123002", "action": "BUY", "planned_price": 130.0,
                 "actual_price": "", "status": "PLANNED"},
            ])
            n = prepare_fills.commit_fills(staging, trades_path=trades)
            after = pd.read_csv(trades, dtype={"order_id": str, "bond_code": str})
        self.assertEqual(n, 1)
        self.assertEqual(set(after["order_id"]), {"o1"})

    def test_replaces_existing_order_id_no_duplicate(self):
        with tempfile.TemporaryDirectory() as td:
            paper = Path(td) / "paper"
            paper.mkdir(parents=True)
            trades = paper / "trades.csv"
            _write_trades(trades, [
                {"order_id": "o1", "strategy": "baseline_buffer", "signal_date": "2026-07-03",
                 "bond_code": "113001", "action": "BUY", "planned_price": 118.0,
                 "actual_price": 118.1, "status": "FILLED"},
            ])
            staging = paper / "fills_todo.csv"
            _write_trades(staging, [
                {"order_id": "o1", "strategy": "baseline_buffer", "signal_date": "2026-07-03",
                 "bond_code": "113001", "action": "BUY", "planned_price": 118.0,
                 "actual_price": 119.9, "status": "FILLED"},
            ])
            prepare_fills.commit_fills(staging, trades_path=trades)
            after = pd.read_csv(trades, dtype={"order_id": str, "bond_code": str})
        # 同一 order_id 不产生重复行，且被新成交价替换
        self.assertEqual(list(after["order_id"]).count("o1"), 1)
        self.assertAlmostEqual(float(after.iloc[0]["actual_price"]), 119.9)

    def test_commits_skipped_status_without_price(self):
        with tempfile.TemporaryDirectory() as td:
            paper = Path(td) / "paper"
            paper.mkdir(parents=True)
            trades = paper / "trades.csv"
            _write_trades(trades, [])
            staging = paper / "fills_todo.csv"
            _write_trades(staging, [
                {"order_id": "o3", "strategy": "rp_three", "signal_date": "2026-07-03",
                 "bond_code": "128001", "action": "BUY", "planned_price": 112.0,
                 "actual_price": "", "status": "SKIPPED", "reason": "涨停买不进"},
            ])
            n = prepare_fills.commit_fills(staging, trades_path=trades)
            after = pd.read_csv(trades, dtype={"order_id": str, "bond_code": str})
        # 未成交但已定性（SKIPPED）的行也要进台账，记录未成交原因
        self.assertEqual(n, 1)
        self.assertEqual(set(after["order_id"]), {"o3"})

    def test_commit_atomic_no_tmp_residue(self):
        with tempfile.TemporaryDirectory() as td:
            paper = Path(td) / "paper"
            paper.mkdir(parents=True)
            trades = paper / "trades.csv"
            _write_trades(trades, [])
            staging = paper / "fills_todo.csv"
            _write_trades(staging, [
                {"order_id": "o1", "strategy": "baseline_buffer", "signal_date": "2026-07-03",
                 "bond_code": "113001", "action": "BUY", "planned_price": 118.0,
                 "actual_price": 118.6, "status": "FILLED"},
            ])
            prepare_fills.commit_fills(staging, trades_path=trades)
            leftovers = list(paper.glob("*.tmp"))
        self.assertFalse(leftovers, "原子写完成后不应残留 .tmp 文件")


if __name__ == "__main__":
    unittest.main()
