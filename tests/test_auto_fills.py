"""auto_fills 自动成交记录器的单元测试。

锁定契约（把执行证据期的手工记录自动化，口径必须诚实）：
  - _mode_for_time：09:30~10:15 窗口内用实时盘口（SPOT），当日窗口后用今开（OPEN，
    与引擎 t+1 开盘成交同口径），开盘前不记（None）。
  - _executable：只执行 signal_date < today 的待成交单（t+1 纪律，信号当日不执行）。
  - _pick_price：SPOT 模式买单取卖一、卖单取买一（真实跨价差），盘口缺失退回最新价；
    OPEN 模式取今开。取不到正价格返回 None。
  - _build_fills：产出 TRADE_COLUMNS 全列、status=FILLED、actual_amount=planned_amount、
    notes 带来源标签与 ticktime；无可用报价的券跳过并单独报告，不硬造价格。
  - commit_fills 接受 DataFrame 直接并入台账（供 auto_fills 免落地中转文件）。
"""
from __future__ import annotations

import datetime as dt
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.paper_trading import auto_fills
from src.paper_trading.generate_signals import TRADE_COLUMNS


def _pending(rows):
    full = []
    for r in rows:
        base = {c: "" for c in TRADE_COLUMNS}
        base.update({"status": "PLANNED"})
        base.update(r)
        full.append(base)
    return pd.DataFrame(full, columns=TRADE_COLUMNS)


class TestModeForTime(unittest.TestCase):
    def test_spot_within_window(self):
        self.assertEqual(auto_fills._mode_for_time(dt.time(9, 35)), "SPOT")

    def test_open_after_window(self):
        self.assertEqual(auto_fills._mode_for_time(dt.time(16, 1)), "OPEN")

    def test_none_before_open(self):
        self.assertIsNone(auto_fills._mode_for_time(dt.time(9, 0)))


class TestExecutable(unittest.TestCase):
    def test_only_orders_before_today(self):
        pending = _pending([
            {"order_id": "a", "signal_date": "2026-07-03", "bond_code": "110075", "action": "BUY"},
            {"order_id": "b", "signal_date": "2026-07-06", "bond_code": "113050", "action": "BUY"},
        ])
        out = auto_fills._executable(pending, dt.date(2026, 7, 6))
        # 07-03 信号今天(07-06)可执行；今天刚出的 07-06 信号要等明天（t+1 纪律）
        self.assertEqual(set(out["order_id"]), {"a"})


class TestPickPrice(unittest.TestCase):
    def test_spot_buy_uses_ask(self):
        q = {"buy": 112.199, "sell": 112.200, "trade": 112.150, "open": 111.996}
        price, src = auto_fills._pick_price("BUY", q, "SPOT")
        self.assertAlmostEqual(price, 112.200)
        self.assertEqual(src, "ask")

    def test_spot_sell_uses_bid(self):
        q = {"buy": 112.199, "sell": 112.200, "trade": 112.150, "open": 111.996}
        price, src = auto_fills._pick_price("SELL", q, "SPOT")
        self.assertAlmostEqual(price, 112.199)
        self.assertEqual(src, "bid")

    def test_spot_falls_back_to_last_when_book_empty(self):
        q = {"buy": 0.0, "sell": "", "trade": 112.150, "open": 111.996}
        price, src = auto_fills._pick_price("BUY", q, "SPOT")
        self.assertAlmostEqual(price, 112.150)
        self.assertEqual(src, "last")

    def test_open_mode_uses_open(self):
        q = {"buy": 112.199, "sell": 112.200, "trade": 112.150, "open": 111.996}
        price, src = auto_fills._pick_price("BUY", q, "OPEN")
        self.assertAlmostEqual(price, 111.996)
        self.assertEqual(src, "open")

    def test_no_usable_price_returns_none(self):
        q = {"buy": "", "sell": "", "trade": 0.0, "open": ""}
        price, _src = auto_fills._pick_price("BUY", q, "SPOT")
        self.assertIsNone(price)


class TestBuildFills(unittest.TestCase):
    def test_builds_filled_rows_and_reports_missing(self):
        pending = _pending([
            {"order_id": "a", "signal_date": "2026-07-03", "strategy": "dl_dv_blend",
             "bond_code": "110075", "action": "BUY",
             "planned_price": 112.0, "planned_amount": 2500.0},
            {"order_id": "b", "signal_date": "2026-07-03", "strategy": "dl_dv_blend",
             "bond_code": "999999", "action": "BUY",
             "planned_price": 100.0, "planned_amount": 2500.0},
        ])
        quotes = {"110075": {"buy": 112.1, "sell": 112.2, "trade": 112.15,
                             "open": 111.996, "ticktime": "09:35:03"}}
        fills, missing = auto_fills._build_fills(
            pending, quotes, mode="SPOT", today=dt.date(2026, 7, 6))
        self.assertEqual(list(fills.columns), TRADE_COLUMNS)
        self.assertEqual(len(fills), 1)
        row = fills.iloc[0]
        self.assertEqual(row["order_id"], "a")
        self.assertAlmostEqual(float(row["actual_price"]), 112.2)
        self.assertAlmostEqual(float(row["actual_amount"]), 2500.0)
        self.assertEqual(row["status"], "FILLED")
        self.assertEqual(row["execution_date"], "2026-07-06")
        self.assertIn("AUTO_SPOT", str(row["notes"]))
        self.assertIn("09:35:03", str(row["notes"]))
        self.assertEqual(missing, ["999999"])


    def test_skips_rows_without_planned_price(self):
        pending = _pending([
            {"order_id": "a", "signal_date": "2026-07-03", "strategy": "baseline_buffer",
             "bond_code": "113644", "action": "SELL", "planned_price": "",
             "planned_amount": 5000.0},
        ])
        quotes = {"113644": {"buy": 147.2, "sell": 147.3, "trade": 147.25,
                             "open": 147.1, "ticktime": "09:35:03"}}
        fills, missing = auto_fills._build_fills(
            pending, quotes, mode="SPOT", today=dt.date(2026, 7, 7))
        self.assertTrue(fills.empty)
        self.assertEqual(missing, ["113644"])
class TestQuoteFreshnessGuard(unittest.TestCase):
    """SPOT 模式盘口新鲜度护栏：陈旧残留快照不能当今日成交价（护新旧两条线）。"""

    def test_fresh_quote_passes(self):
        # 09:35 跑，ticktime 在 [09:25, now] 内，正常今日行情
        q = {"buy": 112.1, "sell": 112.2, "trade": 112.15, "ticktime": "09:33:10"}
        self.assertFalse(auto_fills._quote_is_stale(q, "SPOT", dt.time(9, 35)))

    def test_future_ticktime_is_stale(self):
        # ticktime 晚于运行时刻：今天不可能有未来成交，是昨日残留（如定向债 14:45 快照）
        q = {"buy": 0.0, "sell": 0.0, "trade": 100.0, "ticktime": "14:45:24"}
        self.assertTrue(auto_fills._quote_is_stale(q, "SPOT", dt.time(9, 35)))

    def test_before_auction_ticktime_is_stale(self):
        # ticktime 早于 09:25 集合竞价出价：今天没参与开盘，停牌/无成交（如广汇 09:00 昨收）
        q = {"buy": 0.0, "sell": 0.0, "trade": 44.267, "ticktime": "09:00:00"}
        self.assertTrue(auto_fills._quote_is_stale(q, "SPOT", dt.time(9, 35)))

    def test_open_mode_never_stale(self):
        # OPEN 补跑用今开、时刻本就晚，ticktime 判据不适用，一律放行
        q = {"open": 111.9, "ticktime": "14:45:24"}
        self.assertFalse(auto_fills._quote_is_stale(q, "OPEN", dt.time(16, 5)))

    def test_unparsable_ticktime_is_stale(self):
        # 时间戳缺失时无法证明是今日盘口，SPOT 模式拒绝，避免昨收残留入账
        q = {"buy": 112.1, "sell": 112.2, "trade": 112.15, "ticktime": ""}
        self.assertTrue(auto_fills._quote_is_stale(q, "SPOT", dt.time(9, 35)))

    def test_filter_splits_fresh_and_stale(self):
        quotes = {
            "110075": {"buy": 112.1, "sell": 112.2, "trade": 112.15, "ticktime": "09:33:10"},
            "110072": {"buy": 0.0, "sell": 0.0, "trade": 44.267, "ticktime": "09:00:00"},
            "810011": {"buy": 0.0, "sell": 0.0, "trade": 100.0, "ticktime": "14:45:24"},
        }
        fresh, stale = auto_fills._filter_fresh_quotes(quotes, "SPOT", dt.time(9, 35))
        self.assertEqual(set(fresh), {"110075"})
        self.assertEqual(set(stale), {"110072", "810011"})


class TestFetchQuotes(unittest.TestCase):
    def test_transient_network_failure_retries(self):
        frame = pd.DataFrame([{
            "code": "110075", "buy": 112.1, "sell": 112.2,
            "trade": 112.15, "open": 111.9, "volume": 10_000,
            "ticktime": "09:35:03",
        }])
        calls = 0

        def fetcher():
            nonlocal calls
            calls += 1
            if calls == 1:
                raise RuntimeError("Response ended prematurely")
            return frame

        from unittest.mock import patch
        with patch("src.data.daily.time.sleep"):
            quotes = auto_fills._fetch_quotes(fetcher=fetcher)

        self.assertEqual(calls, 2)
        self.assertAlmostEqual(float(quotes["110075"]["sell"]), 112.2)


class TestCommitFillsDataFrame(unittest.TestCase):
    def test_commit_accepts_dataframe(self):
        from src.paper_trading import prepare_fills

        with tempfile.TemporaryDirectory() as td:
            trades = Path(td) / "trades.csv"
            pd.DataFrame(columns=TRADE_COLUMNS).to_csv(trades, index=False, encoding="utf-8-sig")
            staging = _pending([
                {"order_id": "a", "signal_date": "2026-07-03", "strategy": "dl_dv_blend",
                 "bond_code": "110075", "action": "BUY", "planned_price": 112.0,
                 "actual_price": 112.2, "actual_amount": 2500.0, "status": "FILLED"},
            ])
            n = prepare_fills.commit_fills(staging, trades_path=trades)
            after = pd.read_csv(trades, dtype={"order_id": str})
        self.assertEqual(n, 1)
        self.assertEqual(set(after["order_id"]), {"a"})


if __name__ == "__main__":
    unittest.main()
