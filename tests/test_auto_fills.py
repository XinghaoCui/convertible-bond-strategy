"""auto_fills 自动成交记录器的单元测试。

锁定契约（把执行证据期的手工记录自动化，口径必须诚实）：
  - _mode_for_time：09:30~10:15 窗口内用实时盘口（SPOT），窗口外不倒填今开，
    开盘前不记（None）。
  - _executable：只执行 signal_date < today 的待成交单（t+1 纪律，信号当日不执行）。
  - _pick_price：SPOT 模式买单取卖一、卖单取买一（真实跨价差），盘口缺失不成交；
    自动链路不再使用 OPEN 倒填。盘口交叉或取不到正价格返回 None。
  - _build_fills：产出 TRADE_COLUMNS 全列、status=FILLED、actual_amount=planned_amount、
    notes 带来源标签与 ticktime；无可用报价的券跳过并单独报告，不硬造价格。
  - commit_fills 接受 DataFrame 直接并入台账（供 auto_fills 免落地中转文件）。
"""
from __future__ import annotations

import datetime as dt
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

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

    def test_after_window_defers_instead_of_backfilling_open(self):
        self.assertIsNone(auto_fills._mode_for_time(dt.time(16, 1)))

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

    def test_spot_does_not_fall_back_to_last_when_book_empty(self):
        q = {"buy": 0.0, "sell": "", "trade": 112.150, "open": 111.996}
        price, src = auto_fills._pick_price("BUY", q, "SPOT")
        self.assertIsNone(price)
        self.assertEqual(src, "none")

    def test_spot_rejects_crossed_book(self):
        q = {"buy": 112.3, "sell": 112.2, "trade": 112.15, "open": 111.996}
        price, src = auto_fills._pick_price("BUY", q, "SPOT")
        self.assertIsNone(price)
        self.assertEqual(src, "crossed_book")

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

    def test_quote_older_than_five_minutes_is_stale(self):
        q = {"buy": 112.1, "sell": 112.2, "trade": 112.15, "ticktime": "09:28:00"}
        self.assertTrue(auto_fills._quote_is_stale(q, "SPOT", dt.time(9, 35)))

    def test_future_ticktime_is_stale(self):
        # ticktime 晚于运行时刻：今天不可能有未来成交，是昨日残留（如定向债 14:45 快照）
        q = {"buy": 0.0, "sell": 0.0, "trade": 100.0, "ticktime": "14:45:24"}
        self.assertTrue(auto_fills._quote_is_stale(q, "SPOT", dt.time(9, 35)))

    def test_before_auction_ticktime_is_stale(self):
        # ticktime 早于 09:25 集合竞价出价：今天没参与开盘，停牌/无成交（如广汇 09:00 昨收）
        q = {"buy": 0.0, "sell": 0.0, "trade": 44.267, "ticktime": "09:00:00"}
        self.assertTrue(auto_fills._quote_is_stale(q, "SPOT", dt.time(9, 35)))

    def test_unparsable_ticktime_is_stale(self):
        # 时间戳缺失时无法证明是今日盘口，SPOT 模式拒绝，避免昨收残留入账
        q = {"buy": 112.1, "sell": 112.2, "trade": 112.15, "ticktime": ""}
        self.assertTrue(auto_fills._quote_is_stale(q, "SPOT", dt.time(9, 35)))

    def test_filter_splits_fresh_and_stale(self):
        quotes = {
            "110075": {"buy": 112.1, "sell": 112.2, "trade": 112.15, "ticktime": "09:33:10"},
            "110072": {"buy": 0.0, "sell": 0.0, "trade": 44.267, "ticktime": "09:00:00"},
            "810011": {"buy": 0.0, "sell": 0.0, "trade": 100.0, "ticktime": "14:45:24"},
            "110076": {"buy": 112.1, "sell": 112.2, "trade": 112.15, "ticktime": "09:28:00"},
        }
        fresh, stale = auto_fills._filter_fresh_quotes(quotes, "SPOT", dt.time(9, 35))
        self.assertEqual(set(fresh), {"110075"})
        self.assertEqual(set(stale), {"110072", "810011", "110076"})

    def test_repair_marks_legacy_last_fallback_review_only(self):
        from src.paper_trading import prepare_fills

        with tempfile.TemporaryDirectory() as td:
            trades = Path(td) / "trades.csv"
            row = {c: "" for c in TRADE_COLUMNS}
            row.update({
                "order_id": "a", "signal_date": "2026-07-03",
                "execution_date": "2026-07-06", "strategy": "s",
                "bond_code": "113644", "action": "SELL", "planned_price": 100.0,
                "actual_price": 99.0, "status": "FILLED",
                "notes": "AUTO_SPOT(last@09:34:50)",
            })
            pd.DataFrame([row], columns=TRADE_COLUMNS).to_csv(
                trades, index=False, encoding="utf-8-sig",
            )

            repaired = auto_fills.repair_last_fallback_trades(trades)
            after = pd.read_csv(trades, dtype=str)

        self.assertEqual(repaired, 1)
        self.assertEqual(after.iloc[0]["status"], "REVIEW_ONLY")
        self.assertEqual(after.iloc[0]["reason"], "spot_last_fallback_not_executable")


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

        with patch("src.data.daily.time.sleep"):
            quotes = auto_fills._fetch_quotes(fetcher=fetcher)

        self.assertEqual(calls, 2)
        self.assertAlmostEqual(float(quotes["110075"]["sell"]), 112.2)


class TestExecutionRiskRefresh(unittest.TestCase):
    def test_failed_refresh_turns_cached_no_redeem_allow_back_into_block(self):
        guard = pd.DataFrame([{
            "bond_code": "110001",
            "risk_action": "ALLOW_OFFICIAL_NO_REDEEM",
        }])
        self.assertEqual(auto_fills._execution_blocked_codes(guard, refresh_ok=True), set())
        self.assertEqual(
            auto_fills._execution_blocked_codes(guard, refresh_ok=False), {"110001"},
        )
        effective = auto_fills._guard_with_effective_blocks(guard, {"110001"})
        self.assertEqual(effective.iloc[0]["risk_action"], "EXIT_BLOCK_BUY")

    def test_cninfo_refresh_still_runs_after_jsl_failure(self):
        guard = pd.DataFrame(columns=["bond_code", "risk_action"])
        with (patch("src.data.fetch_cb_list.fetch_and_check",
                    side_effect=RuntimeError("jsl down")),
              patch("src.data.fetch_redemption_announcements.run",
                    return_value=guard) as cninfo):
            with self.assertRaisesRegex(RuntimeError, "JSL"):
                auto_fills._refresh_execution_guard()
        cninfo.assert_called_once_with()

    def test_refresh_failure_pauses_buys_without_fetching_quotes(self):
        pending = _pending([{
            "order_id": "a", "signal_date": "2026-07-10", "strategy": "s",
            "bond_code": "110001", "action": "BUY", "planned_price": 100.0,
            "planned_amount": 1000.0,
        }])

        def fail_refresh():
            raise RuntimeError("network down")

        with (patch.object(auto_fills, "_load_calendar", return_value={dt.date(2026, 7, 13)}),
              patch.object(auto_fills, "gather_pending", return_value=pending),
              patch("src.paper_trading.redemption_guard.load_guard",
                    return_value=pd.DataFrame(columns=["bond_code", "risk_action"])),
              patch("src.paper_trading.realistic_account.is_initialized", return_value=False),
              patch.object(auto_fills, "_fetch_quotes") as fetch_quotes):
            result = auto_fills.run(
                now=dt.datetime(2026, 7, 13, 9, 35), risk_refresher=fail_refresh,
            )

        self.assertFalse(result["risk_refresh_ok"])
        self.assertEqual(result["reason"], "no_pending")
        fetch_quotes.assert_not_called()

    def test_all_stale_quote_source_does_not_commit_or_execute(self):
        pending = _pending([{
            "order_id": "a", "signal_date": "2026-07-10", "strategy": "s",
            "bond_code": "110001", "action": "SELL", "planned_price": 100.0,
            "planned_amount": 1000.0,
        }])

        with (patch.object(auto_fills, "_load_calendar", return_value={dt.date(2026, 7, 13)}),
              patch.object(auto_fills, "gather_pending", return_value=pending),
              patch.object(auto_fills, "_fetch_quotes", return_value={
                  "110001": {"buy": 100.0, "sell": 100.1, "ticktime": "09:00:00"},
              }),
              patch("src.paper_trading.realistic_account.is_initialized", return_value=False)):
            result = auto_fills.run(
                now=dt.datetime(2026, 7, 13, 9, 35),
                risk_refresher=lambda: pd.DataFrame(columns=["bond_code", "risk_action"]),
            )

        self.assertEqual(result["reason"], "quote_source_stale")
        self.assertEqual(result["committed"], 0)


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
