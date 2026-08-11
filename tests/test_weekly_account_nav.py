"""Tests for executable-account weekly NAV and interval P&L."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.paper_trading import weekly_account_nav as weekly


def _accounts(cash: float) -> pd.DataFrame:
    return pd.DataFrame([{
        "strategy": "s",
        "cash": cash,
        "initial_capital": 100_000.0,
        "updated_at": "2026-07-17",
        "source": "TEST",
    }])


def _positions(rows: list[dict] | None = None) -> pd.DataFrame:
    columns = [
        "strategy", "bond_code", "bond_name", "shares", "last_price",
        "market_value", "current_weight", "target_weight", "updated_at",
    ]
    return pd.DataFrame(rows or [], columns=columns)


def _pending(rows: list[dict] | None = None) -> pd.DataFrame:
    columns = [
        "order_id", "signal_date", "strategy", "bond_code", "bond_name",
        "action", "planned_price", "current_shares", "target_shares",
        "target_weight", "planned_shares", "remaining_shares", "attempts",
        "last_attempt_date", "status", "last_reason", "order_kind",
        "created_at", "updated_at",
    ]
    return pd.DataFrame(rows or [], columns=columns)


def _fills(rows: list[dict] | None = None) -> pd.DataFrame:
    columns = [
        "fill_id", "order_id", "signal_date", "execution_date", "strategy",
        "bond_code", "bond_name", "action", "price", "shares",
        "gross_amount", "fee", "price_source", "evidence_class", "status",
        "reason", "notes",
    ]
    return pd.DataFrame(rows or [], columns=columns)


def _nav(rows: list[dict]) -> pd.DataFrame:
    return pd.DataFrame(rows, columns=[
        "date", "strategy", "nav", "cash", "market_value", "source",
    ])


def _nav_row(date: str, nav: float, cash: float, source: str) -> dict:
    return {
        "date": date,
        "strategy": "s",
        "nav": nav,
        "cash": cash,
        "market_value": nav - cash,
        "source": source,
    }


def _actions(rows: list[dict] | None = None) -> pd.DataFrame:
    columns = [
        "event_id", "date", "strategy", "bond_code", "event_type",
        "cash_per_share", "status", "applied_date", "shares", "cash_amount",
        "notes", "applied_at",
    ]
    return pd.DataFrame(rows or [], columns=columns)


class WeeklyAccountNavTest(unittest.TestCase):
    def test_migration_boundary_is_kept_and_pre_migration_rows_are_dropped(self):
        nav = _nav([
            _nav_row("2026-07-03", 99_000.0, 20_000.0, "PANEL_CLOSE"),
            _nav_row(
                "2026-07-09", 100_000.0, 20_000.0,
                weekly.MIGRATION_SOURCE,
            ),
            _nav_row("2026-07-10", 101_000.0, 20_000.0, "PANEL_CLOSE"),
            _nav_row("2026-07-17", 102_010.0, 20_000.0, "PANEL_CLOSE"),
        ])
        result = weekly.build_weekly_account_nav(
            "s",
            accounts=_accounts(20_000.0),
            positions=_positions([{
                "strategy": "s", "bond_code": "110001", "bond_name": "A",
                "shares": 820, "last_price": 100.01219512195122,
                "market_value": 82_010.0, "current_weight": 0.80394,
                "target_weight": 0.05, "updated_at": "2026-07-17",
            }]),
            pending=_pending(),
            fills=_fills(),
            nav=nav,
        )

        self.assertEqual(
            result.weekly_nav["date"].dt.strftime("%Y-%m-%d").tolist(),
            ["2026-07-09", "2026-07-10", "2026-07-17"],
        )
        self.assertEqual(result.weekly_nav.iloc[0]["point_kind"], "MIGRATION_BOUNDARY")
        self.assertAlmostEqual(result.nav_series().iloc[0], 1.0)
        self.assertTrue(result.intervals.iloc[0]["is_migration_stub"])
        self.assertEqual(result.intervals.iloc[0]["weeks_spanned"], 0)
        self.assertEqual(result.intervals.iloc[1]["weeks_spanned"], 1)
        self.assertIn("dropped 1 pre-migration", " ".join(result.warnings))

    def test_partial_fill_cash_fees_and_pending_are_separate(self):
        sell_gross = 100 * 110.0
        buy_gross = 50 * 120.0
        sell_fee = sell_gross * 0.00026
        buy_fee = buy_gross * 0.00026
        end_cash = 20_000.0 + sell_gross - buy_gross - sell_fee - buy_fee
        nav = _nav([
            _nav_row(
                "2026-07-09", 100_000.0, 20_000.0,
                weekly.MIGRATION_SOURCE,
            ),
            _nav_row("2026-07-10", 100_000.0, 20_000.0, "PANEL_CLOSE"),
            _nav_row("2026-07-17", 100_995.58, end_cash, "PANEL_CLOSE"),
        ])
        fills = _fills([
            {
                "fill_id": "sell-1", "order_id": "o-sell",
                "signal_date": "2026-07-10", "execution_date": "2026-07-15",
                "strategy": "s", "bond_code": "110001", "bond_name": "A",
                "action": "SELL", "price": 110.0, "shares": 100,
                "gross_amount": sell_gross, "fee": sell_fee,
                "price_source": "ask", "status": "FILLED", "reason": "filled",
                "evidence_class": weekly.EVIDENCE_LIVE_PROXY, "notes": "",
            },
            {
                "fill_id": "buy-1", "order_id": "o-buy",
                "signal_date": "2026-07-10", "execution_date": "2026-07-15",
                "strategy": "s", "bond_code": "110002", "bond_name": "B",
                "action": "BUY", "price": 120.0, "shares": 50,
                "gross_amount": buy_gross, "fee": buy_fee,
                "price_source": "bid", "status": "PARTIAL",
                "evidence_class": weekly.EVIDENCE_RECONSTRUCTION,
                "reason": "capacity_or_cash_partial", "notes": "",
            },
        ])
        pending = _pending([
            {
                "order_id": "o-buy", "signal_date": "2026-07-10",
                "strategy": "s", "bond_code": "110002", "bond_name": "B",
                "action": "BUY", "planned_price": 120.0,
                "current_shares": 0, "target_shares": 150,
                "target_weight": 0.5, "planned_shares": 150,
                "remaining_shares": 100, "attempts": 1,
                "last_attempt_date": "2026-07-15", "status": "PARTIAL",
                "last_reason": "capacity_or_cash_partial",
                "order_kind": "REBALANCE", "created_at": "", "updated_at": "",
            },
            {
                "order_id": "never-filled", "signal_date": "2026-07-10",
                "strategy": "s", "bond_code": "110003", "bond_name": "C",
                "action": "BUY", "planned_price": 100.0,
                "current_shares": 0, "target_shares": 10_000,
                "target_weight": 0.5, "planned_shares": 10_000,
                "remaining_shares": 10_000, "attempts": 0,
                "last_attempt_date": "", "status": "PLANNED",
                "last_reason": "", "order_kind": "REBALANCE",
                "created_at": "", "updated_at": "",
            },
        ])
        market = 100_995.58 - end_cash
        result = weekly.build_weekly_account_nav(
            "s",
            accounts=_accounts(end_cash),
            positions=_positions([{
                "strategy": "s", "bond_code": "110002", "bond_name": "B",
                "shares": 50, "last_price": market / 50,
                "market_value": market, "current_weight": market / 100_995.58,
                "target_weight": 0.5, "updated_at": "2026-07-17",
            }]),
            pending=pending,
            fills=fills,
            nav=nav,
        )

        interval = result.intervals.iloc[-1]
        self.assertAlmostEqual(interval["sell_gross"], sell_gross)
        self.assertAlmostEqual(interval["buy_gross"], buy_gross)
        self.assertAlmostEqual(interval["fees"], sell_fee + buy_fee)
        self.assertAlmostEqual(
            interval["net_trade_cash"], end_cash - 20_000.0,
        )
        self.assertAlmostEqual(interval["other_cash_flow"], 0.0, places=8)
        self.assertEqual(interval["cash_reconciliation"], "MATCHED_FILLS")
        self.assertEqual(interval["fill_count"], 2)
        self.assertEqual(interval["live_proxy_fill_count"], 1)
        self.assertEqual(interval["reconstruction_fill_count"], 1)
        self.assertEqual(interval["unclassified_fill_count"], 0)
        self.assertEqual(interval["partial_fill_count"], 1)
        self.assertEqual(int(result.current_positions.iloc[0]["shares"]), 50)
        self.assertEqual(result.pending_summary["active_remaining_shares"], 10_100)
        self.assertEqual(result.pending_summary["partial_order_count"], 1)

    def test_legacy_fills_are_classified_without_new_column(self):
        nav = _nav([
            _nav_row(
                "2026-07-09", 100_000.0, 100_000.0,
                weekly.MIGRATION_SOURCE,
            ),
            _nav_row("2026-07-17", 99_997.40, 89_997.40, "PANEL_CLOSE"),
        ])
        legacy = _fills([{
            "fill_id": "legacy-open", "order_id": "o",
            "signal_date": "2026-07-09", "execution_date": "2026-07-10",
            "strategy": "s", "bond_code": "110001", "bond_name": "A",
            "action": "BUY", "price": 100.0, "shares": 100,
            "gross_amount": 10_000.0, "fee": 2.6, "price_source": "open",
            "status": "FILLED", "reason": "filled",
            "notes": "REALISTIC_PAPER_OPEN(open@)",
        }]).drop(columns="evidence_class")

        result = weekly.build_weekly_account_nav(
            "s",
            accounts=_accounts(89_997.40),
            positions=_positions([{
                "strategy": "s", "bond_code": "110001", "bond_name": "A",
                "shares": 100, "last_price": 100.0,
                "market_value": 10_000.0, "current_weight": 0.1,
                "target_weight": 0.1, "updated_at": "2026-07-10",
            }]),
            pending=_pending(), fills=legacy, nav=nav,
        )

        interval = result.intervals.iloc[-1]
        self.assertEqual(interval["fill_count"], 1)
        self.assertEqual(interval["live_proxy_fill_count"], 0)
        self.assertEqual(interval["reconstruction_fill_count"], 1)
        self.assertEqual(interval["cash_reconciliation"], "MATCHED_FILLS")

    def test_empty_legacy_fill_frame_without_evidence_column_is_compatible(self):
        nav = _nav([
            _nav_row(
                "2026-07-09", 100_000.0, 100_000.0,
                weekly.MIGRATION_SOURCE,
            ),
            _nav_row("2026-07-17", 100_000.0, 100_000.0, "PANEL_CLOSE"),
        ])
        legacy_empty = _fills().drop(columns="evidence_class")

        result = weekly.build_weekly_account_nav(
            "s", accounts=_accounts(100_000.0), positions=_positions(),
            pending=_pending(), fills=legacy_empty, nav=nav,
        )

        interval = result.intervals.iloc[-1]
        self.assertEqual(interval["fill_count"], 0)
        self.assertEqual(interval["live_proxy_fill_count"], 0)
        self.assertEqual(interval["reconstruction_fill_count"], 0)

    def test_unknown_explicit_evidence_class_fails_closed(self):
        fills = _fills([{
            "fill_id": "bad", "order_id": "o",
            "signal_date": "2026-07-09", "execution_date": "2026-07-10",
            "strategy": "s", "bond_code": "110001", "bond_name": "A",
            "action": "BUY", "price": 100.0, "shares": 100,
            "gross_amount": 10_000.0, "fee": 2.6, "price_source": "open",
            "evidence_class": "UNREVIEWED", "status": "FILLED",
            "reason": "filled", "notes": "",
        }])

        with self.assertRaisesRegex(
            weekly.AccountLedgerError, "invalid evidence classes",
        ):
            weekly.build_weekly_account_nav(
                "s", accounts=_accounts(89_997.40), positions=_positions(),
                pending=_pending(), fills=fills,
                nav=_nav([_nav_row(
                    "2026-07-09", 100_000.0, 100_000.0,
                    weekly.MIGRATION_SOURCE,
                )]),
            )

    def test_cash_idle_is_not_scaled_to_full_investment(self):
        nav = _nav([
            _nav_row(
                "2026-07-09", 100_000.0, 60_000.0,
                weekly.MIGRATION_SOURCE,
            ),
            _nav_row("2026-07-10", 104_000.0, 60_000.0, "PANEL_CLOSE"),
        ])
        result = weekly.build_weekly_account_nav(
            "s",
            accounts=_accounts(60_000.0),
            positions=_positions([{
                "strategy": "s", "bond_code": "110001", "bond_name": "A",
                "shares": 400, "last_price": 110.0,
                "market_value": 44_000.0, "current_weight": 44 / 104,
                "target_weight": 1.0, "updated_at": "2026-07-10",
            }]),
            pending=_pending(),
            fills=_fills(),
            nav=nav,
        )

        self.assertAlmostEqual(
            result.intervals.iloc[0]["portfolio_return_pct"], 4.0,
        )
        self.assertAlmostEqual(result.intervals.iloc[0]["end_cash_pct"], 60 / 104 * 100)

    def test_unfilled_order_does_not_create_position_or_return(self):
        pending = _pending([{
            "order_id": "o", "signal_date": "2026-07-09",
            "strategy": "s", "bond_code": "110999", "bond_name": "X",
            "action": "BUY", "planned_price": 100.0,
            "current_shares": 0, "target_shares": 1000,
            "target_weight": 1.0, "planned_shares": 1000,
            "remaining_shares": 1000, "attempts": 1,
            "last_attempt_date": "2026-07-10", "status": "PLANNED",
            "last_reason": "no_quote_or_suspended", "order_kind": "REBALANCE",
            "created_at": "", "updated_at": "",
        }])
        nav = _nav([
            _nav_row(
                "2026-07-09", 100_000.0, 100_000.0,
                weekly.MIGRATION_SOURCE,
            ),
            _nav_row("2026-07-10", 100_000.0, 100_000.0, "PANEL_CLOSE"),
        ])
        result = weekly.build_weekly_account_nav(
            "s",
            accounts=_accounts(100_000.0),
            positions=_positions(),
            pending=pending,
            fills=_fills(),
            nav=nav,
        )

        self.assertTrue(result.current_positions.empty)
        self.assertEqual(result.pending_summary["remaining_buy_shares"], 1000)
        self.assertEqual(result.intervals.iloc[0]["portfolio_return_pct"], 0.0)

    def test_unreliable_week_is_fail_closed_by_default(self):
        nav = _nav([
            _nav_row(
                "2026-07-09", 100_000.0, 20_000.0,
                weekly.MIGRATION_SOURCE,
            ),
            _nav_row(
                "2026-07-10", 101_000.0, 20_000.0,
                "REALISTIC_PAPER_SPOT_NO_FRESH_QUOTES",
            ),
        ])
        kwargs = {
            "accounts": _accounts(20_000.0),
            "positions": _positions([{
                "strategy": "s", "bond_code": "110001", "bond_name": "A",
                "shares": 810, "last_price": 100.0,
                "market_value": 81_000.0, "current_weight": 81 / 101,
                "target_weight": 1.0, "updated_at": "2026-07-10",
            }]),
            "pending": _pending(),
            "fills": _fills(),
            "nav": nav,
        }
        closed = weekly.build_weekly_account_nav("s", **kwargs)
        degraded = weekly.build_weekly_account_nav(
            "s", valuation_policy="allow_degraded", **kwargs,
        )

        self.assertEqual(len(closed.weekly_nav), 1)
        self.assertTrue(closed.intervals.empty)
        self.assertEqual(closed.status, "DEGRADED")
        self.assertIn("excluded week", " ".join(closed.warnings))
        self.assertEqual(len(degraded.weekly_nav), 2)
        self.assertEqual(
            degraded.weekly_nav.iloc[-1]["valuation_quality"],
            "DEGRADED_NO_FRESH_QUOTES",
        )
        self.assertEqual(degraded.status, "DEGRADED")

    def test_missing_current_valuation_price_blocks_reporting(self):
        nav = _nav([
            _nav_row(
                "2026-07-09", 100_000.0, 20_000.0,
                weekly.MIGRATION_SOURCE,
            ),
        ])
        with self.assertRaisesRegex(
            weekly.AccountLedgerError, "reliable positive valuation price",
        ):
            weekly.build_weekly_account_nav(
                "s",
                accounts=_accounts(20_000.0),
                positions=_positions([{
                    "strategy": "s", "bond_code": "110001", "bond_name": "A",
                    "shares": 800, "last_price": np.nan,
                    "market_value": 80_000.0, "current_weight": 0.8,
                    "target_weight": 0.8, "updated_at": "2026-07-09",
                }]),
                pending=_pending(),
                fills=_fills(),
                nav=nav,
            )

    def test_cash_flow_not_explained_by_fills_is_explicitly_degraded(self):
        nav = _nav([
            _nav_row(
                "2026-07-09", 100_000.0, 20_000.0,
                weekly.MIGRATION_SOURCE,
            ),
            _nav_row("2026-07-10", 100_100.0, 20_100.0, "PANEL_CLOSE"),
        ])
        result = weekly.build_weekly_account_nav(
            "s",
            accounts=_accounts(20_100.0),
            positions=_positions([{
                "strategy": "s", "bond_code": "110001", "bond_name": "A",
                "shares": 800, "last_price": 100.0,
                "market_value": 80_000.0, "current_weight": 0.7992,
                "target_weight": 0.8, "updated_at": "2026-07-10",
            }]),
            pending=_pending(),
            fills=_fills(),
            nav=nav,
        )

        self.assertEqual(result.status, "DEGRADED")
        self.assertEqual(
            result.intervals.iloc[0]["cash_reconciliation"],
            "UNEXPLAINED_OR_CORPORATE_ACTION",
        )
        self.assertAlmostEqual(result.intervals.iloc[0]["other_cash_flow"], 100.0)

    def test_explicit_corporate_action_cash_reconciles_interval(self):
        nav = _nav([
            _nav_row(
                "2026-07-09", 100_000.0, 20_000.0,
                weekly.MIGRATION_SOURCE,
            ),
            _nav_row("2026-07-10", 100_100.0, 20_100.0, "PANEL_CLOSE"),
        ])
        actions = _actions([{
            "event_id": "coupon-1",
            "date": "2026-07-10",
            "strategy": "s",
            "bond_code": "110001",
            "event_type": "COUPON",
            "cash_per_share": 1.0,
            "status": "APPLIED",
            "applied_date": "2026-07-10",
            "shares": 100,
            "cash_amount": 100.0,
            "notes": "",
            "applied_at": "2026-07-10T20:00:00",
        }])
        result = weekly.build_weekly_account_nav(
            "s",
            accounts=_accounts(20_100.0),
            positions=_positions([{
                "strategy": "s", "bond_code": "110001", "bond_name": "A",
                "shares": 800, "last_price": 100.0,
                "market_value": 80_000.0, "current_weight": 0.7992,
                "target_weight": 0.8, "updated_at": "2026-07-10",
            }]),
            pending=_pending(),
            fills=_fills(),
            nav=nav,
            actions=actions,
        )

        interval = result.intervals.iloc[0]
        self.assertEqual(result.status, "OK")
        self.assertAlmostEqual(interval["corporate_action_cash"], 100.0)
        self.assertEqual(interval["corporate_action_count"], 1)
        self.assertEqual(
            interval["cash_reconciliation"],
            "MATCHED_FILLS_AND_ACTIONS",
        )
        self.assertAlmostEqual(interval["other_cash_flow"], 0.0)

    def test_missing_weekly_close_is_explicitly_degraded(self):
        nav = _nav([
            _nav_row(
                "2026-07-09", 100_000.0, 20_000.0,
                weekly.MIGRATION_SOURCE,
            ),
            _nav_row("2026-07-10", 100_000.0, 20_000.0, "PANEL_CLOSE"),
            _nav_row("2026-07-24", 102_000.0, 20_000.0, "PANEL_CLOSE"),
        ])
        result = weekly.build_weekly_account_nav(
            "s",
            accounts=_accounts(20_000.0),
            positions=_positions([{
                "strategy": "s", "bond_code": "110001", "bond_name": "A",
                "shares": 800, "last_price": 102.5,
                "market_value": 82_000.0, "current_weight": 82 / 102,
                "target_weight": 0.8, "updated_at": "2026-07-24",
            }]),
            pending=_pending(),
            fills=_fills(),
            nav=nav,
        )

        self.assertEqual(result.status, "DEGRADED")
        self.assertEqual(result.intervals.iloc[-1]["weeks_spanned"], 2)
        self.assertIn("weekly close snapshots are missing", " ".join(result.warnings))

    def test_loader_requires_all_executable_sidecars(self):
        with tempfile.TemporaryDirectory() as tmp:
            paper = Path(tmp)
            with self.assertRaisesRegex(
                weekly.AccountLedgerError, "missing executable sidecar",
            ):
                weekly.load_weekly_account_nav("s", paper_dir=paper)


if __name__ == "__main__":
    unittest.main()
