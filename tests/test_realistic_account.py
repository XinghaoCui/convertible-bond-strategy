"""Tests for the executable paper-account sidecar."""
from __future__ import annotations

import datetime as dt
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src.paper_trading import realistic_account as ra


class TestRealisticAccount(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        root = Path(self.tmp.name)
        self.data_dir = ra.DATA_DIR
        ra.DATA_DIR = root
        self.paths = {}
        for name in ("ACCOUNTS_PATH", "POSITIONS_PATH", "PENDING_PATH", "FILLS_PATH",
                     "NAV_PATH", "ACTIONS_PATH", "LEGACY_POSITIONS_PATH"):
            self.paths[name] = getattr(ra, name)
            setattr(ra, name, root / f"{name.lower()}.csv")

    def tearDown(self):
        for name, value in self.paths.items():
            setattr(ra, name, value)
        ra.DATA_DIR = self.data_dir
        self.tmp.cleanup()

    def _write_state(self, cash=0.0, shares=100):
        ra._write(ra.ACCOUNTS_PATH, pd.DataFrame([{
            "strategy": "s", "cash": cash, "initial_capital": 100_000.0,
            "updated_at": "2026-07-08", "source": "TEST",
        }]), ra.ACCOUNT_COLUMNS)
        ra._write(ra.POSITIONS_PATH, pd.DataFrame([{
            "strategy": "s", "bond_code": "110001", "bond_name": "A",
            "shares": shares, "last_price": 100.0, "market_value": shares * 100.0,
            "current_weight": shares * 100.0 / 100_000.0, "target_weight": 0.0,
            "updated_at": "2026-07-08",
        }]), ra.POSITION_COLUMNS)
        ra._write(ra.PENDING_PATH, pd.DataFrame(columns=ra.PENDING_COLUMNS), ra.PENDING_COLUMNS)
        ra._write(ra.FILLS_PATH, pd.DataFrame(columns=ra.FILL_COLUMNS), ra.FILL_COLUMNS)
        ra._write(ra.NAV_PATH, pd.DataFrame(columns=ra.NAV_COLUMNS), ra.NAV_COLUMNS)
        ra._write(ra.ACTIONS_PATH, pd.DataFrame(columns=ra.ACTION_COLUMNS), ra.ACTION_COLUMNS)

    def test_migration_rounds_to_whole_lots_and_keeps_residual_cash(self):
        pd.DataFrame([
            {"strategy": "s", "bond_code": "110001", "current_weight": 0.5,
             "target_weight": 0.5, "last_price": 103.0},
            {"strategy": "s", "bond_code": "110002", "current_weight": 0.5,
             "target_weight": 0.5, "last_price": 127.0},
        ]).to_csv(ra.LEGACY_POSITIONS_PATH, index=False)

        result = ra.migrate_from_legacy(as_of="2026-07-09")
        positions = ra._read(ra.POSITIONS_PATH, ra.POSITION_COLUMNS)
        account = ra._read(ra.ACCOUNTS_PATH, ra.ACCOUNT_COLUMNS).iloc[0]

        self.assertTrue(result["migrated"])
        self.assertTrue((pd.to_numeric(positions["shares"]) % 10 == 0).all())
        self.assertEqual(set(pd.to_numeric(positions["shares"]).astype(int)), {390, 480})
        self.assertAlmostEqual(float(account["cash"]), 1030.0)
        self.assertEqual(account["source"], "MIGRATED_WEIGHT_SNAPSHOT")

    def test_migration_normalizes_overweight_snapshot_instead_of_creating_money(self):
        pd.DataFrame([
            {"strategy": "s", "bond_code": "110001", "current_weight": 0.8,
             "target_weight": 0.8, "last_price": 100.0},
            {"strategy": "s", "bond_code": "110002", "current_weight": 0.8,
             "target_weight": 0.8, "last_price": 100.0},
        ]).to_csv(ra.LEGACY_POSITIONS_PATH, index=False)

        ra.migrate_from_legacy(as_of="2026-07-09")

        positions = ra._read(ra.POSITIONS_PATH, ra.POSITION_COLUMNS)
        account = ra._read(ra.ACCOUNTS_PATH, ra.ACCOUNT_COLUMNS).iloc[0]
        self.assertEqual(float(positions["market_value"].sum()) + float(account["cash"]),
                         100_000.0)

    def test_stage_orders_freezes_whole_lot_targets(self):
        self._write_state(cash=90_000.0, shares=100)
        target = pd.Series({"110001": 0.4, "110002": 0.6})
        orders = ra.stage_orders("s", "2026-07-08", target,
                                 {"110001": 100.0, "110002": 125.0},
                                 {"110001": "A", "110002": "B"})
        self.assertEqual(set(orders["action"]), {"BUY"})
        self.assertTrue((pd.to_numeric(orders["target_shares"]) % 10 == 0).all())
        self.assertTrue((orders["signal_date"] == "2026-07-08").all())
        self.assertIn("target_weight", orders.columns)

    def test_stage_orders_normalizes_target_weights_above_one(self):
        self._write_state(cash=100_000.0, shares=0)
        orders = ra.stage_orders(
            "s", "2026-07-08", pd.Series({"110001": 0.8, "110002": 0.8}),
            {"110001": 100.0, "110002": 100.0},
        )
        self.assertAlmostEqual(float(orders["target_weight"].sum()), 1.0)
        self.assertEqual(int(orders["target_shares"].sum()), 1000)

    def test_stage_orders_revision_makes_risk_reissue_unique(self):
        self._write_state(cash=90_000.0, shares=100)
        orders = ra.stage_orders(
            "s", "2026-07-08", pd.Series(dtype=float), {},
            order_revision="redeem_ab12cd34",
        )
        self.assertTrue(orders.iloc[0]["order_id"].endswith("_redeem_ab12cd34"))

    def test_stage_orders_same_batch_is_idempotent(self):
        self._write_state(cash=90_000.0, shares=100)
        target = pd.Series({"110001": 0.4, "110002": 0.6})
        prices = {"110001": 100.0, "110002": 125.0}

        first = ra.stage_orders("s", "2026-07-08", target, prices)
        second = ra.stage_orders("s", "2026-07-08", target, prices)
        pending = ra._read(ra.PENDING_PATH, ra.PENDING_COLUMNS)

        self.assertEqual(set(first["order_id"]), set(second["order_id"]))
        self.assertEqual(len(pending), len(first))
        self.assertFalse(pending["order_id"].duplicated().any())
        self.assertTrue((pending["status"] == "PLANNED").all())

    def test_stage_orders_changed_same_day_batch_gets_new_ids(self):
        self._write_state(cash=90_000.0, shares=100)
        first = ra.stage_orders(
            "s", "2026-07-08", pd.Series({"110001": 0.4}),
            {"110001": 100.0},
        )
        second = ra.stage_orders(
            "s", "2026-07-08", pd.Series({"110001": 0.5}),
            {"110001": 100.0},
        )
        pending = ra._read(ra.PENDING_PATH, ra.PENDING_COLUMNS)

        self.assertTrue(set(first["order_id"]).isdisjoint(second["order_id"]))
        self.assertFalse(pending["order_id"].duplicated().any())
        self.assertEqual(list(pending["status"]), ["CANCELLED", "PLANNED"])

    def test_stage_orders_partial_batch_collision_has_no_position_side_effect(self):
        self._write_state(cash=90_000.0, shares=100)
        target = pd.Series({"110001": 0.4, "110002": 0.6})
        prices = {"110001": 100.0, "110002": 125.0}
        ra.stage_orders("s", "2026-07-08", target, prices)

        pending = ra._read(ra.PENDING_PATH, ra.PENDING_COLUMNS).iloc[:1]
        ra._write(ra.PENDING_PATH, pending, ra.PENDING_COLUMNS)
        positions = ra._read(ra.POSITIONS_PATH, ra.POSITION_COLUMNS)
        positions.loc[:, "target_weight"] = 0.123
        ra._write(ra.POSITIONS_PATH, positions, ra.POSITION_COLUMNS)

        with self.assertRaisesRegex(RuntimeError, "仅部分命中"):
            ra.stage_orders("s", "2026-07-08", target, prices)

        unchanged = ra._read(ra.POSITIONS_PATH, ra.POSITION_COLUMNS)
        self.assertAlmostEqual(float(unchanged.iloc[0]["target_weight"]), 0.123)

    def test_duplicate_pending_id_repair_is_safe_and_deterministic(self):
        self._write_state(cash=90_000.0, shares=100)
        first = self._order("duplicate", "110001", "SELL", 10, target_weight=0.0)
        second = self._order("duplicate", "110002", "BUY", 10, target_weight=0.1)
        first.update({"status": "CANCELLED", "created_at": "2026-07-08T20:00:00"})
        second.update({"status": "CANCELLED", "created_at": "2026-07-09T20:00:00"})
        ra._write(ra.PENDING_PATH, pd.DataFrame([first, second]), ra.PENDING_COLUMNS)

        result = ra.repair_duplicate_pending_order_ids()
        pending = ra._read(ra.PENDING_PATH, ra.PENDING_COLUMNS)

        self.assertEqual(result, {"duplicate_ids": 1, "renamed_rows": 1})
        self.assertEqual(pending.iloc[0]["order_id"], "duplicate")
        self.assertTrue(pending.iloc[1]["order_id"].startswith("duplicate_legacy_"))
        self.assertFalse(pending["order_id"].duplicated().any())

    def test_duplicate_pending_id_repair_refuses_filled_reference(self):
        self._write_state(cash=90_000.0, shares=100)
        rows = [
            self._order("duplicate", "110001", "SELL", 10, target_weight=0.0),
            self._order("duplicate", "110002", "BUY", 10, target_weight=0.1),
        ]
        ra._write(ra.PENDING_PATH, pd.DataFrame(rows), ra.PENDING_COLUMNS)
        ra._write(
            ra.FILLS_PATH,
            pd.DataFrame([{"fill_id": "f1", "order_id": "duplicate"}]),
            ra.FILL_COLUMNS,
        )

        with self.assertRaisesRegex(ValueError, "拒绝自动改号"):
            ra.repair_duplicate_pending_order_ids()

    def test_missing_panel_price_still_stages_sell_from_last_account_price(self):
        self._write_state(cash=90_000.0, shares=100)

        orders = ra.stage_orders("s", "2026-07-09", pd.Series(dtype=float), {})

        self.assertEqual(len(orders), 1)
        self.assertEqual(orders.iloc[0]["action"], "SELL")
        self.assertEqual(int(orders.iloc[0]["planned_shares"]), 100)
        self.assertEqual(float(orders.iloc[0]["planned_price"]), 100.0)

    def test_sell_first_funds_buy_and_cash_never_goes_negative(self):
        self._write_state(cash=0.0, shares=100)
        rows = [
            self._order("buy", "110002", "BUY", 100, target_weight=0.1),
            self._order("sell", "110001", "SELL", 100, target_weight=0.0),
        ]
        ra._write(ra.PENDING_PATH, pd.DataFrame(rows), ra.PENDING_COLUMNS)
        quotes = {
            "110001": {"buy": 100.0, "sell": 100.1, "trade": 100.0,
                       "volume": 100_000, "ticktime": "09:35:01"},
            "110002": {"buy": 99.9, "sell": 100.0, "trade": 100.0,
                       "volume": 100_000, "ticktime": "09:35:02"},
        }
        with patch.object(ra, "_previous_close_map", return_value={"110001": 100.0, "110002": 100.0}):
            result = ra.execute_pending(quotes, "SPOT", dt.date(2026, 7, 9))

        account = ra._read(ra.ACCOUNTS_PATH, ra.ACCOUNT_COLUMNS).iloc[0]
        fills = ra._read(ra.FILLS_PATH, ra.FILL_COLUMNS)
        self.assertGreaterEqual(float(account["cash"]), 0.0)
        self.assertEqual(list(fills["action"]), ["SELL", "BUY"])
        self.assertEqual(result["fills"], 2)
        self.assertEqual(int(fills.iloc[1]["shares"]), 90)
        self.assertIn("@09:35:02", fills.iloc[1]["notes"])
        self.assertTrue(
            fills["evidence_class"].eq(ra.EVIDENCE_LIVE_PROXY).all()
        )
        self.assertTrue(fills["recorded_at"].astype(str).str.len().gt(0).all())
        self.assertEqual(fills["run_id"].nunique(), 1)
        self.assertEqual(
            list(fills["quote_timestamp"]),
            ["2026-07-09T09:35:01", "2026-07-09T09:35:02"],
        )

    def test_open_fill_is_historical_reconstruction_not_live_evidence(self):
        self._write_state(cash=100_000.0, shares=0)
        ra._write(ra.PENDING_PATH, pd.DataFrame([
            self._order("buy", "110002", "BUY", 100, target_weight=0.1),
        ]), ra.PENDING_COLUMNS)
        quote = {
            "110002": {
                "open": 100.0, "volume": 100_000, "ticktime": "historical",
            },
        }

        with patch.object(
            ra, "_previous_close_map", return_value={"110002": 100.0},
        ):
            ra.execute_pending(quote, "OPEN", dt.date(2026, 7, 9))

        fill = ra._read(ra.FILLS_PATH, ra.FILL_COLUMNS).iloc[0]
        self.assertEqual(fill["evidence_class"], ra.EVIDENCE_RECONSTRUCTION)
        self.assertAlmostEqual(float(fill["price"]), 100.12)
        self.assertEqual(fill["quote_timestamp"], "2026-07-09T09:30:00")
        self.assertTrue(fill["recorded_at"])
        self.assertTrue(fill["run_id"].startswith("open-2026-07-09-"))

    def test_legacy_fill_without_evidence_column_is_classified_on_read(self):
        rows = pd.DataFrame([
            {
                "fill_id": "spot", "price_source": "ask",
                "notes": "REALISTIC_PAPER_SPOT(ask@09:35:00)",
            },
            {
                "fill_id": "open", "price_source": "open",
                "notes": "REALISTIC_PAPER_OPEN(open@)",
            },
            {"fill_id": "unknown", "price_source": "last", "notes": ""},
        ])
        rows.to_csv(ra.FILLS_PATH, index=False)

        loaded = ra._read(ra.FILLS_PATH, ra.FILL_COLUMNS).set_index("fill_id")

        self.assertEqual(
            loaded.loc["spot", "evidence_class"], ra.EVIDENCE_LIVE_PROXY,
        )
        self.assertEqual(
            loaded.loc["open", "evidence_class"], ra.EVIDENCE_RECONSTRUCTION,
        )
        self.assertEqual(
            loaded.loc["unknown", "evidence_class"], ra.EVIDENCE_UNCLASSIFIED,
        )
        self.assertTrue(loaded["recorded_at"].eq("").all())
        self.assertTrue(loaded["quote_timestamp"].eq("").all())
        self.assertTrue(loaded["run_id"].eq("").all())

    def test_schema_migration_persists_evidence_and_actual_mark_date(self):
        self._write_state(cash=90_000.0, shares=100)
        legacy_fills = pd.DataFrame([
            {
                "fill_id": "spot", "price_source": "ask",
                "notes": "REALISTIC_PAPER_SPOT(ask@09:35:00)",
            },
            {
                "fill_id": "open", "price_source": "open",
                "notes": "REALISTIC_PAPER_OPEN(open@)",
            },
        ])
        legacy_fills.to_csv(ra.FILLS_PATH, index=False)
        daily = ra.DATA_DIR / "daily"
        daily.mkdir(parents=True)
        pd.DataFrame([
            {"date": "2026-07-08", "bond_code": "110001", "bond_price": 100.0},
            {"date": "2026-07-09", "bond_code": "110002", "bond_price": 105.0},
        ]).to_csv(daily / "double_low_panel.csv", index=False)

        result = ra.migrate_ledger_evidence_schema("2026-07-09")

        fills = pd.read_csv(ra.FILLS_PATH, dtype=str).fillna("")
        positions = pd.read_csv(ra.POSITIONS_PATH, dtype=str).fillna("")
        self.assertIn("evidence_class", fills.columns)
        self.assertIn("recorded_at", fills.columns)
        self.assertEqual(
            list(fills["evidence_class"]),
            [ra.EVIDENCE_LIVE_PROXY, ra.EVIDENCE_RECONSTRUCTION],
        )
        self.assertIn("valuation_at", positions.columns)
        self.assertEqual(positions.iloc[0]["valuation_at"], "2026-07-08")
        self.assertEqual(result["live_proxy_fills"], 1)
        self.assertEqual(result["reconstruction_fills"], 1)
        self.assertEqual(result["unresolved_valuation_rows"], [])

    def test_same_day_is_idempotent_and_second_day_exhausts_retry(self):
        self._write_state(cash=100_000.0, shares=0)
        ra._write(ra.PENDING_PATH, pd.DataFrame([
            self._order("buy", "110002", "BUY", 100, target_weight=0.1),
        ]), ra.PENDING_COLUMNS)
        with patch.object(ra, "_previous_close_map", return_value={}):
            ra.execute_pending({}, "SPOT", dt.date(2026, 7, 9))
            ra.execute_pending({}, "SPOT", dt.date(2026, 7, 9))
        pending = ra._read(ra.PENDING_PATH, ra.PENDING_COLUMNS).iloc[0]
        self.assertEqual(int(pending["attempts"]), 1)
        self.assertEqual(pending["status"], "PLANNED")
        nav = ra._read(ra.NAV_PATH, ra.NAV_COLUMNS).iloc[-1]
        self.assertEqual(nav["source"], "REALISTIC_PAPER_SPOT_NO_FRESH_QUOTES")

        with patch.object(ra, "_previous_close_map", return_value={}):
            ra.execute_pending({}, "SPOT", dt.date(2026, 7, 10))
        pending = ra._read(ra.PENDING_PATH, ra.PENDING_COLUMNS).iloc[0]
        self.assertEqual(int(pending["attempts"]), 2)
        self.assertEqual(pending["status"], "FAILED")
        self.assertEqual(pending["last_reason"], "no_quote_or_suspended")

    def test_redemption_exit_keeps_retrying_past_normal_limit(self):
        self._write_state(cash=90_000.0, shares=100)
        order = self._order("risk", "110001", "SELL", 100, target_weight=0.0)
        order["order_kind"] = "REDEMPTION_EXIT"
        ra._write(ra.PENDING_PATH, pd.DataFrame([order]), ra.PENDING_COLUMNS)

        with patch.object(ra, "_previous_close_map", return_value={}):
            for day in (9, 10, 11):
                ra.execute_pending(
                    {}, "SPOT", dt.date(2026, 7, day),
                    persistent_exit_codes={"110001"},
                )

        pending = ra._read(ra.PENDING_PATH, ra.PENDING_COLUMNS).iloc[0]
        self.assertEqual(int(pending["attempts"]), 3)
        self.assertEqual(pending["status"], "PLANNED")
        self.assertEqual(pending["last_reason"], "no_quote_or_suspended")

    def test_second_attempt_partial_failure_is_counted_for_this_batch(self):
        self._write_state(cash=100_000.0, shares=0)
        order = self._order("buy", "110002", "BUY", 100, target_weight=0.1)
        order["attempts"] = 1
        ra._write(ra.PENDING_PATH, pd.DataFrame([order]), ra.PENDING_COLUMNS)
        quote = {
            "110002": {"buy": 99.9, "sell": 100.0, "trade": 100.0, "volume": 5_000},
        }

        with patch.object(ra, "_previous_close_map", return_value={"110002": 100.0}):
            result = ra.execute_pending(quote, "SPOT", dt.date(2026, 7, 9))

        pending = ra._read(ra.PENDING_PATH, ra.PENDING_COLUMNS).iloc[0]
        self.assertEqual(result["failed"], 1)
        self.assertEqual(pending["status"], "FAILED")
        self.assertEqual(pending["last_reason"], "retry_exhausted_after_partial")

    def test_execution_boundary_stages_and_clears_redemption_exit(self):
        self._write_state(cash=90_000.0, shares=100)
        guard = pd.DataFrame([{
            "bond_code": "110001", "risk_action": "EXIT_BLOCK_BUY",
            "announcement_date": "2026-07-11",
        }])

        first = ra.enforce_redemption_guard(guard, dt.date(2026, 7, 13), fresh=True)
        again = ra.enforce_redemption_guard(guard, dt.date(2026, 7, 13), fresh=True)
        pending = ra._read(ra.PENDING_PATH, ra.PENDING_COLUMNS)
        active = pending[pending["status"].isin(["PLANNED", "PARTIAL"])]
        self.assertEqual(first["staged_exits"], 1)
        self.assertEqual(again["staged_exits"], 0)
        self.assertEqual(len(active), 1)
        self.assertEqual(active.iloc[0]["order_kind"], "REDEMPTION_EXIT")
        self.assertEqual(active.iloc[0]["signal_date"], "2026-07-11")

        cleared = ra.enforce_redemption_guard(
            pd.DataFrame(columns=["bond_code", "risk_action"]),
            dt.date(2026, 7, 13), fresh=True,
        )
        pending = ra._read(ra.PENDING_PATH, ra.PENDING_COLUMNS)
        self.assertEqual(cleared["cancelled_exits"], 1)
        self.assertEqual(pending.iloc[-1]["status"], "CANCELLED")

    def test_execution_boundary_cancels_blocked_buy(self):
        self._write_state(cash=100_000.0, shares=0)
        buy = self._order("buy", "110001", "BUY", 100, target_weight=0.1)
        ra._write(ra.PENDING_PATH, pd.DataFrame([buy]), ra.PENDING_COLUMNS)
        guard = pd.DataFrame([{
            "bond_code": "110001", "risk_action": "EXIT_BLOCK_BUY",
            "announcement_date": "2026-07-11",
        }])
        result = ra.enforce_redemption_guard(guard, dt.date(2026, 7, 13), fresh=True)
        pending = ra._read(ra.PENDING_PATH, ra.PENDING_COLUMNS).iloc[0]
        self.assertEqual(result["cancelled_buys"], 1)
        self.assertEqual(pending["status"], "CANCELLED")

    def test_redemption_replaces_partial_rebalance_sell_with_full_exit(self):
        self._write_state(cash=90_000.0, shares=100)
        ordinary = self._order("trim", "110001", "SELL", 40, target_weight=0.06)
        ordinary.update({"current_shares": 100, "target_shares": 60,
                         "planned_shares": 40, "remaining_shares": 40,
                         "order_kind": "REBALANCE"})
        ra._write(ra.PENDING_PATH, pd.DataFrame([ordinary]), ra.PENDING_COLUMNS)
        guard = pd.DataFrame([{
            "bond_code": "110001", "risk_action": "EXIT_BLOCK_BUY",
            "announcement_date": "2026-07-11",
        }])

        result = ra.enforce_redemption_guard(guard, dt.date(2026, 7, 13), fresh=True)
        pending = ra._read(ra.PENDING_PATH, ra.PENDING_COLUMNS)
        old = pending[pending["order_id"].eq("trim")].iloc[0]
        risk = pending[pending["order_kind"].eq("REDEMPTION_EXIT")].iloc[0]

        self.assertEqual(result["superseded_sells"], 1)
        self.assertEqual(old["status"], "CANCELLED")
        self.assertEqual(int(risk["target_shares"]), 0)
        self.assertEqual(int(risk["remaining_shares"]), 100)

    def test_missing_volume_reason_is_not_overwritten(self):
        self._write_state(cash=100_000.0, shares=0)
        ra._write(ra.PENDING_PATH, pd.DataFrame([
            self._order("buy", "110002", "BUY", 100, target_weight=0.1),
        ]), ra.PENDING_COLUMNS)
        quotes = {"110002": {"sell": 100.0, "trade": 100.0}}

        with patch.object(ra, "_previous_close_map", return_value={}):
            ra.execute_pending(quotes, "SPOT", dt.date(2026, 7, 9))

        pending = ra._read(ra.PENDING_PATH, ra.PENDING_COLUMNS).iloc[0]
        self.assertEqual(pending["last_reason"], "no_reliable_volume")

    def test_corporate_actions_are_explicit_and_idempotent(self):
        self._write_state(cash=90_000.0, shares=100)
        events = pd.DataFrame([
            {"event_id": "coupon", "date": "2026-07-09", "strategy": "s",
             "bond_code": "110001", "event_type": "COUPON", "cash_per_share": 1.0,
             "status": "PLANNED", "notes": "net cash", "applied_at": ""},
            {"event_id": "default", "date": "2026-07-10", "strategy": "s",
             "bond_code": "110001", "event_type": "DEFAULT_RECOVERY", "cash_per_share": 20.0,
             "status": "PLANNED", "notes": "confirmed recovery", "applied_at": ""},
        ])
        ra._write(ra.ACTIONS_PATH, events, ra.ACTION_COLUMNS)

        first = ra.apply_corporate_actions("2026-07-09")
        again = ra.apply_corporate_actions("2026-07-09")
        final = ra.apply_corporate_actions("2026-07-10")

        account = ra._read(ra.ACCOUNTS_PATH, ra.ACCOUNT_COLUMNS).iloc[0]
        positions = ra._read(ra.POSITIONS_PATH, ra.POSITION_COLUMNS)
        self.assertEqual(first["applied"], 1)
        self.assertEqual(again["applied"], 0)
        self.assertEqual(final["applied"], 1)
        self.assertAlmostEqual(float(account["cash"]), 92_100.0)
        self.assertTrue(positions.empty)
        actions = ra._read(ra.ACTIONS_PATH, ra.ACTION_COLUMNS).set_index("event_id")
        self.assertEqual(actions.loc["coupon", "applied_date"], "2026-07-09")
        self.assertAlmostEqual(float(actions.loc["coupon", "shares"]), 100.0)
        self.assertAlmostEqual(float(actions.loc["coupon", "cash_amount"]), 100.0)
        self.assertEqual(actions.loc["default", "applied_date"], "2026-07-10")
        self.assertAlmostEqual(float(actions.loc["default", "cash_amount"]), 2_000.0)

    def test_duplicate_corporate_action_id_is_paid_only_once(self):
        self._write_state(cash=90_000.0, shares=100)
        duplicate = {
            "event_id": "coupon", "date": "2026-07-09", "strategy": "s",
            "bond_code": "110001", "event_type": "COUPON", "cash_per_share": 1.0,
            "status": "PLANNED", "notes": "net cash", "applied_at": "",
        }
        ra._write(ra.ACTIONS_PATH, pd.DataFrame([duplicate, duplicate]), ra.ACTION_COLUMNS)

        result = ra.apply_corporate_actions("2026-07-09")

        account = ra._read(ra.ACCOUNTS_PATH, ra.ACCOUNT_COLUMNS).iloc[0]
        actions = ra._read(ra.ACTIONS_PATH, ra.ACTION_COLUMNS)
        self.assertEqual(result, {"applied": 1, "failed": 1})
        self.assertEqual(float(account["cash"]), 90_100.0)
        self.assertEqual(set(actions["status"]), {"APPLIED", "FAILED"})
    def test_next_signal_reads_actual_account_weights(self):
        self._write_state(cash=90_000.0, shares=100)
        weights = ra.current_weights("s")
        self.assertAlmostEqual(float(weights["110001"]), 0.1)
    def test_snapshot_from_panel_marks_nav_without_orders(self):
        self._write_state(cash=90_000.0, shares=100)
        daily = ra.DATA_DIR / "daily"
        daily.mkdir(parents=True)
        pd.DataFrame([
            {"date": "2026-07-08", "bond_code": "110001", "bond_price": 100.0},
            {"date": "2026-07-09", "bond_code": "110001", "bond_price": 105.0},
        ]).to_csv(daily / "double_low_panel.csv", index=False)

        marked = ra.snapshot_from_panel("2026-07-09")

        self.assertEqual(marked.iloc[0]["date"], "2026-07-09")
        self.assertAlmostEqual(float(marked.iloc[0]["nav"]), 100_500.0)
        nav = ra._read(ra.NAV_PATH, ra.NAV_COLUMNS)
        self.assertEqual(nav.iloc[-1]["source"], "PANEL_CLOSE")
        position = ra._read(ra.POSITIONS_PATH, ra.POSITION_COLUMNS).iloc[0]
        self.assertEqual(position["updated_at"], "2026-07-08")
        self.assertEqual(position["valuation_at"], "2026-07-09")

    def test_stale_panel_mark_keeps_its_actual_valuation_date(self):
        self._write_state(cash=90_000.0, shares=100)
        daily = ra.DATA_DIR / "daily"
        daily.mkdir(parents=True)
        pd.DataFrame([
            {"date": "2026-07-08", "bond_code": "110001", "bond_price": 100.0},
            {"date": "2026-07-09", "bond_code": "110002", "bond_price": 105.0},
        ]).to_csv(daily / "double_low_panel.csv", index=False)

        marked = ra.snapshot_from_panel("2026-07-09")

        self.assertEqual(marked.iloc[0]["date"], "2026-07-09")
        position = ra._read(ra.POSITIONS_PATH, ra.POSITION_COLUMNS).iloc[0]
        self.assertEqual(position["valuation_at"], "2026-07-08")

    def test_migration_day_snapshot_does_not_apply_corporate_action(self):
        self._write_state(cash=90_000.0, shares=100)
        daily = ra.DATA_DIR / "daily"
        daily.mkdir(parents=True)
        pd.DataFrame([{
            "date": "2026-07-09", "bond_code": "110001", "bond_price": 100.0,
        }]).to_csv(daily / "double_low_panel.csv", index=False)
        ra._write(ra.NAV_PATH, pd.DataFrame([{
            "date": "2026-07-09", "strategy": "s", "nav": 100_000.0,
            "cash": 90_000.0, "market_value": 10_000.0,
            "source": "MIGRATED_WEIGHT_SNAPSHOT",
        }]), ra.NAV_COLUMNS)
        ra._write(ra.ACTIONS_PATH, pd.DataFrame([{
            "event_id": "coupon", "date": "2026-07-09", "strategy": "s",
            "bond_code": "110001", "event_type": "COUPON", "cash_per_share": 1.0,
            "status": "PLANNED", "notes": "net cash", "applied_at": "",
        }]), ra.ACTION_COLUMNS)

        marked = ra.snapshot_from_panel("2026-07-09")

        account = ra._read(ra.ACCOUNTS_PATH, ra.ACCOUNT_COLUMNS).iloc[0]
        action = ra._read(ra.ACTIONS_PATH, ra.ACTION_COLUMNS).iloc[0]
        self.assertEqual(marked.iloc[0]["source"], "MIGRATED_WEIGHT_SNAPSHOT")
        self.assertEqual(float(account["cash"]), 90_000.0)
        self.assertEqual(action["status"], "PLANNED")
    def test_nan_book_price_does_not_fall_back_to_last(self):
        market, execution, source = ra._quote_price(
            "BUY", {"sell": float("nan"), "trade": 101.2}, "SPOT",
        )
        self.assertIsNone(market)
        self.assertIsNone(execution)
        self.assertEqual(source, "none")

    def test_crossed_book_is_not_executable(self):
        market, execution, source = ra._quote_price(
            "BUY", {"buy": 101.3, "sell": 101.2, "trade": 101.2}, "SPOT",
        )
        self.assertIsNone(market)
        self.assertIsNone(execution)
        self.assertEqual(source, "crossed_book")

    @staticmethod
    def _order(order_id, code, action, shares, target_weight):
        return {
            "order_id": order_id, "signal_date": "2026-07-08", "strategy": "s",
            "bond_code": code, "bond_name": code, "action": action,
            "planned_price": 100.0, "current_shares": 0, "target_shares": shares,
            "target_weight": target_weight, "planned_shares": shares,
            "remaining_shares": shares, "attempts": 0, "last_attempt_date": "",
            "status": "PLANNED", "last_reason": "", "created_at": "2026-07-08",
            "updated_at": "2026-07-08",
        }


if __name__ == "__main__":
    unittest.main()
