from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.backtest.engine import run_backtest
from src.backtest.trading_rules import ZERO_COST_RULES
from src.data.fetch_corporate_action_history import EVENT_COLUMNS


def _frames(periods=8):
    idx = pd.date_range("2024-01-01", periods=periods, freq="B")
    cols = ["110001", "110002"]
    score = pd.DataFrame({"110001": 1.0, "110002": 2.0}, index=idx)
    open_px = pd.DataFrame(100.0, index=idx, columns=cols)
    close = pd.DataFrame(100.0, index=idx, columns=cols)
    weights = pd.DataFrame(np.nan, index=idx, columns=cols)
    return idx, score, open_px, close, weights


def _event(**overrides):
    row = {column: "" for column in EVENT_COLUMNS}
    row.update({
        "event_id": "e1",
        "announcement_id": "a1",
        "bond_code": "110001",
        "event_type": "OFFICIAL_REDEEM",
        "action": "EXIT_BLOCK_BUY",
        "known_at": "2024-01-02",
        "match_state": "MATCHED",
        "status": "ACTIVE",
    })
    row.update(overrides)
    return pd.DataFrame([row], columns=EVENT_COLUMNS)


class CorporateActionsBacktestTest(unittest.TestCase):
    def test_formal_event_exits_on_next_trading_day_without_waiting_for_rebalance(self):
        _idx, score, open_px, close, weights = _frames()
        weights.loc[pd.Timestamp("2024-01-05")] = [1.0, 0.0]
        actions = _event(known_at="2024-01-08")

        result = run_backtest(
            score, open_px, close, freq="W", target_weight_wide=weights,
            rules=ZERO_COST_RULES, initial_capital=100_000, freeze_targets=True,
            corporate_actions=actions,
        )

        sells = [t for t in result.trades if t["side"] == "sell"]
        self.assertEqual(len(sells), 1)
        self.assertEqual(sells[0]["date"], "2024-01-09")
        self.assertEqual(sells[0]["reason"], "corporate_action_exit")
        self.assertIn(
            "corporate_action_exit_executed",
            {e.get("event") for e in result.risk_log},
        )

    def test_suspended_corporate_exit_retries_next_trading_day(self):
        _idx, score, open_px, close, weights = _frames()
        weights.loc[pd.Timestamp("2024-01-05")] = [1.0, 0.0]
        open_px.loc[pd.Timestamp("2024-01-09"), "110001"] = np.nan
        actions = _event(known_at="2024-01-08")

        result = run_backtest(
            score, open_px, close, freq="W", target_weight_wide=weights,
            rules=ZERO_COST_RULES, initial_capital=100_000, freeze_targets=True,
            corporate_actions=actions,
        )

        sells = [t for t in result.trades if t["side"] == "sell"]
        self.assertEqual(sells[0]["date"], "2024-01-10")
        self.assertIn(
            "corporate_action_suspended",
            {e.get("reason") for e in result.exec_log},
        )

    def test_custom_weight_is_permanently_blocked_after_event_start(self):
        _idx, score, open_px, close, weights = _frames()
        weights.loc[pd.Timestamp("2024-01-05")] = [1.0, 0.0]
        actions = _event(known_at="2024-01-04")

        result = run_backtest(
            score, open_px, close, freq="W", target_weight_wide=weights,
            rules=ZERO_COST_RULES, initial_capital=100_000, freeze_targets=True,
            corporate_actions=actions,
        )

        self.assertFalse(result.trades)
        self.assertEqual(result.params["corporate_action_exits"], 1)

    def test_explicit_cash_settlement_uses_amount_once(self):
        _idx, score, open_px, close, weights = _frames()
        weights.loc[pd.Timestamp("2024-01-05")] = [1.0, 0.0]
        cash_event = _event(
            event_id="cash1",
            action="CASH_SETTLE",
            event_type="OFFICIAL_MATURITY_REDEMPTION",
            known_at="",
            effective_date="2024-01-09",
            cash_per_bond="108.0",
        )

        result = run_backtest(
            score, open_px, close, freq="W", target_weight_wide=weights,
            rules=ZERO_COST_RULES, initial_capital=100_000, freeze_targets=True,
            corporate_actions=cash_event,
        )

        self.assertIn(
            "corporate_action_cash_settled",
            {e.get("event") for e in result.risk_log},
        )
        self.assertGreater(float(result.nav.iloc[-1]), 1.07)

    def test_corporate_exit_takes_priority_over_same_day_stop_loss(self):
        _idx, score, open_px, close, weights = _frames()
        weights.loc[pd.Timestamp("2024-01-05")] = [1.0, 0.0]
        close.loc[pd.Timestamp("2024-01-08"), "110001"] = 80.0
        actions = _event(known_at="2024-01-08")

        result = run_backtest(
            score, open_px, close, freq="W", target_weight_wide=weights,
            rules=ZERO_COST_RULES, initial_capital=100_000, freeze_targets=True,
            stop_loss_pct=0.10, corporate_actions=actions,
        )

        sells = [t for t in result.trades if t["side"] == "sell"]
        self.assertEqual(len(sells), 1)
        self.assertEqual(sells[0]["date"], "2024-01-09")
        self.assertEqual(sells[0]["reason"], "corporate_action_exit")

    def test_terminal_cash_settlement_blocks_later_custom_weight_buy(self):
        _idx, score, open_px, close, weights = _frames(periods=15)
        weights.loc[pd.Timestamp("2024-01-05")] = [1.0, 0.0]
        weights.loc[pd.Timestamp("2024-01-12")] = [1.0, 0.0]
        cash_event = _event(
            event_id="cash1",
            action="CASH_SETTLE",
            event_type="OFFICIAL_MATURITY_REDEMPTION",
            known_at="",
            effective_date="2024-01-09",
            cash_per_bond="108.0",
        )

        result = run_backtest(
            score, open_px, close, freq="W", target_weight_wide=weights,
            rules=ZERO_COST_RULES, initial_capital=100_000, freeze_targets=True,
            corporate_actions=cash_event,
        )

        buys = [t for t in result.trades if t["side"] == "buy"]
        self.assertEqual(len(buys), 1)
        self.assertEqual(buys[0]["date"], "2024-01-08")

    def test_coupon_like_cash_settle_is_ignored_instead_of_clearing_position(self):
        _idx, score, open_px, close, weights = _frames()
        weights.loc[pd.Timestamp("2024-01-05")] = [1.0, 0.0]
        coupon = _event(
            event_id="coupon",
            action="CASH_SETTLE",
            event_type="OFFICIAL_COUPON",
            known_at="",
            effective_date="2024-01-09",
            cash_per_bond="1.0",
        )

        result = run_backtest(
            score, open_px, close, freq="W", target_weight_wide=weights,
            rules=ZERO_COST_RULES, initial_capital=100_000, freeze_targets=True,
            corporate_actions=coupon,
        )

        self.assertNotIn(
            "corporate_action_cash_settled",
            {e.get("event") for e in result.risk_log},
        )
        self.assertEqual(len([t for t in result.trades if t["side"] == "sell"]), 0)


if __name__ == "__main__":
    unittest.main()
