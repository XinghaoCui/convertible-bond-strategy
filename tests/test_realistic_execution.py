import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.backtest.engine import run_backtest
from src.backtest.trading_rules import CBTradingRules, ZERO_COST_RULES


def _frames(periods=25):
    idx = pd.date_range("2024-01-01", periods=periods, freq="B")
    cols = ["A", "B"]
    score = pd.DataFrame(1.0, index=idx, columns=cols)
    open_px = pd.DataFrame(100.0, index=idx, columns=cols)
    close = pd.DataFrame(100.0, index=idx, columns=cols)
    weights = pd.DataFrame(np.nan, index=idx, columns=cols)
    return idx, score, open_px, close, weights


class FrozenTargetRetryTest(unittest.TestCase):
    def test_suspended_target_is_not_substituted_and_retries_next_day(self):
        idx, score, open_px, close, weights = _frames()
        weights.loc[pd.Timestamp("2024-01-05")] = [1.0, 0.0]
        open_px.loc[pd.Timestamp("2024-01-08"), "A"] = np.nan
        result = run_backtest(
            score, open_px, close, freq="W", target_weight_wide=weights,
            rules=ZERO_COST_RULES, initial_capital=100_000,
            freeze_targets=True, retry_unfilled_days=2,
        )
        buys = [t for t in result.trades if t["side"] == "buy"]
        self.assertEqual([t["bond"] for t in buys], ["A"])
        self.assertEqual(buys[0]["date"], "2024-01-09")
        self.assertIn("suspended", {e["reason"] for e in result.exec_log})
        self.assertNotIn("B", {t["bond"] for t in result.trades})

    def test_retry_only_touches_unresolved_bond(self):
        idx, score, open_px, close, weights = _frames()
        weights.loc[pd.Timestamp("2024-01-05")] = [0.5, 0.5]
        open_px.loc[pd.Timestamp("2024-01-08"), "A"] = np.nan
        open_px.loc[pd.Timestamp("2024-01-09"), "B"] = 120.0
        close.loc[pd.Timestamp("2024-01-09"), "B"] = 120.0

        result = run_backtest(
            score, open_px, close, freq="W", target_weight_wide=weights,
            rules=ZERO_COST_RULES, initial_capital=100_000,
            freeze_targets=True, retry_unfilled_days=2,
        )

        retry_day = [t for t in result.trades if t["date"] == "2024-01-09"]
        self.assertEqual([t["bond"] for t in retry_day], ["A"])
        scheduled = [e for e in result.risk_log
                     if e.get("event") == "rebalance_retry_scheduled"]
        self.assertEqual(scheduled[0]["bonds"], ["A"])


class ExecutionVolumeTimingTest(unittest.TestCase):
    def test_open_capacity_uses_previous_completed_day_volume(self):
        from src.backtest.realistic import execution_wides

        idx = pd.to_datetime(["2024-01-02", "2024-01-03"])
        open_px = pd.DataFrame({"A": [100.0, 100.0]}, index=idx)
        close = open_px.copy()
        panel = pd.DataFrame({
            "date": idx,
            "bond_code": ["A", "A"],
            "volume": [100.0, 999.0],
        })
        with patch("src.backtest.realistic.load_all", return_value=panel):
            volume, _, _ = execution_wides(open_px, close)

        self.assertTrue(np.isnan(volume.loc[idx[0], "A"]))
        self.assertEqual(volume.loc[idx[1], "A"], 100.0)


class SlippageCalibrationTest(unittest.TestCase):
    def test_legacy_last_fallback_rows_are_ignored_and_quotes_are_deduped(self):
        from src.backtest import realistic

        idx = pd.to_datetime(["2026-07-06"])
        open_wide = pd.DataFrame({"110001": [100.0], "110002": [100.0]}, index=idx)
        with tempfile.TemporaryDirectory() as td:
            old_dir = realistic.DATA_DIR
            realistic.DATA_DIR = Path(td)
            paper = realistic.DATA_DIR / "paper"
            paper.mkdir(parents=True)
            pd.DataFrame([
                {"execution_date": "2026-07-06", "bond_code": "110001",
                 "action": "BUY", "actual_price": 101.0, "status": "FILLED",
                 "notes": "AUTO_SPOT(ask@09:35:00)"},
                {"execution_date": "2026-07-06", "bond_code": "110001",
                 "action": "BUY", "actual_price": 101.0, "status": "FILLED",
                 "notes": "AUTO_SPOT(ask@09:35:00)"},
                {"execution_date": "2026-07-06", "bond_code": "110002",
                 "action": "SELL", "actual_price": 99.0, "status": "FILLED",
                 "notes": "AUTO_SPOT(last@09:35:00)"},
            ]).to_csv(paper / "trades.csv", index=False)
            try:
                out = realistic.calibrate_spot_slippage(open_wide, fallback_bps=1.0)
            finally:
                realistic.DATA_DIR = old_dir

        self.assertEqual(out["raw_n"], 2)
        self.assertEqual(out["unique_n"], 1)
        self.assertEqual(out["n"], 1)
        self.assertEqual(out["median_bps"], 100.0)

    def test_realistic_fills_are_preferred_when_available(self):
        from src.backtest import realistic

        idx = pd.to_datetime(["2026-07-06"])
        open_wide = pd.DataFrame({"110001": [100.0]}, index=idx)
        with tempfile.TemporaryDirectory() as td:
            old_dir = realistic.DATA_DIR
            realistic.DATA_DIR = Path(td)
            paper = realistic.DATA_DIR / "paper"
            paper.mkdir(parents=True)
            pd.DataFrame([
                {"execution_date": "2026-07-06", "bond_code": "110001",
                 "action": "BUY", "actual_price": 110.0, "status": "FILLED",
                 "notes": "AUTO_SPOT(ask@09:35:00)"},
            ]).to_csv(paper / "trades.csv", index=False)
            pd.DataFrame([
                {"execution_date": "2026-07-06", "bond_code": "110001",
                 "action": "BUY", "price": 101.0, "price_source": "ask",
                 "status": "FILLED", "notes": "REALISTIC_PAPER_SPOT"},
            ]).to_csv(paper / "fills_realistic.csv", index=False)
            try:
                out = realistic.calibrate_spot_slippage(open_wide, fallback_bps=1.0)
            finally:
                realistic.DATA_DIR = old_dir

        self.assertIn("realistic_account", out["note"])
        self.assertEqual(out["median_bps"], 100.0)


class SellFirstCashConstraintTest(unittest.TestCase):
    def test_rotation_sells_before_buy_and_cash_never_negative(self):
        idx, score, open_px, close, weights = _frames()
        weights.loc[pd.Timestamp("2024-01-05")] = [1.0, 0.0]
        weights.loc[pd.Timestamp("2024-01-12")] = [0.0, 1.0]
        result = run_backtest(
            score, open_px, close, freq="W", target_weight_wide=weights,
            rules=ZERO_COST_RULES, initial_capital=100_000,
            freeze_targets=True,
        )
        day = [t for t in result.trades if t["date"] == "2024-01-15"]
        self.assertEqual([t["side"] for t in day], ["sell", "buy"])
        self.assertGreaterEqual(float(result.cash_ledger.min()), -1e-12)


class RealLotTest(unittest.TestCase):
    def test_hundred_thousand_account_rounds_to_ten_bond_lots(self):
        idx, score, open_px, close, weights = _frames()
        open_px["A"] = 123.0
        close["A"] = 123.0
        weights.loc[pd.Timestamp("2024-01-05")] = [0.05, 0.0]
        rules = CBTradingRules(
            commission_rate=0.0, exchange_fee_rate=0.0,
            regulatory_fee_rate=0.0, slippage_bps=0.0,
            min_lot=10,
        )
        result = run_backtest(
            score, open_px, close, freq="W", target_weight_wide=weights,
            rules=rules, initial_capital=100_000, freeze_targets=True,
        )
        buy = next(t for t in result.trades if t["side"] == "buy")
        real_bonds = buy["shares"] * 100_000
        self.assertEqual(real_bonds, 40.0)
        self.assertEqual(real_bonds % 10, 0.0)


class DistressTerminalTest(unittest.TestCase):
    def test_low_terminal_price_can_use_zero_recovery_stress(self):
        idx, score, open_px, close, weights = _frames(periods=35)
        open_px["A"] = 50.0
        close["A"] = 50.0
        close.loc[idx[7]:, "A"] = np.nan
        open_px.loc[idx[7]:, "A"] = np.nan
        weights.loc[pd.Timestamp("2024-01-05")] = [1.0, 0.0]
        result = run_backtest(
            score, open_px, close, freq="W", target_weight_wide=weights,
            rules=ZERO_COST_RULES, initial_capital=100_000,
            freeze_targets=True, terminal_value_policy="distress_zero",
            distress_terminal_threshold=90.0, distress_recovery_pct=0.0,
        )
        events = [e for e in result.risk_log
                  if e.get("event") == "distress_terminal_settled"]
        self.assertTrue(events)
        self.assertEqual(events[0]["settlement_price"], 0.0)


if __name__ == "__main__":
    unittest.main()
