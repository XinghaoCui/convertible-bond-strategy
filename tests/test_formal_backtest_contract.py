from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src.backtest.formal_contract import (
    FORMAL_BACKTEST_CONTRACT,
    formal_backtest_kwargs,
    load_terminal_gate,
)
from src.data.audit_terminal_evidence import (
    TERMINAL_MANIFEST_SEMANTIC_HASH_VERSION,
    terminal_manifest_semantic_sha256,
)


class FormalBacktestContractTest(unittest.TestCase):
    def test_canonical_kwargs_are_complete_and_fail_closed(self):
        index = pd.to_datetime(["2024-01-05"])
        eligible = pd.DataFrame({"110001": [True]}, index=index)
        builder = object()
        actions = pd.DataFrame()
        recovery = pd.DataFrame()
        last_trade = {"110001": pd.Timestamp("2024-01-05")}

        kwargs = formal_backtest_kwargs(
            eligible_wide=eligible,
            target_weight_builder=builder,
            corporate_actions=actions,
            account_dependent_recovery=recovery,
            last_trade_date=last_trade,
        )

        self.assertEqual(kwargs["n_hold"], 20)
        self.assertEqual(kwargs["freq"], "W")
        self.assertEqual(kwargs["cost_bps"], 10.0)
        self.assertEqual(kwargs["buffer_mult"], 2.0)
        self.assertTrue(kwargs["freeze_targets"])
        self.assertEqual(kwargs["terminal_value_policy"], "freeze")
        self.assertEqual(kwargs["terminal_evidence_mode"], "strict")
        self.assertEqual(kwargs["terminal_account_capital_cny"], 100_000)
        self.assertIs(kwargs["eligible_wide"], eligible)
        self.assertIs(kwargs["target_weight_builder"], builder)
        self.assertIs(kwargs["corporate_actions"], actions)
        self.assertIs(kwargs["account_dependent_recovery"], recovery)
        self.assertIs(kwargs["last_trade_date"], last_trade)

        self.assertEqual(
            FORMAL_BACKTEST_CONTRACT["one_way_cost_bps"], kwargs["cost_bps"],
        )
        self.assertEqual(
            FORMAL_BACKTEST_CONTRACT["terminal_evidence_mode"],
            kwargs["terminal_evidence_mode"],
        )
        self.assertFalse(FORMAL_BACKTEST_CONTRACT["executable_account"])
        self.assertEqual(
            FORMAL_BACKTEST_CONTRACT["account_model"],
            "continuous_weight_research_path",
        )

    def test_terminal_gate_rejects_blocked_all_market_audit(self):
        with tempfile.TemporaryDirectory() as td:
            redemption = Path(td) / "redemption"
            redemption.mkdir()
            (redemption / "terminal_evidence_gap_manifest.json").write_text(
                json.dumps({"gate_status": "BLOCKED_TERMINAL_DATA"}),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(RuntimeError, "not READY"):
                load_terminal_gate(
                    pd.DatetimeIndex(["2024-01-05"]),
                    data_dir=Path(td),
                )

    def test_terminal_gate_requires_hash_bound_ready_rows(self):
        with tempfile.TemporaryDirectory() as td:
            redemption = Path(td) / "redemption"
            redemption.mkdir()
            csv_path = redemption / "terminal_evidence_gap_manifest.csv"
            pd.DataFrame([{
                "bond_code": "110001",
                "research_status": "READY",
            }]).to_csv(csv_path, index=False, encoding="utf-8-sig")
            csv_hash = hashlib.sha256(csv_path.read_bytes()).hexdigest()
            payload = {
                "gate_status": "READY",
                "official_universe_binding_status": "BOUND",
                "coverage_blocker_count": 0,
                "verified_cash_sidecar_loaded": True,
                "manifest_csv": str(csv_path),
                "manifest_csv_sha256": csv_hash,
                "manifest_semantic_hash_version": (
                    TERMINAL_MANIFEST_SEMANTIC_HASH_VERSION
                ),
                "manifest_semantic_sha256": (
                    terminal_manifest_semantic_sha256(csv_path)
                ),
                "manifest_row_count": 1,
                "market_cutoff": "2024-01-05",
            }
            (redemption / "terminal_evidence_gap_manifest.json").write_text(
                json.dumps(payload), encoding="utf-8",
            )

            cash_path = redemption / "terminal_verified_cash_events.csv"
            cash_path.write_text("event_id\n", encoding="utf-8")
            (redemption / "terminal_verified_cash_events.json").write_text(
                json.dumps({
                    "output_path": str(cash_path),
                    "event_count": 0,
                }),
                encoding="utf-8",
            )
            with patch(
                "src.data.corporate_actions.load_history",
                return_value=pd.DataFrame({"event_id": []}),
            ):
                loaded = load_terminal_gate(
                    pd.DatetimeIndex(["2024-01-05"]),
                    data_dir=Path(td),
                )
            self.assertEqual(loaded["gate_status"], "READY")

            frame = pd.read_csv(csv_path)
            frame.loc[0, "research_status"] = "BLOCKED_TERMINAL_DATA"
            frame.to_csv(csv_path, index=False, encoding="utf-8-sig")
            payload["manifest_csv_sha256"] = hashlib.sha256(
                csv_path.read_bytes()
            ).hexdigest()
            payload["manifest_semantic_sha256"] = (
                terminal_manifest_semantic_sha256(csv_path)
            )
            (redemption / "terminal_evidence_gap_manifest.json").write_text(
                json.dumps(payload), encoding="utf-8",
            )
            with self.assertRaisesRegex(RuntimeError, "unresolved"):
                load_terminal_gate(
                    pd.DatetimeIndex(["2024-01-05"]),
                    data_dir=Path(td),
                )

    def test_terminal_gate_recomputes_semantic_hash_and_requires_cash_pair(self):
        with tempfile.TemporaryDirectory() as td:
            redemption = Path(td) / "redemption"
            redemption.mkdir()
            csv_path = redemption / "terminal_evidence_gap_manifest.csv"
            pd.DataFrame([{
                "bond_code": "110001",
                "research_status": "READY",
            }]).to_csv(csv_path, index=False, encoding="utf-8-sig")
            payload = {
                "gate_status": "READY",
                "official_universe_binding_status": "BOUND",
                "coverage_blocker_count": 0,
                "verified_cash_sidecar_loaded": True,
                "manifest_csv": str(csv_path),
                "manifest_csv_sha256": hashlib.sha256(
                    csv_path.read_bytes()
                ).hexdigest(),
                "manifest_semantic_hash_version": (
                    TERMINAL_MANIFEST_SEMANTIC_HASH_VERSION
                ),
                "manifest_semantic_sha256": "a" * 64,
                "manifest_row_count": 1,
                "market_cutoff": "2024-01-05",
            }
            json_path = redemption / "terminal_evidence_gap_manifest.json"
            json_path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "semantic fingerprint"):
                load_terminal_gate(
                    pd.DatetimeIndex(["2024-01-05"]),
                    data_dir=Path(td),
                )

            payload["manifest_semantic_sha256"] = (
                terminal_manifest_semantic_sha256(csv_path)
            )
            json_path.write_text(json.dumps(payload), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "sidecar is missing"):
                load_terminal_gate(
                    pd.DatetimeIndex(["2024-01-05"]),
                    data_dir=Path(td),
                )


if __name__ == "__main__":
    unittest.main()
