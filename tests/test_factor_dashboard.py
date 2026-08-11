from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from src.reports import factor_dashboard as dashboard


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def _balance_fixture(root: Path) -> dict[str, Path]:
    direct_observations = root / "direct_observations.csv"
    direct_observations.write_text(
        "bond_code,outstanding_balance_yuan\n110001,100000000\n",
        encoding="utf-8",
    )
    composite = root / "composite.csv"
    composite.write_text(
        "bond_code,outstanding_balance_yuan\n110001,100000000\n",
        encoding="utf-8",
    )
    direct_audit = root / "direct_audit.json"
    _write_json(direct_audit, {
        "audit_version": dashboard.DIRECT_AUDIT_VERSION,
        "data_gate_pass": True,
    })
    composite_audit = root / "composite_audit.json"
    _write_json(composite_audit, {
        "run_id": "run-1",
        "audit_version": dashboard.COMPOSITE_AUDIT_VERSION,
        "data_gate_pass": True,
        "outputs_published": True,
        "checks": {"all_inputs_current": True, "quarantine_preserved": True},
        "input_fingerprint": {
            str(direct_audit.resolve()): _sha256(direct_audit),
            str(direct_observations.resolve()): _sha256(direct_observations),
        },
        "output_fingerprint": {"composite": _sha256(composite)},
    })
    signal_audit = root / "signal_audit.json"
    phases = {
        name: {"gate_pass": True, "factor_usable_coverage": 0.85}
        for name, _start, _end in dashboard.BALANCE_PHASES
    }
    _write_json(signal_audit, {
        "audit_version": dashboard.SIGNAL_AVAILABILITY_AUDIT_VERSION,
        "data_gate_pass": True,
        "data_status": "DATA_READY_PENDING_IC",
        "composite_run_id": "run-1",
        "input_fingerprint": {
            "composite_sha256": _sha256(composite),
            "composite_audit_sha256": _sha256(composite_audit),
        },
        "phases": phases,
    })
    return {
        "direct_audit_path": direct_audit,
        "direct_observations_path": direct_observations,
        "composite_path": composite,
        "composite_audit_path": composite_audit,
        "signal_audit_path": signal_audit,
    }


class DynamicBalanceGateTest(unittest.TestCase):
    def test_all_current_audits_and_three_phases_can_reach_pending_ic(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = _balance_fixture(Path(tmp))
            result = dashboard._dynamic_balance_gate(**paths)

        self.assertTrue(result["data_gate_pass"])
        self.assertEqual(result["status"], "DATA_READY_PENDING_IC")
        self.assertEqual(result["failed_checks"], [])

    def test_stale_direct_audit_hash_blocks_factor(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = _balance_fixture(Path(tmp))
            direct = json.loads(paths["direct_audit_path"].read_text(encoding="utf-8"))
            direct["generated_at"] = "later-but-not-rebound"
            _write_json(paths["direct_audit_path"], direct)
            result = dashboard._dynamic_balance_gate(**paths)

        self.assertFalse(result["data_gate_pass"])
        self.assertEqual(result["status"], "WAIT_DATA")
        self.assertIn(
            "direct_audit_hash_current_in_composite", result["failed_checks"],
        )

    def test_any_phase_below_coverage_floor_blocks_factor(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = _balance_fixture(Path(tmp))
            signal = json.loads(paths["signal_audit_path"].read_text(encoding="utf-8"))
            signal["data_gate_pass"] = False
            development = signal["phases"]["development_2018_2022"]
            development["gate_pass"] = False
            development["factor_usable_coverage"] = 0.799
            _write_json(paths["signal_audit_path"], signal)
            result = dashboard._dynamic_balance_gate(**paths)

        self.assertFalse(result["data_gate_pass"])
        self.assertIn("development_coverage", result["failed_checks"])

    def test_malformed_phase_coverage_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths = _balance_fixture(Path(tmp))
            signal = json.loads(paths["signal_audit_path"].read_text(encoding="utf-8"))
            signal["phases"]["development_2018_2022"][
                "factor_usable_coverage"
            ] = "not-a-number"
            _write_json(paths["signal_audit_path"], signal)

            result = dashboard._dynamic_balance_gate(**paths)

        self.assertFalse(result["data_gate_pass"])
        self.assertEqual(result["status"], "WAIT_DATA")
        self.assertIn("development_coverage", result["failed_checks"])

    def test_wait_data_never_reads_composite_factor_rows(self):
        index = pd.to_datetime(["2024-01-05"])
        raw = pd.DataFrame({"110001": [100.0]}, index=index)
        gate = {"data_gate_pass": False}
        with patch.object(dashboard.pd, "read_csv") as read_csv:
            with self.assertRaisesRegex(RuntimeError, "WAIT_DATA"):
                dashboard.build_balance_factor_wide(
                    raw, index, list(index), gate, composite_path=Path("unused.csv"),
                )
        read_csv.assert_not_called()


class FormalAccountContractTest(unittest.TestCase):
    def setUp(self):
        self.index = pd.to_datetime(["2024-01-05", "2024-01-08", "2024-01-09"])
        self.raw = pd.DataFrame(
            {"110001": [100.0, 99.0, 98.0]}, index=self.index,
        )
        self.eligible = pd.DataFrame(True, index=self.index, columns=self.raw.columns)
        self.actions = pd.DataFrame([{"event_id": "event-1"}])
        self.recovery = pd.DataFrame([{"bond_code": "110001"}])
        self.last_trade = {"110001": pd.Timestamp("2024-01-09")}
        self.terminal = {
            "corporate_actions": self.actions,
            "account_dependent_recovery": self.recovery,
            "last_trade_date": self.last_trade,
        }

    def test_strict_account_matches_main_dashboard_execution_contract(self):
        result = SimpleNamespace(
            nav=pd.Series([1.0, 1.01, 1.02], index=self.index),
            turnover=pd.Series([0.0, 0.1, 0.0], index=self.index),
        )
        builder = object()
        with (
            patch.object(dashboard, "run_cb_backtest", return_value=result) as run_bt,
            patch.object(
                dashboard,
                "compute_metrics",
                return_value={"cagr_pct": 10.0, "sharpe": 1.0},
            ),
        ):
            record, nav = dashboard._run_account_guarded(
                raw=self.raw,
                open_wide=self.raw,
                close_wide=self.raw,
                eligible=self.eligible,
                builder=builder,
                terminal_context=self.terminal,
                benchmark=None,
                input_fingerprints={},
                gates={},
                ic={"status": "COMPUTED", "phases": {}},
            )

        self.assertEqual(record["status"], "TESTED")
        self.assertIsNotNone(nav)
        call = run_bt.call_args
        self.assertEqual(call.kwargs["freq"], "W")
        self.assertEqual(call.kwargs["n_hold"], 20)
        self.assertEqual(call.kwargs["buffer_mult"], 2.0)
        self.assertEqual(call.kwargs["cost_bps"], 10.0)
        self.assertTrue(call.kwargs["freeze_targets"])
        self.assertIs(call.kwargs["target_weight_builder"], builder)
        self.assertIs(call.kwargs["eligible_wide"], self.eligible)
        self.assertIs(call.kwargs["corporate_actions"], self.actions)
        self.assertIs(call.kwargs["account_dependent_recovery"], self.recovery)
        self.assertIs(call.kwargs["last_trade_date"], self.last_trade)
        self.assertEqual(call.kwargs["terminal_account_capital_cny"], 100_000)
        self.assertEqual(call.kwargs["terminal_value_policy"], "freeze")
        self.assertEqual(call.kwargs["terminal_evidence_mode"], "strict")

    def test_any_strict_path_error_discards_metrics_and_nav(self):
        with patch.object(
            dashboard,
            "run_cb_backtest",
            side_effect=RuntimeError("terminal evidence missing"),
        ):
            record, nav = dashboard._run_account_guarded(
                raw=self.raw,
                open_wide=self.raw,
                close_wide=self.raw,
                eligible=self.eligible,
                builder=object(),
                terminal_context=self.terminal,
                benchmark=None,
                input_fingerprints={"x": "y"},
                gates={},
                ic={"status": "COMPUTED", "phases": {}},
            )

        self.assertEqual(record["status"], "BLOCKED_TERMINAL_OR_BACKTEST")
        self.assertEqual(record["metrics"], {})
        self.assertEqual(record["per_year_drawdown"], {})
        self.assertEqual(record["nav"], [])
        self.assertIsNone(nav)
        self.assertFalse(record["gates"]["strategy_terminal_path"]["passed"])

    def test_single_factor_builder_uses_main_top20_buffer_without_extra_guard(self):
        with patch.object(dashboard, "topn_target_builder", return_value="builder") as topn:
            actual = dashboard._builder_for(
                "double_low",
                {"double_low": self.raw},
                {},
                self.eligible,
            )

        self.assertEqual(actual, "builder")
        self.assertEqual(topn.call_args.kwargs["n"], 20)
        self.assertEqual(topn.call_args.kwargs["buffer_mult"], 2.0)
        self.assertEqual(topn.call_args.kwargs["coverage_floor"], 0)

    def test_factor_universe_cannot_expand_beyond_observed_main_signal(self):
        index = pd.to_datetime(["2024-01-05"])
        raw = pd.DataFrame({"A": [float("nan")], "B": [100.0]}, index=index)
        close = pd.DataFrame({"A": [90.0], "B": [100.0]}, index=index)
        explicit = pd.DataFrame(True, index=index, columns=raw.columns)

        with patch.object(
            dashboard, "main_strategy_eligible", return_value=explicit,
        ):
            eligible = dashboard.build_formal_eligibility(raw, close)

        self.assertFalse(bool(eligible.loc[index[0], "A"]))
        self.assertTrue(bool(eligible.loc[index[0], "B"]))


class PublicationGovernanceTest(unittest.TestCase):
    def test_failed_ic_blocks_single_factor_account(self):
        index = pd.to_datetime(["2024-01-05", "2024-01-08"])
        wide = pd.DataFrame({"110001": [1.0, 2.0]}, index=index)
        signals = {
            name: wide for name in (
                "double_low", "low_premium", "cb_lowvol_60",
                "deep_value", "cb_amihud_120",
            )
        }
        legs = {"low_premium": wide, "cb_lowvol": wide, "debt_floor": wide}
        dynamic_gate = {
            "data_gate_pass": False,
            "status": "WAIT_DATA",
            "failed_checks": ["direct_data_gate"],
            "input_fingerprints": {},
        }
        tested = {
            "status": "TESTED", "reason": "",
            "terminal_policy": dict(dashboard.BACKTEST_CONTRACT),
            "input_fingerprints": {}, "gates": {},
            "metrics": {"cagr_pct": 1.0}, "per_year_drawdown": {},
            "nav": [{"date": "2024-01-05", "value": 1.0}],
            "ic": {"status": "COMPUTED", "phases": {}},
        }
        ic_results = {
            name: {"status": "COMPUTED", "phases": {}}
            for name in signals
        }
        ic_results["double_low"] = {
            "status": "BLOCKED_IC_ERROR", "phases": {},
        }

        with (
            patch.object(dashboard, "_terminal_artifact_fingerprints", return_value={}),
            patch.object(dashboard, "_factor_input_fingerprints", return_value={}),
            patch.object(dashboard, "_builder_for", return_value=object()) as builder_for,
            patch.object(
                dashboard, "_run_account_guarded",
                return_value=(tested, pd.Series([1.0, 1.01], index=index)),
            ) as account_runner,
        ):
            records, _navs = dashboard.compute_factor_records(
                raw=wide, open_wide=wide, close_wide=wide,
                eligible=wide.notna(), signals=signals, legs=legs,
                ic_results=ic_results, dynamic_gate=dynamic_gate,
                terminal_context={
                    "corporate_actions": pd.DataFrame(),
                    "account_dependent_recovery": pd.DataFrame(),
                    "last_trade_date": {},
                }, terminal_error=None, benchmark=None,
                common_fingerprints={},
            )

        attempted = [call.args[0] for call in builder_for.call_args_list]
        self.assertNotIn("double_low", attempted)
        self.assertEqual(account_runner.call_count, 5)
        self.assertEqual(records["double_low"]["status"], "BLOCKED_IC_GATE")
        self.assertEqual(records["double_low"]["metrics"], {})
        self.assertEqual(records["double_low"]["nav"], [])

    def test_amihud_and_wait_data_never_reach_account_runner(self):
        index = pd.to_datetime(["2024-01-05", "2024-01-08"])
        wide = pd.DataFrame({"110001": [1.0, 2.0]}, index=index)
        signals = {
            name: wide for name in (
                "double_low", "low_premium", "cb_lowvol_60",
                "deep_value", "cb_amihud_120",
            )
        }
        legs = {
            "low_premium": wide,
            "cb_lowvol": wide,
            "debt_floor": wide,
        }
        dynamic_gate = {
            "data_gate_pass": False,
            "status": "WAIT_DATA",
            "failed_checks": ["direct_data_gate"],
            "input_fingerprints": {},
        }
        tested = {
            "status": "TESTED",
            "reason": "",
            "terminal_policy": dict(dashboard.BACKTEST_CONTRACT),
            "input_fingerprints": {},
            "gates": {},
            "metrics": {"cagr_pct": 1.0},
            "per_year_drawdown": {2024: 0.0},
            "nav": [{"date": "2024-01-05", "value": 1.0}],
            "ic": {"status": "NOT_APPLICABLE", "phases": {}},
        }
        with (
            patch.object(dashboard, "_terminal_artifact_fingerprints", return_value={}),
            patch.object(dashboard, "_factor_input_fingerprints", return_value={}),
            patch.object(dashboard, "_builder_for", return_value=object()) as builder_for,
            patch.object(
                dashboard,
                "_run_account_guarded",
                return_value=(tested, pd.Series([1.0, 1.01], index=index)),
            ) as account_runner,
        ):
            records, _navs = dashboard.compute_factor_records(
                raw=wide,
                open_wide=wide,
                close_wide=wide,
                eligible=wide.notna(),
                signals=signals,
                legs=legs,
                ic_results={
                    "double_low": {"status": "COMPUTED", "phases": {}},
                    "low_premium": {"status": "COMPUTED", "phases": {}},
                    "cb_lowvol_60": {"status": "COMPUTED", "phases": {}},
                    "deep_value": {"status": "COMPUTED", "phases": {}},
                    "cb_amihud_120": {"status": "COMPUTED", "phases": {}},
                    "balance_shock_20": {
                        "status": "NOT_RUN_DATA_GATE", "phases": {},
                    },
                },
                dynamic_gate=dynamic_gate,
                terminal_context={
                    "corporate_actions": pd.DataFrame(),
                    "account_dependent_recovery": pd.DataFrame(),
                    "last_trade_date": {},
                },
                terminal_error=None,
                benchmark=None,
                common_fingerprints={},
            )

        attempted = [call.args[0] for call in builder_for.call_args_list]
        self.assertNotIn("cb_amihud_120", attempted)
        self.assertNotIn("balance_shock_20", attempted)
        self.assertEqual(account_runner.call_count, 6)
        self.assertEqual(records["cb_amihud_120"]["status"], "BLOCKED_ACCOUNT_GATE")
        self.assertEqual(records["cb_amihud_120"]["metrics"], {})
        self.assertEqual(records["cb_amihud_120"]["nav"], [])
        self.assertEqual(records["balance_shock_20"]["status"], "WAIT_DATA")
        self.assertEqual(records["balance_shock_20"]["ic"]["status"], "NOT_RUN_DATA_GATE")
        self.assertEqual(records["balance_shock_20"]["metrics"], {})
        self.assertEqual(records["balance_shock_20"]["nav"], [])
        for record in records.values():
            self.assertIn("status", record)
            self.assertIn("terminal_policy", record)
            self.assertIn("input_fingerprints", record)
            self.assertIn("gates", record)

    def test_rp_three_is_named_fixed_inverse_volatility(self):
        rp = next(spec for spec in dashboard.FACTOR_SPEC if spec["key"] == "rp_three")
        self.assertIn("固定逆波动率", rp["label"])
        self.assertNotIn("风险平价", rp["label"])


class DrawdownTest(unittest.TestCase):
    def test_calendar_year_drawdown_keeps_prior_year_high_water(self):
        nav = pd.Series(
            [1.20, 1.00, 1.10],
            index=pd.to_datetime(["2023-12-29", "2024-01-02", "2024-02-01"]),
        )

        result = dashboard._per_year_drawdown(nav)

        self.assertEqual(result[2023], 0.0)
        self.assertEqual(result[2024], -16.67)


if __name__ == "__main__":
    unittest.main()
