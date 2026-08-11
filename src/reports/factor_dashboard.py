"""Fail-closed factor research dashboard using the formal main-strategy account.

Account curves use exactly the historical execution contract of the main dashboard:
``main_strategy_eligible``; weekly frozen targets; next-trading-day open execution;
Top 20 with a 2x buffer; 10 bp one-way cost; complete corporate-action history;
official last-trading dates; account-dependent recoveries for a CNY 100,000 account;
and strict terminal evidence.  A factor that cannot satisfy its research or terminal
gate has no published NAV or performance metrics.

Cross-sectional IC diagnostics are deliberately separate from account publication.
In particular, Amihud remains IC-only while its account gate is closed.  Dynamic
balance data are not even read until the direct, composite, fingerprint and three-
phase availability gates all pass.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import html
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.backtest.loader import aligned_wides
from src.backtest.metrics import compute_metrics
from src.backtest.portfolio import topn_target_builder
from src.backtest.formal_contract import (
    FORMAL_ACCOUNT_CAPITAL_CNY,
    FORMAL_BACKTEST_CONTRACT,
    FORMAL_BUFFER_MULT,
    FORMAL_COST_BPS,
    FORMAL_N_HOLD,
    FORMAL_TERMINAL_EVIDENCE_MODE,
    FORMAL_TERMINAL_VALUE_POLICY,
    formal_backtest_kwargs,
    load_formal_terminal_context,
    strategy_backtest_error,
)
from src.backtest.recent_attribution import (
    build_opportunity_rows,
    complete_signal_windows,
)
from src.backtest.research_eligibility import observed_signal_day_mask
from src.backtest.run_factor_library_ic import (
    _load_wides,
    attach_factor,
    factor_diagnostic,
)
from src.backtest.runner import run_cb_backtest
from src.config import DATA_DIR, REPORTS_DIR, REPO_ROOT, ensure_dirs
from src.data.audit_balance_signal_availability import (
    MIN_WEEKLY_PAIR_COVERAGE,
    PHASES as BALANCE_PHASES,
    SIGNAL_AVAILABILITY_AUDIT_PATH,
    SIGNAL_AVAILABILITY_AUDIT_VERSION,
)
from src.data.build_balance_composite import (
    COMPOSITE_AUDIT_PATH,
    COMPOSITE_AUDIT_VERSION,
    COMPOSITE_FACTOR_INPUT_PATH,
    DIRECT_AUDIT_PATH,
    DIRECT_OBSERVATIONS_PATH,
)
from src.data.corporate_actions import (
    ACCOUNT_DEPENDENT_RECOVERY_MANIFEST_PATH,
    ACCOUNT_DEPENDENT_RECOVERY_PATH,
    REDEMPTION_GUARD_PATH,
    VERIFIED_CASH_EVENT_PATH,
    VERIFIED_CASH_MANIFEST_PATH,
)
from src.data.fetch_corporate_action_history import (
    EVENT_HISTORY_PATH,
    HISTORY_COVERAGE_PATH,
    RAW_HISTORY_PATH,
)
from src.data.fetch_exchange_balance_history import (
    AUDIT_VERSION as DIRECT_AUDIT_VERSION,
)
from src.strategy.dynamic_balance_factor import build_balance_shock_20
from src.strategy.filters import main_strategy_eligible
from src.strategy.liquidity_return_factors import build_liquidity_return_signals
from src.strategy.multi_leg import (
    build_dl_dv_blend_target_builder,
    build_rp_three_target_builder,
    leg_signals,
)
from src.strategy.signals import deep_value_signal, make_score


COST_BPS = FORMAL_COST_BPS
N_HOLD = FORMAL_N_HOLD
BUFFER_MULT = FORMAL_BUFFER_MULT
TERMINAL_ACCOUNT_CAPITAL_CNY = FORMAL_ACCOUNT_CAPITAL_CNY
TERMINAL_VALUE_POLICY = FORMAL_TERMINAL_VALUE_POLICY
TERMINAL_EVIDENCE_MODE = FORMAL_TERMINAL_EVIDENCE_MODE

PHASES = (
    ("2018-2022", "2018-01-01", "2022-12-31"),
    ("2023-2024", "2023-01-01", "2024-12-31"),
    ("2025+", "2025-01-01", None),
)

BACKTEST_CONTRACT = {
    **FORMAL_BACKTEST_CONTRACT,
    "observable_universe": "finite_raw_double_low_and_positive_same_day_cb_close",
}

# ``account_authorized`` is a research-governance gate, separate from terminal data.
# Amihud may retain IC diagnostics, but its invalidated account must not be recreated.
FACTOR_SPEC = (
    {
        "key": "double_low",
        "label": "双低",
        "kind": "single",
        "research_status": "KEEP_CORE_MONITOR",
        "account_authorized": True,
        "note": "主策略基线",
    },
    {
        "key": "low_premium",
        "label": "低转股溢价",
        "kind": "single",
        "research_status": "REGIME_COMPONENT",
        "account_authorized": True,
        "note": "进攻/风格腿",
    },
    {
        "key": "cb_lowvol_60",
        "label": "转债60日低波",
        "kind": "single",
        "research_status": "DEFENSIVE_COMPONENT",
        "account_authorized": True,
        "note": "防守腿",
    },
    {
        "key": "deep_value",
        "label": "深度价值",
        "kind": "single",
        "research_status": "COMBINATION_CANDIDATE",
        "account_authorized": True,
        "note": "组合候选",
    },
    {
        "key": "rp_three",
        "label": "RP_three 三腿固定逆波动率",
        "kind": "combo",
        "research_status": "COMBINATION_CANDIDATE",
        "account_authorized": True,
        "note": "低溢价+低波+债底（0.1443/0.4557/0.4000）",
    },
    {
        "key": "dl_dv_blend",
        "label": "双低+深度价值 50/50",
        "kind": "combo",
        "research_status": "COMBINATION_CANDIDATE",
        "account_authorized": True,
        "note": "防御混合",
    },
    {
        "key": "cb_amihud_120",
        "label": "转债Amihud 120日",
        "kind": "single",
        "research_status": "FREEZE_OBSERVE",
        "account_authorized": False,
        "note": "只保留IC诊断；账户终值与联合研究门槛未通过",
    },
    {
        "key": "balance_shock_20",
        "label": "动态余额供给冲击",
        "kind": "research",
        "research_status": "WAIT_DATA",
        "account_authorized": False,
        "note": "数据闸门通过前不读取因子、不算IC、不跑账户",
    },
)

COLORS = {
    "double_low": "#D1495B",
    "low_premium": "#E76F51",
    "cb_lowvol_60": "#F4A261",
    "deep_value": "#2A9D8F",
    "rp_three": "#0F766E",
    "dl_dv_blend": "#B45309",
    "cb_amihud_120": "#00798C",
    "balance_shock_20": "#6B7280",
    "benchmark": "#111827",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _display_path(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(REPO_ROOT.resolve()))
    except ValueError:
        return str(Path(path).resolve())


def _artifact_fingerprint(path: Path) -> dict:
    path = Path(path)
    out = {"path": _display_path(path), "exists": path.is_file(), "sha256": None}
    if path.is_file():
        out["sha256"] = _sha256(path)
        out["size_bytes"] = path.stat().st_size
    return out


def _frame_fingerprint(frame: pd.DataFrame) -> dict:
    """Compact content fingerprint for an in-memory wide input."""
    digest = hashlib.sha256()
    digest.update(json.dumps(
        [str(value) for value in frame.index], ensure_ascii=True,
    ).encode("utf-8"))
    digest.update(json.dumps(
        [str(value) for value in frame.columns], ensure_ascii=True,
    ).encode("utf-8"))
    digest.update(pd.util.hash_pandas_object(frame, index=False).values.tobytes())
    return {
        "sha256": digest.hexdigest(),
        "rows": int(frame.shape[0]),
        "columns": int(frame.shape[1]),
    }


def _read_json(path: Path, errors: list[str], label: str) -> dict:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, TypeError, ValueError) as exc:
        errors.append(f"{label}:{type(exc).__name__}:{exc}")
        return {}
    if not isinstance(value, dict):
        errors.append(f"{label}:INVALID_JSON_OBJECT")
        return {}
    return value


def _manifest_path_hash(mapping: object, path: Path) -> str | None:
    if not isinstance(mapping, dict):
        return None
    target = Path(path).resolve()
    for raw_path, value in mapping.items():
        if not isinstance(value, str):
            continue
        try:
            if Path(str(raw_path)).resolve() == target:
                return value.lower()
        except (OSError, ValueError):
            continue
    return None


def _phase_coverage_pass(phase: object) -> bool:
    if not isinstance(phase, dict) or phase.get("gate_pass") is not True:
        return False
    try:
        coverage = float(phase.get("factor_usable_coverage"))
    except (TypeError, ValueError):
        return False
    return bool(np.isfinite(coverage) and coverage >= MIN_WEEKLY_PAIR_COVERAGE)


def _dynamic_balance_gate(
    *,
    direct_audit_path: Path = DIRECT_AUDIT_PATH,
    direct_observations_path: Path = DIRECT_OBSERVATIONS_PATH,
    composite_path: Path = COMPOSITE_FACTOR_INPUT_PATH,
    composite_audit_path: Path = COMPOSITE_AUDIT_PATH,
    signal_audit_path: Path = SIGNAL_AVAILABILITY_AUDIT_PATH,
) -> dict:
    """Validate every preregistered balance gate without reading factor rows."""
    paths = {
        "direct_audit": Path(direct_audit_path),
        "direct_observations": Path(direct_observations_path),
        "composite": Path(composite_path),
        "composite_audit": Path(composite_audit_path),
        "signal_availability_audit": Path(signal_audit_path),
    }
    fingerprints = {
        name: _artifact_fingerprint(path) for name, path in paths.items()
    }
    errors: list[str] = []
    direct = _read_json(paths["direct_audit"], errors, "DIRECT_AUDIT")
    composite = _read_json(paths["composite_audit"], errors, "COMPOSITE_AUDIT")
    signal = _read_json(
        paths["signal_availability_audit"], errors, "SIGNAL_AVAILABILITY_AUDIT",
    )

    direct_audit_hash = fingerprints["direct_audit"].get("sha256")
    direct_observations_hash = fingerprints["direct_observations"].get("sha256")
    composite_hash = fingerprints["composite"].get("sha256")
    composite_audit_hash = fingerprints["composite_audit"].get("sha256")
    composite_inputs = composite.get("input_fingerprint", {})
    if not isinstance(composite_inputs, dict):
        composite_inputs = {}
    signal_inputs = signal.get("input_fingerprint", {})
    if not isinstance(signal_inputs, dict):
        signal_inputs = {}
    composite_checks = composite.get("checks", {})
    if not isinstance(composite_checks, dict):
        composite_checks = {}
    composite_outputs = composite.get("output_fingerprint", {})
    if not isinstance(composite_outputs, dict):
        composite_outputs = {}
    phases = signal.get("phases", {})
    if not isinstance(phases, dict):
        phases = {}

    phase_coverage = {}
    for phase_name, _start, _end in BALANCE_PHASES:
        phase_coverage[phase_name] = _phase_coverage_pass(
            phases.get(phase_name, {})
        )

    checks = {
        "direct_audit_exists": fingerprints["direct_audit"]["exists"],
        "direct_observations_exists": fingerprints["direct_observations"]["exists"],
        "direct_audit_version": direct.get("audit_version") == DIRECT_AUDIT_VERSION,
        "direct_data_gate": direct.get("data_gate_pass") is True,
        "composite_exists": fingerprints["composite"]["exists"],
        "composite_audit_exists": fingerprints["composite_audit"]["exists"],
        "composite_audit_version": (
            composite.get("audit_version") == COMPOSITE_AUDIT_VERSION
        ),
        "composite_data_gate": composite.get("data_gate_pass") is True,
        "composite_outputs_published": composite.get("outputs_published") is True,
        "composite_checks_all_pass": bool(composite_checks) and all(
            value is True for value in composite_checks.values()
        ),
        "direct_audit_hash_current_in_composite": bool(direct_audit_hash) and (
            _manifest_path_hash(composite_inputs, paths["direct_audit"])
            == direct_audit_hash
        ),
        "direct_observations_hash_current_in_composite": bool(
            direct_observations_hash
        ) and (
            _manifest_path_hash(composite_inputs, paths["direct_observations"])
            == direct_observations_hash
        ),
        "composite_output_hash_current": bool(composite_hash) and (
            composite_outputs.get("composite") == composite_hash
        ),
        "signal_audit_exists": fingerprints["signal_availability_audit"]["exists"],
        "signal_audit_version": (
            signal.get("audit_version") == SIGNAL_AVAILABILITY_AUDIT_VERSION
        ),
        "signal_data_gate": signal.get("data_gate_pass") is True,
        "signal_status_ready": signal.get("data_status") == "DATA_READY_PENDING_IC",
        "signal_composite_run_current": bool(composite.get("run_id")) and (
            signal.get("composite_run_id") == composite.get("run_id")
        ),
        "signal_composite_hash_current": bool(composite_hash) and (
            signal_inputs.get("composite_sha256") == composite_hash
        ),
        "signal_composite_audit_hash_current": bool(composite_audit_hash) and (
            signal_inputs.get("composite_audit_sha256") == composite_audit_hash
        ),
        "development_coverage": phase_coverage.get(
            "development_2018_2022", False
        ),
        "historical_validation_coverage": phase_coverage.get(
            "historical_validation_2023_2024", False
        ),
        "historical_holdout_coverage": phase_coverage.get(
            "historical_holdout_2025_plus", False
        ),
    }
    passed = all(checks.values())
    failed = [name for name, value in checks.items() if not value]
    return {
        "status": "DATA_READY_PENDING_IC" if passed else "WAIT_DATA",
        "data_gate_pass": passed,
        "minimum_required_phase_coverage": MIN_WEEKLY_PAIR_COVERAGE,
        "checks": checks,
        "failed_checks": failed,
        "errors": errors,
        "input_fingerprints": fingerprints,
    }


def _per_year_drawdown(nav: pd.Series) -> dict[int, float]:
    """Calendar-year minima against the full-history running high-water mark."""
    clean = pd.to_numeric(nav, errors="coerce").dropna().sort_index()
    if clean.empty:
        return {}
    drawdown = clean / clean.cummax() - 1.0
    return {
        int(year): round(float(chunk.min()) * 100.0, 2)
        for year, chunk in drawdown.groupby(drawdown.index.year)
    }


def build_single_signals(
    raw: pd.DataFrame,
    close_wide: pd.DataFrame,
    legs: dict[str, pd.DataFrame] | None = None,
) -> dict[str, pd.DataFrame]:
    """Single-factor score wides; lower is always preferred."""
    if legs is None:
        legs = leg_signals(raw.index, raw.columns, close_wide)
    (_fields, _sh, _sl, _sc, _sa, cb_volume, _mat, _iss) = _load_wides(
        raw.index, raw.columns,
    )
    liquidity = build_liquidity_return_signals(close_wide, cb_volume)
    return {
        "double_low": raw,
        "low_premium": legs["low_premium"],
        "cb_lowvol_60": legs["cb_lowvol"],
        "deep_value": deep_value_signal(raw.index, raw.columns),
        "cb_amihud_120": liquidity["cb_amihud_120"],
    }


def build_formal_eligibility(
    raw: pd.DataFrame,
    close_wide: pd.DataFrame,
) -> pd.DataFrame:
    """Match the main strategy's explicit and implicit signal-day universe."""
    explicit = main_strategy_eligible(raw)
    observed = observed_signal_day_mask(raw, close_wide)
    return explicit.reindex_like(raw).fillna(False).astype(bool) & observed


def build_balance_factor_wide(
    raw: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    signal_dates: list[pd.Timestamp],
    gate: dict,
    *,
    composite_path: Path = COMPOSITE_FACTOR_INPUT_PATH,
) -> pd.DataFrame:
    """Build balance shock only after every upstream audit and hash gate passes."""
    if not gate.get("data_gate_pass", False):
        raise RuntimeError("dynamic balance remains WAIT_DATA; factor input was not read")
    events = pd.read_csv(composite_path, dtype={"bond_code": str})
    long = build_balance_shock_20(events, calendar, signal_dates=signal_dates)
    usable = long.loc[long["factor_eligible"].eq(True)]
    wide = usable.pivot_table(
        index="signal_date",
        columns="bond_code",
        values="balance_shock_20",
        aggfunc="first",
    )
    wide.index = pd.DatetimeIndex(wide.index)
    return wide.reindex(index=pd.DatetimeIndex(calendar), columns=raw.columns)


def compute_single_ic(
    raw: pd.DataFrame,
    open_wide: pd.DataFrame,
    close_wide: pd.DataFrame,
    eligible: pd.DataFrame,
    signals: dict[str, pd.DataFrame],
) -> dict[str, dict]:
    """Compute IC diagnostics independently; one broken factor cannot mask others."""
    windows = complete_signal_windows(close_wide.index, freq="W")
    base = build_opportunity_rows(
        raw,
        open_wide,
        close_wide,
        eligible,
        windows,
        n_hold=N_HOLD,
        buffer_mult=BUFFER_MULT,
        missing_exit_policy="drop",
    )
    output: dict[str, dict] = {}
    for name, wide in signals.items():
        try:
            rows = attach_factor(base, wide)
            phase_results = {}
            for phase_name, start, end in PHASES:
                diagnostic = factor_diagnostic(
                    rows,
                    start=pd.Timestamp(start) if start else None,
                    end=pd.Timestamp(end) if end else None,
                )
                phase_results[phase_name] = {
                    key: diagnostic.get(key) for key in (
                        "coverage_pct",
                        "rank_ic_mean",
                        "rank_ic_ir",
                        "rank_ic_hac_p",
                        "q1_minus_q5_weekly_pct",
                        "q1_minus_q5_hac_p",
                    )
                }
            output[name] = {"status": "COMPUTED", "phases": phase_results}
        except Exception as exc:  # noqa: BLE001 - isolate an IC diagnostic failure
            output[name] = {
                "status": "BLOCKED_IC_ERROR",
                "phases": {},
                "reason": f"{type(exc).__name__}:{exc}",
            }
    return output


def _terminal_artifact_fingerprints() -> dict[str, dict]:
    paths = {
        "corporate_action_history": EVENT_HISTORY_PATH,
        "corporate_action_raw": RAW_HISTORY_PATH,
        "corporate_action_coverage": HISTORY_COVERAGE_PATH,
        "verified_cash_events": VERIFIED_CASH_EVENT_PATH,
        "verified_cash_manifest": VERIFIED_CASH_MANIFEST_PATH,
        "account_dependent_recovery": ACCOUNT_DEPENDENT_RECOVERY_PATH,
        "account_dependent_recovery_manifest": (
            ACCOUNT_DEPENDENT_RECOVERY_MANIFEST_PATH
        ),
        "official_last_trade_dates": REDEMPTION_GUARD_PATH,
    }
    return {name: _artifact_fingerprint(path) for name, path in paths.items()}


def _load_terminal_context(index: pd.DatetimeIndex) -> dict:
    """Reuse the exact terminal loaders used by the formal main dashboard."""
    return load_formal_terminal_context(index)


def _strategy_error(exc: Exception) -> str:
    return strategy_backtest_error(exc)


def _builder_for(
    name: str,
    signals: dict[str, pd.DataFrame],
    legs: dict[str, pd.DataFrame],
    eligible: pd.DataFrame,
):
    if name in {"double_low", "low_premium", "cb_lowvol_60", "deep_value"}:
        return topn_target_builder(
            signals[name],
            eligible,
            n=N_HOLD,
            buffer_mult=BUFFER_MULT,
            coverage_floor=0,
        )
    if name == "rp_three":
        return build_rp_three_target_builder(
            legs,
            eligible,
            n_hold=N_HOLD,
            buffer_mult=BUFFER_MULT,
        )
    if name == "dl_dv_blend":
        return build_dl_dv_blend_target_builder(
            signals["double_low"],
            signals["deep_value"],
            eligible,
            dl_weight=0.5,
            n_hold=N_HOLD,
            buffer_mult=BUFFER_MULT,
        )
    raise ValueError(f"account publication is not authorized for {name}")


def _nav_payload(nav: pd.Series) -> list[dict]:
    clean = pd.to_numeric(nav, errors="coerce").dropna().sort_index()
    if clean.empty:
        return []
    normalised = clean / float(clean.iloc[0])
    return [
        {"date": pd.Timestamp(day).date().isoformat(), "value": float(value)}
        for day, value in normalised.items()
    ]


def _blocked_account(
    *,
    status: str,
    reason: str,
    input_fingerprints: dict,
    gates: dict,
    ic: dict,
) -> dict:
    return {
        "status": status,
        "reason": reason,
        "terminal_policy": dict(BACKTEST_CONTRACT),
        "input_fingerprints": input_fingerprints,
        "gates": gates,
        "metrics": {},
        "per_year_drawdown": {},
        "nav": [],
        "ic": ic,
    }


def _run_account_guarded(
    *,
    raw: pd.DataFrame,
    open_wide: pd.DataFrame,
    close_wide: pd.DataFrame,
    eligible: pd.DataFrame,
    builder,
    terminal_context: dict,
    benchmark: pd.Series | None,
    input_fingerprints: dict,
    gates: dict,
    ic: dict,
) -> tuple[dict, pd.Series | None]:
    """Run one strict path; discard every partial result when anything fails."""
    try:
        result = run_cb_backtest(
            raw,
            open_wide,
            close_wide,
            **formal_backtest_kwargs(
                eligible_wide=eligible,
                target_weight_builder=builder,
                corporate_actions=terminal_context["corporate_actions"],
                account_dependent_recovery=terminal_context[
                    "account_dependent_recovery"
                ],
                last_trade_date=terminal_context["last_trade_date"],
            ),
        )
        metrics = compute_metrics(result.nav, result.turnover, benchmark)
        drawdown = _per_year_drawdown(result.nav)
        nav = pd.to_numeric(result.nav, errors="coerce").dropna().sort_index()
        if nav.empty:
            raise RuntimeError("strict backtest returned an empty NAV")
    except Exception as exc:  # noqa: BLE001 - account output must fail closed
        blocked_gates = dict(gates)
        blocked_gates["strategy_terminal_path"] = {
            "passed": False,
            "reason": f"{type(exc).__name__}:{exc}",
        }
        return _blocked_account(
            status="BLOCKED_TERMINAL_OR_BACKTEST",
            reason=_strategy_error(exc),
            input_fingerprints=input_fingerprints,
            gates=blocked_gates,
            ic=ic,
        ), None

    passed_gates = dict(gates)
    passed_gates["strategy_terminal_path"] = {"passed": True}
    record = {
        "status": "TESTED",
        "reason": "",
        "terminal_policy": dict(BACKTEST_CONTRACT),
        "input_fingerprints": input_fingerprints,
        "gates": passed_gates,
        "metrics": metrics,
        "per_year_drawdown": drawdown,
        "nav": _nav_payload(nav),
        "ic": ic,
    }
    return record, nav


def _factor_input_fingerprints(
    name: str,
    signals: dict[str, pd.DataFrame],
    legs: dict[str, pd.DataFrame],
    dynamic_gate: dict,
) -> dict:
    if name == "balance_shock_20":
        output = {
            "dynamic_balance_audits": dynamic_gate["input_fingerprints"],
        }
        if name in signals:
            output["factor_score"] = _frame_fingerprint(signals[name])
        return output
    if name in signals:
        return {"factor_score": _frame_fingerprint(signals[name])}
    if name == "rp_three":
        return {
            "component_scores": {
                leg: _frame_fingerprint(legs[leg])
                for leg in ("low_premium", "cb_lowvol", "debt_floor")
            }
        }
    if name == "dl_dv_blend":
        return {
            "component_scores": {
                "double_low": _frame_fingerprint(signals["double_low"]),
                "deep_value": _frame_fingerprint(signals["deep_value"]),
            }
        }
    raise KeyError(f"no input fingerprint definition for {name}")


def compute_factor_records(
    *,
    raw: pd.DataFrame,
    open_wide: pd.DataFrame,
    close_wide: pd.DataFrame,
    eligible: pd.DataFrame,
    signals: dict[str, pd.DataFrame],
    legs: dict[str, pd.DataFrame],
    ic_results: dict[str, dict],
    dynamic_gate: dict,
    terminal_context: dict | None,
    terminal_error: Exception | None,
    benchmark: pd.Series | None,
    common_fingerprints: dict,
) -> tuple[dict[str, dict], dict[str, pd.Series]]:
    records: dict[str, dict] = {}
    navs: dict[str, pd.Series] = {}
    terminal_fingerprints = _terminal_artifact_fingerprints()

    for spec in FACTOR_SPEC:
        name = spec["key"]
        ic = ic_results.get(name, {
            "status": "NOT_APPLICABLE" if spec["kind"] == "combo"
            else "NOT_RUN",
            "phases": {},
        })
        factor_inputs = _factor_input_fingerprints(
            name, signals, legs, dynamic_gate,
        )
        input_fingerprints = {
            "market": common_fingerprints,
            "factor": factor_inputs,
            "terminal_artifacts": terminal_fingerprints,
        }
        gates = {
            "main_strategy_eligibility": {
                "passed": True,
                "rule": "main_strategy_eligible",
            },
            "weekly_frozen_next_open_10bp": {"passed": True},
            "account_research_authorized": {
                "passed": bool(spec["account_authorized"]),
            },
            "ic_research": {
                "passed": spec["kind"] == "combo" or ic.get("status") == "COMPUTED",
                "status": ic.get("status", "NOT_RUN"),
            },
            "terminal_inputs": {
                "passed": terminal_context is not None and terminal_error is None,
                "reason": "" if terminal_error is None else (
                    f"{type(terminal_error).__name__}:{terminal_error}"
                ),
            },
        }

        if name == "balance_shock_20":
            gates["dynamic_balance_data"] = {
                "passed": dynamic_gate["data_gate_pass"],
                "status": dynamic_gate["status"],
                "failed_checks": dynamic_gate["failed_checks"],
            }
            reason = (
                "动态余额仍为WAIT_DATA；数据闸门通过前未读取因子、未计算IC、未运行账户"
                if not dynamic_gate["data_gate_pass"]
                else "动态余额仅到DATA_READY_PENDING_IC，账户研究尚未获准"
            )
            status = (
                "WAIT_DATA" if not dynamic_gate["data_gate_pass"]
                else "BLOCKED_ACCOUNT_GATE"
            )
            records[name] = {
                **spec,
                **_blocked_account(
                    status=status,
                    reason=reason,
                    input_fingerprints=input_fingerprints,
                    gates=gates,
                    ic=ic,
                ),
            }
            continue

        if spec["kind"] == "single" and ic.get("status") != "COMPUTED":
            records[name] = {
                **spec,
                **_blocked_account(
                    status="BLOCKED_IC_GATE",
                    reason="本轮IC诊断失败或未完成，账户回测未运行",
                    input_fingerprints=input_fingerprints,
                    gates=gates,
                    ic=ic,
                ),
            }
            continue

        if not spec["account_authorized"]:
            records[name] = {
                **spec,
                **_blocked_account(
                    status="BLOCKED_ACCOUNT_GATE",
                    reason="研究治理仅允许IC诊断，账户净值仍被阻断",
                    input_fingerprints=input_fingerprints,
                    gates=gates,
                    ic=ic,
                ),
            }
            continue

        if terminal_context is None or terminal_error is not None:
            records[name] = {
                **spec,
                **_blocked_account(
                    status="BLOCKED_TERMINAL_DATA",
                    reason=_strategy_error(
                        terminal_error or RuntimeError("terminal context unavailable")
                    ),
                    input_fingerprints=input_fingerprints,
                    gates=gates,
                    ic=ic,
                ),
            }
            continue

        try:
            builder = _builder_for(name, signals, legs, eligible)
        except Exception as exc:  # noqa: BLE001 - do not publish partial account data
            records[name] = {
                **spec,
                **_blocked_account(
                    status="BLOCKED_INPUT",
                    reason=f"目标权重构造失败：{type(exc).__name__}:{exc}",
                    input_fingerprints=input_fingerprints,
                    gates=gates,
                    ic=ic,
                ),
            }
            continue

        account, nav = _run_account_guarded(
            raw=raw,
            open_wide=open_wide,
            close_wide=close_wide,
            eligible=eligible,
            builder=builder,
            terminal_context=terminal_context,
            benchmark=benchmark,
            input_fingerprints=input_fingerprints,
            gates=gates,
            ic=ic,
        )
        records[name] = {**spec, **account}
        if nav is not None:
            navs[name] = nav
    return records, navs


def _fmt(value, pct: bool = False, digits: int = 2) -> str:
    if value is None or pd.isna(value):
        return "—"
    suffix = "%" if pct else ""
    return f"{float(value):.{digits}f}{suffix}"


def _nav_chart(
    navs: dict[str, pd.Series], benchmark: pd.Series | None,
) -> str:
    if not navs:
        return (
            "<div class='placeholder'>所有因子账户均被研究或终值闸门阻断，"
            "未发布任何净值曲线。</div>"
        )
    import plotly.graph_objects as go
    import plotly.io as pio

    labels = {spec["key"]: spec["label"] for spec in FACTOR_SPEC}
    common = pd.DatetimeIndex([])
    for nav in navs.values():
        common = common.union(pd.DatetimeIndex(nav.index))
    figure = go.Figure()
    for name, nav in navs.items():
        clean = pd.to_numeric(nav, errors="coerce").dropna()
        normalised = clean / float(clean.iloc[0])
        figure.add_trace(go.Scatter(
            x=normalised.index,
            y=normalised,
            name=labels[name],
            line={
                "color": COLORS[name],
                "width": 2.6 if name == "double_low" else 1.6,
            },
        ))
    if benchmark is not None:
        bench = pd.to_numeric(benchmark, errors="coerce").reindex(common).ffill().dropna()
        if not bench.empty:
            bench = bench / float(bench.iloc[0])
            figure.add_trace(go.Scatter(
                x=bench.index,
                y=bench,
                name="中证转债指数",
                line={"color": COLORS["benchmark"], "width": 1.8, "dash": "dash"},
            ))
    figure.update_layout(
        title="严格账户净值（Top20·周频冻结·次日开盘·2倍缓冲·单边10bp）",
        yaxis_title="累计净值（起点=1）",
        template="plotly_white",
        height=560,
        hovermode="x unified",
        legend={"orientation": "h", "y": -0.15},
    )
    return pio.to_html(figure, include_plotlyjs=False, full_html=False)


def _metrics_table(records: dict[str, dict]) -> str:
    header = (
        "<tr><th>因子</th><th>账户状态</th><th>CAGR</th><th>夏普</th>"
        "<th>最大回撤</th><th>Calmar</th><th>年换手</th><th>说明</th></tr>"
    )
    rows = []
    for spec in FACTOR_SPEC:
        record = records[spec["key"]]
        metrics = record["metrics"]
        explanation = record["reason"] or record["note"]
        rows.append(
            "<tr>"
            f"<td>{html.escape(record['label'])}</td>"
            f"<td>{html.escape(record['status'])}</td>"
            f"<td>{_fmt(metrics.get('cagr_pct'), True)}</td>"
            f"<td>{_fmt(metrics.get('sharpe'))}</td>"
            f"<td>{_fmt(metrics.get('max_drawdown_pct'), True)}</td>"
            f"<td>{_fmt(metrics.get('calmar'))}</td>"
            f"<td>{_fmt(metrics.get('annual_turnover_pct'), True)}</td>"
            f"<td class='note'>{html.escape(explanation)}</td></tr>"
        )
    return f"<table>{header}{''.join(rows)}</table>"


def _per_year_table(records: dict[str, dict]) -> str:
    years = sorted({
        int(year)
        for record in records.values()
        for year in record["metrics"].get("by_year_pct", {})
    })
    if not years:
        return "<div class='placeholder'>没有通过账户闸门的逐年绩效。</div>"
    header = "<tr><th>因子</th>" + "".join(
        f"<th>{year}</th>" for year in years
    ) + "</tr>"
    rows = []
    for spec in FACTOR_SPEC:
        record = records[spec["key"]]
        by_year = record["metrics"].get("by_year_pct", {})
        drawdown = record["per_year_drawdown"]
        cells = []
        for year in years:
            annual_return = by_year.get(year, by_year.get(str(year)))
            annual_drawdown = drawdown.get(year, drawdown.get(str(year)))
            if annual_return is None:
                cells.append("<td>—</td>")
            else:
                cells.append(
                    f"<td>{float(annual_return):.1f}%<br>"
                    f"<span class='dd'>{_fmt(annual_drawdown, True, 1)}</span></td>"
                )
        rows.append(
            f"<tr><td>{html.escape(record['label'])}</td>{''.join(cells)}</tr>"
        )
    return (
        "<p class='cap'>逐年收益（上）与相对全历史高水位的当年最大回撤（下）</p>"
        f"<table>{header}{''.join(rows)}</table>"
    )


def _ic_table(records: dict[str, dict]) -> str:
    header = (
        "<tr><th>单因子</th><th>IC状态</th><th>相位</th><th>覆盖%</th>"
        "<th>Rank IC</th><th>ICIR</th><th>IC HAC-p</th><th>Q1-Q5周%</th></tr>"
    )
    rows = []
    for spec in FACTOR_SPEC:
        if spec["kind"] == "combo":
            continue
        record = records[spec["key"]]
        diagnostic = record["ic"]
        phases = diagnostic.get("phases", {})
        if not phases:
            rows.append(
                "<tr>"
                f"<td>{html.escape(record['label'])}</td>"
                f"<td>{html.escape(diagnostic.get('status', 'NOT_RUN'))}</td>"
                "<td colspan='6'>—</td></tr>"
            )
            continue
        for index, (phase_name, _start, _end) in enumerate(PHASES):
            values = phases.get(phase_name, {})
            first = (
                f"<td rowspan='3'>{html.escape(record['label'])}</td>"
                f"<td rowspan='3'>{html.escape(diagnostic['status'])}</td>"
                if index == 0 else ""
            )
            rows.append(
                f"<tr>{first}<td>{phase_name}</td>"
                f"<td>{_fmt(values.get('coverage_pct'), False, 1)}</td>"
                f"<td>{_fmt(values.get('rank_ic_mean'), False, 4)}</td>"
                f"<td>{_fmt(values.get('rank_ic_ir'), False, 3)}</td>"
                f"<td>{_fmt(values.get('rank_ic_hac_p'), False, 3)}</td>"
                f"<td>{_fmt(values.get('q1_minus_q5_weekly_pct'), False, 4)}</td></tr>"
            )
    return (
        "<p class='cap'>IC是横截面诊断，不等于账户收益；正IC表示低分方向成立。</p>"
        f"<table>{header}{''.join(rows)}</table>"
    )


def _balance_gate_table(gate: dict) -> str:
    rows = "".join(
        f"<tr><td>{html.escape(name)}</td><td>{'PASS' if passed else 'FAIL'}</td></tr>"
        for name, passed in gate["checks"].items()
    )
    return (
        f"<p class='cap'>当前状态：<b>{html.escape(gate['status'])}</b>。"
        "任一项失败时不读取动态余额因子文件。</p>"
        f"<table><tr><th>动态余额数据检查</th><th>结果</th></tr>{rows}</table>"
    )


_CSS = """<style>
body{font-family:'Segoe UI','Microsoft YaHei',sans-serif;margin:24px;color:#1f2937;background:#fafaf9}
h1{font-size:22px}h2{font-size:16px;margin-top:28px;border-left:4px solid #0f766e;padding-left:8px}
.meta{color:#6b7280;font-size:13px}.placeholder{padding:22px;border:1px solid #d1d5db;background:#fff;color:#6b7280}
table{border-collapse:collapse;margin:8px 0;font-size:13px;width:100%}
th,td{border:1px solid #e5e7eb;padding:5px 8px;text-align:center}
th{background:#f3f4f6}td.note{text-align:left;color:#4b5563;font-size:12px}
.dd{color:#9ca3af;font-size:11px}.cap{font-size:13px;color:#374151;margin:14px 0 2px}
.warn{background:#fef2f2;border-left:4px solid #dc2626;padding:8px 12px;font-size:13px;margin:10px 0}
</style>"""


def _embed_plotlyjs(body: str) -> str:
    from plotly.offline import get_plotlyjs

    return body.replace(
        "</head>", f"<script>{get_plotlyjs()}</script>\n</head>", 1,
    )


def assemble(
    nav_html: str,
    records: dict[str, dict],
    dynamic_gate: dict,
    cutoff: str,
) -> str:
    generated = dt.datetime.now().isoformat(timespec="seconds")
    warning = (
        "<div class='warn'><b>失败关闭：</b>只有严格终值账户通过的策略才有曲线和绩效。"
        "Amihud目前只展示IC；动态余额保持WAIT_DATA，数据闸门通过前不读取、不计算。"
        "BLOCKED行的指标和净值均为空。</div>"
    )
    body = (
        "<!DOCTYPE html><html><head><meta charset='utf-8'>"
        f"<title>因子对比仪表盘</title>{_CSS}</head><body>"
        "<h1>可转债因子对比仪表盘</h1>"
        f"<p class='meta'>数据截止 {html.escape(cutoff)} · 生成 {generated} · "
        "主策略正式口径：Top20 / 周频冻结 / 次日开盘 / 2倍缓冲 / 单边10bp / 严格终值</p>"
        f"{warning}<h2>严格账户净值</h2>{nav_html}"
        f"<h2>指标汇总</h2>{_metrics_table(records)}"
        f"<h2>逐年收益 / 回撤</h2>{_per_year_table(records)}"
        f"<h2>单因子 IC / Q1-Q5</h2>{_ic_table(records)}"
        f"<h2>动态余额数据闸门</h2>{_balance_gate_table(dynamic_gate)}"
        "</body></html>"
    )
    return _embed_plotlyjs(body)


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(float(value)) else None
    if isinstance(value, (pd.Timestamp, dt.datetime, dt.date)):
        return value.isoformat()
    return value


def run(report_date: str | None = None) -> str:
    from src.backtest.benchmark import load_cbond_index

    ensure_dirs()
    today = report_date or dt.date.today().isoformat()
    _aligned_score, open_wide, close_wide = aligned_wides()
    raw = make_score("raw").reindex(
        index=close_wide.index, columns=close_wide.columns,
    )
    eligible = build_formal_eligibility(raw, close_wide)
    legs = leg_signals(raw.index, raw.columns, close_wide)
    signals = build_single_signals(raw, close_wide, legs)

    dynamic_gate = _dynamic_balance_gate()
    if dynamic_gate["data_gate_pass"]:
        windows = complete_signal_windows(close_wide.index, freq="W")
        signals["balance_shock_20"] = build_balance_factor_wide(
            raw,
            pd.DatetimeIndex(close_wide.index),
            list(windows["signal_date"]),
            dynamic_gate,
        )

    ic_results = compute_single_ic(
        raw, open_wide, close_wide, eligible, signals,
    )
    if not dynamic_gate["data_gate_pass"]:
        ic_results["balance_shock_20"] = {
            "status": "NOT_RUN_DATA_GATE",
            "phases": {},
            "reason": "WAIT_DATA",
        }

    terminal_context = None
    terminal_error = None
    try:
        terminal_context = _load_terminal_context(pd.DatetimeIndex(raw.index))
    except Exception as exc:  # noqa: BLE001 - all account rows become BLOCKED
        terminal_error = exc

    try:
        benchmark = load_cbond_index()
    except Exception:  # noqa: BLE001 - benchmark is best effort, like main dashboard
        benchmark = None

    common_fingerprints = {
        "raw_double_low": _frame_fingerprint(raw),
        "open_prices": _frame_fingerprint(open_wide),
        "close_prices": _frame_fingerprint(close_wide),
        "main_strategy_eligibility": _frame_fingerprint(eligible),
        "benchmark_file": _artifact_fingerprint(
            DATA_DIR / "benchmark_cbond_index.csv"
        ),
    }
    records, navs = compute_factor_records(
        raw=raw,
        open_wide=open_wide,
        close_wide=close_wide,
        eligible=eligible,
        signals=signals,
        legs=legs,
        ic_results=ic_results,
        dynamic_gate=dynamic_gate,
        terminal_context=terminal_context,
        terminal_error=terminal_error,
        benchmark=benchmark,
        common_fingerprints=common_fingerprints,
    )

    cutoff = str(pd.Timestamp(raw.index.max()).date())
    nav_html = _nav_chart(navs, benchmark)
    report_html = assemble(nav_html, records, dynamic_gate, cutoff)
    output = REPORTS_DIR / f"factor_dashboard_{today}.html"
    output.write_text(report_html, encoding="utf-8")

    payload = {
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "cutoff": cutoff,
        "backtest_contract": BACKTEST_CONTRACT,
        "dynamic_balance_gate": dynamic_gate,
        "factors": records,
        "benchmark": {
            "status": "AVAILABLE" if benchmark is not None else "UNAVAILABLE",
            "input_fingerprint": common_fingerprints["benchmark_file"],
        },
    }
    (REPORTS_DIR / f"factor_dashboard_{today}.json").write_text(
        json.dumps(_json_safe(payload), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[factor-dashboard] wrote {output}")
    return str(output)


if __name__ == "__main__":
    run()
