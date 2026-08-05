"""Audit weekly point-in-time balance availability before factor research."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd

from src.config import DATA_DIR
from src.backtest.calendar import rebalance_dates
from src.backtest.loader import load_score_wide
from src.data.build_balance_composite import (
    COMPOSITE_AUDIT_PATH,
    COMPOSITE_AUDIT_VERSION,
    COMPOSITE_FACTOR_INPUT_PATH,
)
from src.data.fetch_balance_history import _atomic_json
from src.data.file_lock import exclusive_artifact_lock
from src.strategy.dynamic_balance_factor import build_balance_shock_20
from src.strategy.filters import main_strategy_eligible

BALANCE_DIR = DATA_DIR / "balance_history"
SIGNAL_AVAILABILITY_AUDIT_PATH = (
    BALANCE_DIR / "balance_signal_availability_audit.json"
)
SIGNAL_AVAILABILITY_AUDIT_VERSION = "balance_signal_availability_audit_v1"
MIN_WEEKLY_PAIR_COVERAGE = 0.80

PHASES = (
    ("development_2018_2022", "2018-01-01", "2022-12-31"),
    ("historical_validation_2023_2024", "2023-01-01", "2024-12-31"),
    ("historical_holdout_2025_plus", "2025-01-01", None),
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _eligible_samples(
    score_wide: pd.DataFrame,
    eligibility_wide: pd.DataFrame,
    signal_dates: list[pd.Timestamp],
) -> pd.DataFrame:
    rows: list[dict] = []
    score = score_wide.reindex(index=signal_dates)
    eligibility = eligibility_wide.reindex(
        index=signal_dates, columns=score.columns
    ).fillna(False)
    for signal_date in signal_dates:
        selected = score.loc[signal_date].notna() & eligibility.loc[
            signal_date
        ].astype(bool)
        rows.extend({
            "signal_date": signal_date,
            "bond_code": str(code).zfill(6),
        } for code in score.columns[selected])
    return pd.DataFrame(rows, columns=["signal_date", "bond_code"])


def _ratio(numerator: int, denominator: int) -> float:
    return float(numerator / denominator) if denominator else 0.0


def _summarize_samples(samples: pd.DataFrame) -> dict:
    eligible = int(len(samples))
    current = int(samples["current_known"].sum())
    lag = int(samples["lag_known"].sum())
    pair = int(samples["pair_known"].sum())
    factor = int(samples["factor_usable"].sum())
    by_signal = samples.groupby("signal_date", sort=True).agg(
        eligible_samples=("bond_code", "size"),
        pair_known=("pair_known", "sum"),
        factor_usable=("factor_usable", "sum"),
    ).reset_index()
    by_signal["pair_coverage"] = (
        by_signal["pair_known"] / by_signal["eligible_samples"]
    )
    by_signal["factor_usable_coverage"] = (
        by_signal["factor_usable"] / by_signal["eligible_samples"]
    )
    return {
        "signal_dates": int(samples["signal_date"].nunique()),
        "eligible_samples": eligible,
        "current_balance_available_samples": current,
        "lag_t_minus_20_balance_available_samples": lag,
        "pair_available_samples": pair,
        "factor_usable_samples": factor,
        "current_balance_coverage": _ratio(current, eligible),
        "lag_t_minus_20_balance_coverage": _ratio(lag, eligible),
        "pair_t_and_t_minus_20_coverage": _ratio(pair, eligible),
        "factor_usable_coverage": _ratio(factor, eligible),
        "per_signal_pair_coverage_min": (
            float(by_signal["pair_coverage"].min())
            if not by_signal.empty else 0.0
        ),
        "per_signal_pair_coverage_p10": (
            float(by_signal["pair_coverage"].quantile(0.10))
            if not by_signal.empty else 0.0
        ),
        "per_signal_pair_coverage_median": (
            float(by_signal["pair_coverage"].median())
            if not by_signal.empty else 0.0
        ),
        "per_signal_factor_usable_coverage_min": (
            float(by_signal["factor_usable_coverage"].min())
            if not by_signal.empty else 0.0
        ),
    }


def audit_weekly_balance_availability(
    balance_events: pd.DataFrame,
    score_wide: pd.DataFrame,
    *,
    eligibility_wide: pd.DataFrame | None = None,
    minimum_coverage: float = MIN_WEEKLY_PAIR_COVERAGE,
) -> dict:
    """Measure both-end balance availability on the frozen weekly universe."""
    score = score_wide.copy()
    score.index = pd.DatetimeIndex(pd.to_datetime(score.index)).normalize()
    score.columns = [str(column).zfill(6) for column in score.columns]
    score = score.sort_index()
    calendar = pd.DatetimeIndex(score.index.unique()).sort_values()
    all_weekly_signals = rebalance_dates(calendar, "W")
    calendar_position = {date: index for index, date in enumerate(calendar)}
    signal_dates = [
        date for date in all_weekly_signals
        if calendar_position[date] >= 20
    ]
    if eligibility_wide is None:
        eligibility_wide = main_strategy_eligible(score)
    else:
        eligibility_wide = eligibility_wide.copy()
        eligibility_wide.index = pd.DatetimeIndex(
            pd.to_datetime(eligibility_wide.index)
        ).normalize()
        eligibility_wide.columns = [
            str(column).zfill(6) for column in eligibility_wide.columns
        ]
    denominator = _eligible_samples(
        score, eligibility_wide, signal_dates
    )
    factor = build_balance_shock_20(
        balance_events,
        calendar,
        signal_dates=signal_dates,
    )
    columns = [
        "signal_date", "bond_code", "current_balance_yuan",
        "lag_balance_yuan", "pit_available", "factor_eligible",
        "factor_exclusion_reason",
    ]
    samples = denominator.merge(
        factor[columns],
        on=["signal_date", "bond_code"],
        how="left",
        validate="one_to_one",
    )
    samples["current_known"] = samples["current_balance_yuan"].notna()
    samples["lag_known"] = samples["lag_balance_yuan"].notna()
    samples["pair_known"] = (
        samples["pit_available"].astype("boolean").fillna(False).astype(bool)
    )
    samples["factor_usable"] = (
        samples["factor_eligible"].astype("boolean").fillna(False).astype(bool)
    )
    overall = _summarize_samples(samples)
    phases: dict[str, dict] = {}
    for name, start, end in PHASES:
        phase_mask = samples["signal_date"].ge(pd.Timestamp(start))
        if end is not None:
            phase_mask &= samples["signal_date"].le(pd.Timestamp(end))
        phase = _summarize_samples(samples.loc[phase_mask].copy())
        phase["minimum_required_coverage"] = minimum_coverage
        phase["gate_pass"] = bool(
            phase["eligible_samples"] > 0
            and phase["factor_usable_coverage"] >= minimum_coverage
        )
        phases[name] = phase
    minimum_stage_coverage = min(
        phase["factor_usable_coverage"] for phase in phases.values()
    )
    checks = {
        "development_coverage": phases[
            "development_2018_2022"
        ]["gate_pass"],
        "historical_validation_coverage": phases[
            "historical_validation_2023_2024"
        ]["gate_pass"],
        "historical_holdout_coverage": phases[
            "historical_holdout_2025_plus"
        ]["gate_pass"],
    }
    return {
        "minimum_required_coverage": minimum_coverage,
        "startup_signal_dates_excluded_without_t_minus_20_calendar": int(
            len(all_weekly_signals) - len(signal_dates)
        ),
        "overall": overall,
        "phases": phases,
        "minimum_stage_factor_usable_coverage": minimum_stage_coverage,
        "checks": checks,
        "data_gate_pass": all(checks.values()),
        "exclusion_reason_counts": {
            str(key): int(value)
            for key, value in samples.loc[
                ~samples["factor_usable"], "factor_exclusion_reason"
            ].fillna("NO_BALANCE_HISTORY").value_counts().items()
        },
    }


def run_signal_availability_audit(
    *,
    composite_path: Path = COMPOSITE_FACTOR_INPUT_PATH,
    composite_audit_path: Path = COMPOSITE_AUDIT_PATH,
    output_path: Path = SIGNAL_AVAILABILITY_AUDIT_PATH,
) -> dict:
    """Run only after the formal composite and its manifest are current."""
    with exclusive_artifact_lock(Path(output_path)):
        composite_audit = json.loads(
            Path(composite_audit_path).read_text(encoding="utf-8")
        )
        expected_hash = composite_audit.get(
            "output_fingerprint", {}
        ).get("composite", "")
        upstream_ready = bool(
            composite_audit.get("audit_version")
            == COMPOSITE_AUDIT_VERSION
            and composite_audit.get("data_gate_pass", False)
            and composite_audit.get("outputs_published", False)
            and expected_hash
            and expected_hash == _sha256(Path(composite_path))
        )
        if not upstream_ready:
            result = {
                "generated_at": pd.Timestamp.now(
                    tz="Asia/Shanghai"
                ).isoformat(),
                "audit_version": SIGNAL_AVAILABILITY_AUDIT_VERSION,
                "data_gate_pass": False,
                "data_status": "WAIT_DATA",
                "blocking_reason": "COMPOSITE_AUDIT_NOT_CURRENT_OR_NOT_PASSED",
                "dynamic_balance_factor_status": "尚未验证",
            }
            _atomic_json(result, Path(output_path))
            return result
        events = pd.read_csv(
            composite_path, dtype={"bond_code": str}
        )
        score = load_score_wide()
        result = audit_weekly_balance_availability(events, score)
        result.update({
            "generated_at": pd.Timestamp.now(
                tz="Asia/Shanghai"
            ).isoformat(),
            "audit_version": SIGNAL_AVAILABILITY_AUDIT_VERSION,
            "composite_run_id": composite_audit.get("run_id", ""),
            "input_fingerprint": {
                "composite_sha256": _sha256(Path(composite_path)),
                "composite_audit_sha256": _sha256(
                    Path(composite_audit_path)
                ),
            },
            "data_status": (
                "DATA_READY_PENDING_IC"
                if result["data_gate_pass"] else "WAIT_DATA"
            ),
            "dynamic_balance_factor_status": "尚未验证",
        })
        _atomic_json(result, Path(output_path))
        return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit weekly t and t-20 balance availability"
    )
    parser.parse_args()
    result = run_signal_availability_audit()
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result.get("data_gate_pass", False):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
