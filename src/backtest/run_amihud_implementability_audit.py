"""Audit whether the frozen CB Amihud targets could plausibly be executed.

Run from the repository root:

    python -B -m src.backtest.run_amihud_implementability_audit

The command is read-only and prints one JSON document to stdout.  It reuses
the existing weekly Top-20, 2x-buffer target builder, freezes each signal-day
list, and inspects the next trading day's market data.  It never calculates
or publishes a return or NAV series.
"""
from __future__ import annotations

import json
import math
from collections.abc import Mapping

import numpy as np
import pandas as pd

from src.backtest.calendar import next_trading_day, rebalance_dates
from src.backtest.loader import aligned_wides
from src.backtest.portfolio import topn_target_builder
from src.backtest.research_eligibility import observed_signal_day_mask
from src.data.corporate_actions import (
    apply_permanent_blocks,
    executable_actions,
    load_history,
)
from src.data.panel import load_all
from src.strategy.filters import main_strategy_eligible
from src.strategy.liquidity_return_factors import cb_amihud_score

FACTOR_NAME = "cb_amihud_120"
N_HOLD = 20
BUFFER_MULT = 2.0
ACCOUNT_CAPITAL = 100_000.0
LOT_SIZE = 10
VOLUME_CAP_PCT = 0.01
SEGMENTS = {
    "development_2018_2022": (None, pd.Timestamp("2022-12-30")),
    "historical_validation_2023_2024": (
        pd.Timestamp("2023-01-01"),
        pd.Timestamp("2024-12-31"),
    ),
    "historical_holdout_2025_plus": (pd.Timestamp("2025-01-01"), None),
}

RECORD_COLUMNS = [
    "signal_date",
    "execution_date",
    "bond_code",
    "is_new_buy",
    "current_day_market_valid",
    "next_open_available",
    "capacity_volume_available",
    "execution_volume_available",
    "current_day_notional_yuan",
    "execution_day_notional_yuan",
    "target_value_yuan",
    "target_shares",
    "one_pct_capacity_shares",
    "round_lot_feasible",
    "one_pct_capacity_pass",
    "lot_and_capacity_pass",
    "known_formal_exit_block",
]


def _normalise_codes(values: pd.Series) -> pd.Series:
    """Normalise numeric-looking CB codes without corrupting missing values."""
    text = values.astype("string").str.strip()
    return text.str.extract(r"^(\d+)(?:\.0)?$", expand=False).str.zfill(6)


def _load_cb_volume_wide(index: pd.Index, columns: pd.Index) -> pd.DataFrame:
    frame = load_all("cb")
    if frame.empty:
        raise FileNotFoundError("CB daily history is empty")
    required = {"date", "bond_code", "volume"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"CB daily history missing columns: {sorted(missing)}")
    clean = frame.loc[:, ["date", "bond_code", "volume"]].copy()
    clean["date"] = pd.to_datetime(clean["date"], errors="coerce")
    clean["bond_code"] = _normalise_codes(clean["bond_code"])
    clean["volume"] = pd.to_numeric(clean["volume"], errors="coerce")
    clean = (
        clean.dropna(subset=["date", "bond_code"])
        .sort_values(["date", "bond_code"])
        .drop_duplicates(["date", "bond_code"], keep="last")
    )
    return clean.pivot(
        index="date",
        columns="bond_code",
        values="volume",
    ).reindex(index=index, columns=columns)


def known_formal_exit_dates(events: pd.DataFrame) -> dict[str, pd.Timestamp]:
    """Return the first strict, executable formal-exit date for each CB."""
    strict = executable_actions(events)
    if strict.empty:
        return {}
    return {
        str(row.bond_code).zfill(6): pd.Timestamp(row.known_at).normalize()
        for row in strict.itertuples(index=False)
    }


def _positive_number(value: object) -> float | None:
    number = pd.to_numeric(value, errors="coerce")
    if pd.isna(number):
        return None
    result = float(number)
    return result if math.isfinite(result) and result > 0.0 else None


def _floor_lot(shares: float, lot_size: int) -> int:
    if lot_size <= 0:
        raise ValueError("lot_size must be positive")
    if not math.isfinite(shares) or shares <= 0.0:
        return 0
    return int(math.floor(shares / lot_size) * lot_size)


def _aligned_frame(
    frame: pd.DataFrame,
    index: pd.DatetimeIndex,
    columns: pd.Index,
) -> pd.DataFrame:
    out = frame.copy()
    out.index = pd.to_datetime(out.index)
    out.columns = out.columns.astype(str)
    return out.reindex(index=index, columns=columns)


def build_audit_records(
    factor_score: pd.DataFrame,
    eligible: pd.DataFrame,
    open_wide: pd.DataFrame,
    close_wide: pd.DataFrame,
    volume_wide: pd.DataFrame,
    *,
    formal_exit_dates: Mapping[str, pd.Timestamp] | None = None,
    n_hold: int = N_HOLD,
    buffer_mult: float = BUFFER_MULT,
    account_capital: float = ACCOUNT_CAPITAL,
    lot_size: int = LOT_SIZE,
    volume_cap_pct: float = VOLUME_CAP_PCT,
) -> pd.DataFrame:
    """Build target-slot diagnostics without calculating portfolio returns.

    Holdings are a name-level execution state used only by the existing buffer
    builder.  A frozen target enters that state when its next open exists and
    it is not already covered by a known formal-exit block.  Lot and capacity
    checks are diagnostics and deliberately do not rewrite later target lists.
    """
    if n_hold <= 0:
        raise ValueError("n_hold must be positive")
    if account_capital <= 0.0:
        raise ValueError("account_capital must be positive")
    if lot_size <= 0:
        raise ValueError("lot_size must be positive")
    if not 0.0 < volume_cap_pct <= 1.0:
        raise ValueError("volume_cap_pct must be in (0, 1]")
    if factor_score.empty:
        return pd.DataFrame(columns=RECORD_COLUMNS)

    score = factor_score.copy()
    score.index = pd.to_datetime(score.index)
    score.columns = score.columns.astype(str)
    score = score.sort_index()
    if score.index.has_duplicates:
        raise ValueError("factor_score index contains duplicate dates")
    calendar = pd.DatetimeIndex(score.index)
    columns = score.columns
    eligible_wide = _aligned_frame(eligible, calendar, columns).fillna(False)
    eligible_wide = eligible_wide.astype(bool)
    opens = _aligned_frame(open_wide, calendar, columns)
    closes = _aligned_frame(close_wide, calendar, columns)
    volumes = _aligned_frame(volume_wide, calendar, columns)
    exits = {
        str(code): pd.Timestamp(day).normalize()
        for code, day in (formal_exit_dates or {}).items()
    }

    target_builder = topn_target_builder(
        score,
        eligible_wide,
        n=n_hold,
        buffer_mult=buffer_mult,
    )
    held = pd.Series(0.0, index=columns, dtype=float)
    records: list[dict[str, object]] = []

    for signal_day in rebalance_dates(calendar, "W"):
        signal_day = pd.Timestamp(signal_day)
        execution_day = next_trading_day(calendar, signal_day)
        if execution_day is None:
            continue
        prior_held = held.copy()
        target_weights = target_builder(signal_day, prior_held)
        target_weights = target_weights[target_weights.gt(0.0)]
        target_codes = set(target_weights.index.astype(str))

        for code, weight in target_weights.items():
            code = str(code)
            signal_close = _positive_number(closes.at[signal_day, code])
            signal_volume = _positive_number(volumes.at[signal_day, code])
            execution_open = _positive_number(opens.at[execution_day, code])
            execution_close = _positive_number(closes.at[execution_day, code])
            execution_volume = _positive_number(volumes.at[execution_day, code])
            target_value = account_capital * float(weight)
            target_shares = (
                _floor_lot(target_value / execution_open, lot_size)
                if execution_open is not None else 0
            )
            capacity_shares = (
                _floor_lot(signal_volume * volume_cap_pct, lot_size)
                if signal_volume is not None else 0
            )
            lot_feasible = target_shares >= lot_size
            capacity_pass = (
                execution_open is not None
                and signal_volume is not None
                and lot_feasible
                and capacity_shares >= target_shares
            )
            exit_day = exits.get(code)
            exit_block = exit_day is not None and exit_day <= signal_day.normalize()
            records.append({
                "signal_date": signal_day,
                "execution_date": execution_day,
                "bond_code": code,
                "is_new_buy": not bool(prior_held.get(code, 0.0)),
                "current_day_market_valid": (
                    signal_close is not None and signal_volume is not None
                ),
                "next_open_available": execution_open is not None,
                "capacity_volume_available": signal_volume is not None,
                "execution_volume_available": execution_volume is not None,
                "current_day_notional_yuan": (
                    signal_close * signal_volume
                    if signal_close is not None and signal_volume is not None
                    else np.nan
                ),
                "execution_day_notional_yuan": (
                    execution_close * execution_volume
                    if execution_close is not None and execution_volume is not None
                    else np.nan
                ),
                "target_value_yuan": target_value,
                "target_shares": target_shares,
                "one_pct_capacity_shares": capacity_shares,
                "round_lot_feasible": lot_feasible,
                "one_pct_capacity_pass": capacity_pass,
                "lot_and_capacity_pass": lot_feasible and capacity_pass,
                "known_formal_exit_block": exit_block,
            })

        # Freeze the list: missing opens and formal exits never trigger a
        # same-day replacement.  This state only drives next week's buffer.
        next_held = {
            code
            for code, value in prior_held.items()
            if bool(value)
        }
        for code in set(next_held) - target_codes:
            if _positive_number(opens.at[execution_day, code]) is not None:
                next_held.discard(code)
        for code in target_codes:
            exit_day = exits.get(code)
            blocked = exit_day is not None and exit_day <= signal_day.normalize()
            if blocked:
                if _positive_number(opens.at[execution_day, code]) is not None:
                    next_held.discard(code)
                continue
            if _positive_number(opens.at[execution_day, code]) is not None:
                next_held.add(code)
        held = pd.Series(0.0, index=columns, dtype=float)
        if next_held:
            held.loc[list(next_held)] = 1.0

    return pd.DataFrame.from_records(records, columns=RECORD_COLUMNS)


def _count_rate(mask: pd.Series, denominator: int) -> dict[str, int | float | None]:
    count = int(mask.fillna(False).astype(bool).sum())
    return {
        "count": count,
        "rate_pct": round(count / denominator * 100.0, 4) if denominator else None,
    }


def _distribution(values: pd.Series, denominator: int) -> dict[str, object]:
    clean = pd.to_numeric(values, errors="coerce")
    clean = clean[np.isfinite(clean) & clean.gt(0.0)]
    if clean.empty:
        quantiles = {
            "min": None,
            "p05": None,
            "p10": None,
            "median": None,
            "p90": None,
            "p95": None,
            "max": None,
        }
    else:
        levels = clean.quantile([0.0, 0.05, 0.10, 0.50, 0.90, 0.95, 1.0])
        quantiles = {
            name: round(float(levels.loc[level]), 2)
            for name, level in (
                ("min", 0.0),
                ("p05", 0.05),
                ("p10", 0.10),
                ("median", 0.50),
                ("p90", 0.90),
                ("p95", 0.95),
                ("max", 1.0),
            )
        }
    return {
        "valid_count": int(len(clean)),
        "coverage_rate_pct": (
            round(len(clean) / denominator * 100.0, 4) if denominator else None
        ),
        "yuan": quantiles,
        "below_500k_rate_pct": (
            round(float(clean.lt(500_000.0).mean() * 100.0), 4)
            if len(clean) else None
        ),
        "below_1m_rate_pct": (
            round(float(clean.lt(1_000_000.0).mean() * 100.0), 4)
            if len(clean) else None
        ),
        "below_5m_rate_pct": (
            round(float(clean.lt(5_000_000.0).mean() * 100.0), 4)
            if len(clean) else None
        ),
    }


def summarise_records(records: pd.DataFrame) -> dict[str, object]:
    """Summarise one target-slot population with all rates on one denominator."""
    total = int(len(records))
    if total == 0:
        empty = pd.Series(dtype=bool)
        current_notional = pd.Series(dtype=float)
        execution_notional = pd.Series(dtype=float)
        codes: list[str] = []
    else:
        empty = pd.Series(False, index=records.index)
        current_notional = records["current_day_notional_yuan"]
        execution_notional = records["execution_day_notional_yuan"]
        codes = sorted(
            records.loc[
                records["known_formal_exit_block"].fillna(False).astype(bool),
                "bond_code",
            ].astype(str).unique()
        )
    return {
        "observations": total,
        "unique_bonds": (
            int(records["bond_code"].astype(str).nunique()) if total else 0
        ),
        "current_day_market_valid": _count_rate(
            records["current_day_market_valid"] if total else empty,
            total,
        ),
        "next_open_available": _count_rate(
            records["next_open_available"] if total else empty,
            total,
        ),
        "execution_volume_available": _count_rate(
            records["execution_volume_available"] if total else empty,
            total,
        ),
        "capacity_volume_available": _count_rate(
            records["capacity_volume_available"] if total else empty,
            total,
        ),
        "current_day_turnover_amount": _distribution(current_notional, total),
        "execution_day_turnover_amount": _distribution(execution_notional, total),
        "round_lot_feasible_100k": _count_rate(
            records["round_lot_feasible"] if total else empty,
            total,
        ),
        "one_pct_volume_capacity_pass_100k": _count_rate(
            records["one_pct_capacity_pass"] if total else empty,
            total,
        ),
        "lot_and_capacity_pass_100k": _count_rate(
            records["lot_and_capacity_pass"] if total else empty,
            total,
        ),
        "known_formal_exit_blocks": {
            "hit_rows": int(
                records["known_formal_exit_block"].fillna(False).astype(bool).sum()
            ) if total else 0,
            "unique_bonds": len(codes),
            "bond_codes": codes,
        },
    }


def failure_records(records: pd.DataFrame) -> list[dict[str, object]]:
    """Return the small set of target slots that fail lot or capacity checks."""

    if records.empty:
        return []
    failed = records[
        ~records["lot_and_capacity_pass"].fillna(False).astype(bool)
    ].copy()
    output: list[dict[str, object]] = []
    for row in failed.itertuples(index=False):
        if not bool(row.next_open_available):
            reason = "MISSING_NEXT_OPEN"
        elif not bool(row.round_lot_feasible):
            reason = "BELOW_ONE_ROUND_LOT"
        else:
            reason = "SIGNAL_DAY_VOLUME_CAPACITY"
        output.append({
            "signal_date": pd.Timestamp(row.signal_date).date().isoformat(),
            "execution_date": pd.Timestamp(row.execution_date).date().isoformat(),
            "bond_code": str(row.bond_code),
            "is_new_buy": bool(row.is_new_buy),
            "reason": reason,
            "target_shares": int(row.target_shares),
            "one_pct_capacity_shares": int(row.one_pct_capacity_shares),
            "signal_day_turnover_yuan": (
                round(float(row.current_day_notional_yuan), 2)
                if pd.notna(row.current_day_notional_yuan) else None
            ),
            "execution_day_turnover_yuan": (
                round(float(row.execution_day_notional_yuan), 2)
                if pd.notna(row.execution_day_notional_yuan) else None
            ),
        })
    return output


def segmented_implementability(
    records: pd.DataFrame,
) -> dict[str, dict[str, object]]:
    """Summarise the frozen research periods without calculating returns."""

    output: dict[str, dict[str, object]] = {}
    dates = (
        pd.to_datetime(records["signal_date"], errors="coerce")
        if not records.empty else pd.Series(dtype="datetime64[ns]")
    )
    for name, (start, end) in SEGMENTS.items():
        mask = pd.Series(True, index=records.index, dtype=bool)
        if start is not None:
            mask &= dates.ge(start)
        if end is not None:
            mask &= dates.le(end)
        block = records[mask]
        summary = summarise_records(block)
        output[name] = {
            "observations": summary["observations"],
            "unique_bonds": summary["unique_bonds"],
            "next_open_available_pct": summary[
                "next_open_available"
            ]["rate_pct"],
            "capacity_pass_100k_pct": summary[
                "one_pct_volume_capacity_pass_100k"
            ]["rate_pct"],
            "signal_day_turnover_median_yuan": summary[
                "current_day_turnover_amount"
            ]["yuan"]["median"],
            "signal_day_turnover_below_5m_pct": summary[
                "current_day_turnover_amount"
            ]["below_5m_rate_pct"],
        }
    return output


def build_audit_payload() -> dict[str, object]:
    raw_score, open_wide, close_wide = aligned_wides()
    volume_wide = _load_cb_volume_wide(raw_score.index, raw_score.columns)
    factor_score = cb_amihud_score(close_wide, volume_wide)
    events = load_history(
        require_complete=True,
        start=raw_score.index.min(),
        through=raw_score.index.max(),
    )
    exits = known_formal_exit_dates(events)
    base_eligible = main_strategy_eligible(
        raw_score,
    ) & observed_signal_day_mask(raw_score, close_wide)
    unblocked_records = build_audit_records(
        factor_score,
        base_eligible,
        open_wide,
        close_wide,
        volume_wide,
        formal_exit_dates=exits,
    )
    eligible = apply_permanent_blocks(base_eligible, events)
    records = build_audit_records(
        factor_score,
        eligible,
        open_wide,
        close_wide,
        volume_wide,
        formal_exit_dates=exits,
    )
    new_buys = records[records["is_new_buy"].fillna(False).astype(bool)].copy()
    baseline_records = build_audit_records(
        raw_score,
        eligible,
        open_wide,
        close_wide,
        volume_wide,
        formal_exit_dates=exits,
    )
    baseline_new_buys = baseline_records[
        baseline_records["is_new_buy"].fillna(False).astype(bool)
    ].copy()
    strict_actions = executable_actions(events)
    signal_dates = (
        int(records["signal_date"].nunique()) if not records.empty else 0
    )
    first_valid = factor_score.dropna(how="all").index.min()
    return {
        "audit": f"{FACTOR_NAME}_implementability",
        "protocol": {
            "frequency": "weekly_last_trading_day_signal",
            "selection": "lowest_score_top20_with_2x_buffer",
            "target_freeze": True,
            "execution": "next_trading_day_open",
            "account_capital_yuan": ACCOUNT_CAPITAL,
            "lot_size_bonds": LOT_SIZE,
            "single_bond_daily_volume_cap_pct": VOLUME_CAP_PCT * 100.0,
            "returns_or_nav_calculated": False,
            "capacity_affects_later_targets": False,
        },
        "data": {
            "calendar_start": str(raw_score.index.min().date()),
            "calendar_end": str(raw_score.index.max().date()),
            "calendar_days": int(len(raw_score.index)),
            "bond_columns": int(len(raw_score.columns)),
            "factor_first_valid_date": (
                str(pd.Timestamp(first_valid).date())
                if pd.notna(first_valid) else None
            ),
            "weekly_signal_dates_with_next_day": signal_dates,
            "strict_formal_exit_events": int(len(strict_actions)),
        },
        "targets": summarise_records(records),
        "new_buys": summarise_records(new_buys),
        "new_buy_segments": segmented_implementability(new_buys),
        "new_buy_failures": failure_records(new_buys),
        "double_low_comparator": {
            "targets": summarise_records(baseline_records),
            "new_buys": summarise_records(baseline_new_buys),
            "new_buy_segments": segmented_implementability(
                baseline_new_buys,
            ),
        },
        "known_exit_counterfactual_before_signal_filter": (
            summarise_records(unblocked_records)["known_formal_exit_blocks"]
        ),
        "notes": [
            "All rates use target slots or new-buy slots as their denominator.",
            "Turnover amount is close multiplied by volume; execution-day turnover is used for the capacity context.",
            "Capacity uses one percent of the completed signal-day volume, which is known before the next open.",
            "Execution-day turnover is ex-post context only and never sets the opening capacity limit.",
            "Missing open or volume fails the applicable implementability check.",
            "Known formal exits are removed before core targets; the counterfactual reports title-unfiltered target hits only.",
            "Formal exits include only strict executable ledger matches; this audit does not claim the event ledger is complete.",
            "Lot and capacity checks are diagnostics only and do not alter later buffered target lists.",
            "New-buy counts use name-level open availability; capacity failures are not fed back into later holdings, so this is not a share-level account simulation.",
            "No returns, NAV, fees, cash ledger, price-limit queue, or intraday order-book simulation is produced.",
        ],
    }


def main() -> None:
    print(json.dumps(build_audit_payload(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
