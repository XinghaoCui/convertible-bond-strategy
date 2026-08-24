"""Read-only data and redundancy audit for two convexity candidates.

This module intentionally has no return-label, IC, account, or backtest
dependency.  It audits only information available on each weekly signal day.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.backtest.calendar import rebalance_dates
from src.backtest.loader import aligned_wides
from src.backtest.research_eligibility import observed_signal_day_mask
from src.config import DATA_DIR, REPORTS_DIR, ensure_dirs
from src.data.panel import load_all
from src.data.storage import load_latest_universe
from src.strategy.convertible_convexity_factors import (
    parity_floor_balance_distance,
    realized_convexity_asymmetry_60,
)
from src.strategy.external_alpha import stock_cb_gap_signal
from src.strategy.filters import main_strategy_eligible
from src.strategy.hard_value import hard_value_residual_from_wides
from src.strategy.literature_ohlc_factors import amplitude_gap_score
from src.strategy.literature_timeseries_factors import (
    build_literature_timeseries_signals,
)
from src.strategy.option_linkage_factors import (
    build_option_linkage_signals,
    cb_stock_correlation_score,
)
from src.strategy.recent_factors import (
    build_recent_factor_signals,
    realized_volatility,
    simple_returns,
)

TOP_N = 20
MIN_WEEKLY_TOP_N_SHARE = 0.95
MAX_FROZEN_TRADING_DAYS = 20
MAX_TAIL_STALE_TRADING_DAYS = 5

PHASES = {
    "development_2018_2022": (None, pd.Timestamp("2022-12-31")),
    "historical_validation_2023_2024": (
        pd.Timestamp("2023-01-01"), pd.Timestamp("2024-12-31"),
    ),
    "historical_holdout_2025_plus": (pd.Timestamp("2025-01-01"), None),
}
NEIGHBORS = (
    "double_low",
    "low_premium",
    "deep_value",
    "debt_floor_ratio",
    "parity_floor_zscore_126",
    "hard_value_residual",
    "bs_return_gamma",
    "cb_stock_corr_20",
    "stock_minus_cb_amplitude_20",
    "stock_cb_gap_10_premium_neutral",
    "cb_rsj_40",
    "cb_lowvol_60",
)


def audit_frames(
    *,
    raw_double_low: pd.DataFrame,
    cb_close: pd.DataFrame,
    stock_close: pd.DataFrame,
    bond_price: pd.DataFrame,
    premium: pd.DataFrame,
    conversion_value: pd.DataFrame,
    bond_floor: pd.DataFrame,
    base_eligible: pd.DataFrame,
    cb_high: pd.DataFrame | None = None,
    cb_low: pd.DataFrame | None = None,
    stock_high: pd.DataFrame | None = None,
    stock_low: pd.DataFrame | None = None,
    maturity_date: pd.Series | None = None,
    risk_free_rate: pd.Series | None = None,
    input_paths: tuple[Path, ...] = (),
    through: pd.Timestamp | str | None = None,
) -> dict:
    """Audit pre-aligned inputs without reading outcomes of any kind.

    ``base_eligible`` is deliberately supplied by the caller so production can
    bind this audit to the exact main-strategy eligibility pool and tests can
    assert that missing factor values never shrink its denominator.
    """
    frames = {
        "raw_double_low": raw_double_low,
        "cb_close": cb_close,
        "stock_close": stock_close,
        "bond_price": bond_price,
        "premium": premium,
        "conversion_value": conversion_value,
        "bond_floor": bond_floor,
        "base_eligible": base_eligible,
    }
    optional_frames = {
        "cb_high": cb_high,
        "cb_low": cb_low,
        "stock_high": stock_high,
        "stock_low": stock_low,
    }
    frames.update({name: frame for name, frame in optional_frames.items() if frame is not None})
    _require_same_axes(frames)
    frames = _through(frames, through)
    raw = _numeric(frames["raw_double_low"])
    close = _numeric(frames["cb_close"])
    stock = _numeric(frames["stock_close"])
    price = _numeric(frames["bond_price"])
    premium_wide = _numeric(frames["premium"])
    conversion = _numeric(frames["conversion_value"])
    floor = _numeric(frames["bond_floor"])
    eligible = frames["base_eligible"].fillna(False).astype(bool)
    signal_dates = pd.DatetimeIndex(rebalance_dates(close.index, "W"))
    rate = _through_series(risk_free_rate, through)

    scores = {
        "realized_convexity_asymmetry_60": realized_convexity_asymmetry_60(
            close, stock,
        ),
        "parity_floor_balance_distance": parity_floor_balance_distance(
            conversion, floor,
        ),
    }
    coverage = {
        name: _coverage_by_phase(score, eligible, signal_dates)
        for name, score in scores.items()
    }
    valuation_input = _valuation_input_audit(conversion, floor, eligible)
    neighbors, neighbor_errors = _build_neighbors(
        raw,
        close,
        stock,
        price,
        premium_wide,
        conversion,
        floor,
        cb_high=frames.get("cb_high"),
        cb_low=frames.get("cb_low"),
        stock_high=frames.get("stock_high"),
        stock_low=frames.get("stock_low"),
        maturity_date=maturity_date,
        risk_free_rate=rate,
        signal_dates=signal_dates,
    )
    redundancy = _redundancy_audit(
        scores["parity_floor_balance_distance"],
        neighbors,
        eligible,
        signal_dates,
        neighbor_errors=neighbor_errors,
    )

    convexity = {
        "status": "WAIT_STOCK_ADJUSTMENT_DATA",
        "reason": (
            "Stock closes have no company-action adjustment version chain; "
            "coverage is structural only and redundancy is not run."
        ),
        "coverage": coverage["realized_convexity_asymmetry_60"],
        "redundancy": {
            "status": "NOT_RUN_WAIT_STOCK_ADJUSTMENT_DATA",
            "neighbors": list(NEIGHBORS),
        },
        "RETURN_NOT_READ": True,
        "IC_NOT_RUN": True,
        "ACCOUNT_NOT_RUN": True,
    }
    balance_status, balance_reason = _balance_status(
        coverage["parity_floor_balance_distance"], valuation_input,
        neighbor_errors, redundancy,
    )
    balance = {
        "status": balance_status,
        "reason": balance_reason,
        "coverage": coverage["parity_floor_balance_distance"],
        "valuation_input_audit": valuation_input,
        "redundancy": redundancy,
        "neighbor_construction_errors": neighbor_errors,
        "RETURN_NOT_READ": True,
        "IC_NOT_RUN": True,
        "ACCOUNT_NOT_RUN": True,
    }
    return {
        "run_date": dt.date.today().isoformat(),
        "scope": "read_only_weekly_signal_data_and_redundancy_audit",
        "eligibility_pool": (
            "main_strategy_eligible(raw_double_low) AND "
            "observed_signal_day_mask(raw_double_low, cb_close)"
        ),
        "signal_frequency": "weekly_last_trading_day",
        "phases": {key: _phase_text(*bounds) for key, bounds in PHASES.items()},
        "thresholds": {
            "top_n": TOP_N,
            "coverage_floor_convexity_pct": 90.0,
            "coverage_floor_balance_pct": 95.0,
            "weeks_with_top_n_floor_pct": MIN_WEEKLY_TOP_N_SHARE * 100.0,
            "duplicate_abs_mean_weekly_spearman_rho": 0.70,
            "duplicate_mean_top20_overlap_pct": 70.0,
            "max_frozen_trading_days": MAX_FROZEN_TRADING_DAYS,
            "max_tail_stale_trading_days": MAX_TAIL_STALE_TRADING_DAYS,
        },
        "input_files": _file_descriptors(input_paths),
        "factors": {
            "realized_convexity_asymmetry_60": convexity,
            "parity_floor_balance_distance": balance,
        },
        "RETURN_NOT_READ": True,
        "IC_NOT_RUN": True,
        "ACCOUNT_NOT_RUN": True,
    }


def run() -> dict:
    """Load the production panels, audit them, and write only data-audit reports."""
    ensure_dirs()
    raw, _open_wide, close = aligned_wides()
    raw.columns = raw.columns.astype(str)
    close.columns = close.columns.astype(str)
    fields, panel_path = _panel_fields(raw.index, raw.columns)
    market, market_paths, universe_path = _market_inputs_by_bond(
        raw.index,
        raw.columns,
    )
    rate, rate_paths = _risk_free_rate(DATA_DIR / "cgb_10y_yield.csv")
    eligible = main_strategy_eligible(raw) & observed_signal_day_mask(raw, close)
    result = audit_frames(
        raw_double_low=raw,
        cb_close=close,
        stock_close=market["stock_close"],
        bond_price=fields["bond_price"],
        premium=fields["premium_em_pct"],
        conversion_value=fields["conv_value_em"],
        bond_floor=fields["bond_floor"],
        base_eligible=eligible,
        cb_high=market["cb_high"],
        cb_low=market["cb_low"],
        stock_high=market["stock_high"],
        stock_low=market["stock_low"],
        maturity_date=market["maturity_date"],
        risk_free_rate=rate,
        input_paths=(panel_path, universe_path, *market_paths, *rate_paths),
    )
    _write_reports(result)
    return result


def _panel_fields(index: pd.Index, columns: pd.Index) -> tuple[dict[str, pd.DataFrame], Path]:
    path = DATA_DIR / "daily" / "double_low_panel.csv"
    panel = pd.read_csv(path, dtype={"bond_code": str}, parse_dates=["date"])
    panel["bond_code"] = panel["bond_code"].astype(str).str.zfill(6)
    panel = panel.sort_values(["date", "bond_code"]).drop_duplicates(
        ["date", "bond_code"], keep="last",
    )
    fields = {
        field: panel.pivot(index="date", columns="bond_code", values=field).reindex(
            index=index, columns=columns,
        )
        for field in ("bond_price", "premium_em_pct", "conv_value_em", "bond_floor")
    }
    return fields, path


def _market_inputs_by_bond(
    index: pd.Index,
    columns: pd.Index,
) -> tuple[dict[str, pd.DataFrame | pd.Series | None], tuple[Path, ...], Path]:
    cb = load_all("cb")
    stock = load_all("stock")
    universe_path = DATA_DIR / "cb_universe" / "cb_universe_latest.csv"
    universe = load_latest_universe().copy()
    universe["bond_code"] = universe["bond_code"].astype(str).str.zfill(6)
    universe["stock_code"] = universe["stock_code"].astype(str).str.zfill(6)
    universe = universe.drop_duplicates("bond_code", keep="last")
    mapping = universe.set_index("bond_code")["stock_code"]

    def pivot(frame: pd.DataFrame, code_column: str, field: str) -> pd.DataFrame | None:
        required = {"date", code_column, field}
        if frame.empty or not required.issubset(frame.columns):
            return None
        clean = frame.loc[:, ["date", code_column, field]].copy()
        clean["date"] = pd.to_datetime(clean["date"], errors="coerce")
        clean[code_column] = clean[code_column].astype(str).str.zfill(6)
        clean[field] = pd.to_numeric(clean[field], errors="coerce")
        clean = clean.dropna(subset=["date", code_column]).drop_duplicates(
            ["date", code_column], keep="last",
        )
        return clean.pivot(index="date", columns=code_column, values=field).reindex(
            index=index,
        )

    def stock_to_bonds(wide: pd.DataFrame | None) -> pd.DataFrame | None:
        if wide is None:
            return None
        out = pd.DataFrame(index=index, columns=columns, dtype=float)
        for code in columns:
            stock_code = mapping.get(str(code))
            if stock_code in wide:
                out[code] = wide[stock_code].reindex(index)
        return out

    cb_fields = {
        field: pivot(cb, "bond_code", field)
        for field in ("high", "low")
    }
    cb_high = (
        cb_fields["high"].reindex(columns=columns)
        if cb_fields["high"] is not None
        else None
    )
    cb_low = (
        cb_fields["low"].reindex(columns=columns)
        if cb_fields["low"] is not None
        else None
    )
    stock_fields = {
        field: stock_to_bonds(pivot(stock, "stock_code", field))
        for field in ("close", "high", "low")
    }
    stock_close = stock_fields["close"]
    if stock_close is None:
        stock_close = pd.DataFrame(np.nan, index=index, columns=columns)
    maturity = None
    if "maturity_date" in universe:
        maturity = pd.to_datetime(
            universe.set_index("bond_code")["maturity_date"],
            errors="coerce",
        ).reindex(columns.astype(str))
        maturity.index = columns
    market_paths = (
        *tuple(sorted((DATA_DIR / "daily" / "cb").glob("*.csv"))),
        *tuple(sorted((DATA_DIR / "daily" / "stock").glob("*.csv"))),
    )
    return {
        "cb_high": cb_high,
        "cb_low": cb_low,
        "stock_close": stock_close,
        "stock_high": stock_fields["high"],
        "stock_low": stock_fields["low"],
        "maturity_date": maturity,
    }, market_paths, universe_path


def _risk_free_rate(path: Path) -> tuple[pd.Series | None, tuple[Path, ...]]:
    if not path.is_file():
        return None, ()
    rows = pd.read_csv(path)
    if not {"date", "yield_pct"}.issubset(rows.columns):
        return None, (path,)
    dates = pd.to_datetime(rows["date"], errors="coerce")
    values = pd.to_numeric(rows["yield_pct"], errors="coerce") / 100.0
    rate = pd.Series(values.to_numpy(), index=dates, name="risk_free_rate")
    rate = rate[~rate.index.isna()].sort_index()
    rate = rate[~rate.index.duplicated(keep="last")]
    if rate.dropna().empty:
        return None, (path,)
    return rate, (path,)


def _build_neighbors(
    raw: pd.DataFrame,
    cb_close: pd.DataFrame,
    stock_close: pd.DataFrame,
    price: pd.DataFrame,
    premium: pd.DataFrame,
    conversion: pd.DataFrame,
    floor: pd.DataFrame,
    *,
    cb_high: pd.DataFrame | None,
    cb_low: pd.DataFrame | None,
    stock_high: pd.DataFrame | None,
    stock_low: pd.DataFrame | None,
    maturity_date: pd.Series | None,
    risk_free_rate: pd.Series | None,
    signal_dates: pd.Index,
) -> tuple[dict[str, pd.DataFrame], dict[str, str]]:
    signals: dict[str, pd.DataFrame] = {}
    errors: dict[str, str] = {}
    builders = {
        "double_low": lambda: raw,
        "low_premium": lambda: premium,
        "deep_value": lambda: (
            0.5 * conversion.rank(axis=1, pct=True)
            + 0.5 * (price / floor).rank(axis=1, pct=True)
        ).where(conversion.notna() & floor.gt(0)),
        "debt_floor_ratio": lambda: (price / floor).where(floor.gt(0)),
        "parity_floor_zscore_126": lambda: build_literature_timeseries_signals(
            raw, premium, conversion, floor,
        )["parity_floor_zscore_126"],
        "hard_value_residual": lambda: hard_value_residual_from_wides(
            price, floor, conversion,
        ),
        "bs_return_gamma": lambda: build_option_linkage_signals(
            price,
            floor,
            conversion,
            cb_close,
            stock_close,
            _required_series("maturity_date", maturity_date),
            _required_series("risk_free_rate", risk_free_rate),
            signal_dates=signal_dates,
        )["bs_return_gamma"],
        "cb_stock_corr_20": lambda: cb_stock_correlation_score(
            cb_close,
            stock_close,
        ),
        "stock_minus_cb_amplitude_20": lambda: amplitude_gap_score(
            _required_frame("cb_high", cb_high),
            _required_frame("cb_low", cb_low),
            _required_frame("stock_high", stock_high),
            _required_frame("stock_low", stock_low),
        ),
        "stock_cb_gap_10_premium_neutral": lambda: stock_cb_gap_signal(
            stock_close,
            cb_close,
            premium,
        ),
        "cb_rsj_40": lambda: build_recent_factor_signals(
            stock_close,
            cb_close,
            premium,
        )["cb_rsj_40"],
        "cb_lowvol_60": lambda: realized_volatility(
            simple_returns(cb_close),
            window=60,
            min_periods=30,
            annualization=1,
        ),
    }
    for name in NEIGHBORS:
        try:
            score = _numeric(builders[name]())
            if not score.index.equals(raw.index) or not score.columns.equals(raw.columns):
                raise ValueError("signal axes do not match the frozen eligibility pool")
            if not _finite(score).to_numpy(dtype=bool).any():
                raise ValueError("signal has no finite observations")
            signals[name] = score
        except Exception as exc:  # Keep every frozen neighbor visible as BLOCKED.
            errors[name] = f"{type(exc).__name__}: {exc}"
    return signals, errors


def _required_frame(name: str, frame: pd.DataFrame | None) -> pd.DataFrame:
    if frame is None:
        raise ValueError(f"required input {name} is missing")
    return frame


def _required_series(name: str, series: pd.Series | None) -> pd.Series:
    if series is None or series.empty:
        raise ValueError(f"required input {name} is missing")
    return series


def _coverage_by_phase(
    score: pd.DataFrame,
    eligible: pd.DataFrame,
    signal_dates: pd.DatetimeIndex,
) -> dict[str, dict]:
    out = {}
    finite = _finite(score)
    for name, (start, end) in PHASES.items():
        dates = _phase_dates(signal_dates, start, end)
        base = eligible.reindex(index=dates, columns=score.columns).fillna(False)
        available = base & finite.reindex(index=dates, columns=score.columns).fillna(False)
        rankable = available.sum(axis=1)
        denominator = int(base.to_numpy(dtype=bool).sum())
        numerator = int(available.to_numpy(dtype=bool).sum())
        coverage_pct = 100.0 * numerator / denominator if denominator else None
        weekly_top_share = (
            float(rankable.ge(TOP_N).mean()) if len(rankable) else None
        )
        out[name] = {
            "signal_weeks": int(len(dates)),
            "eligibility_rows": denominator,
            "finite_factor_rows": numerator,
            "eligibility_row_coverage_pct": _round(coverage_pct),
            "rankable_per_week_p5": _round(rankable.quantile(0.05)) if len(rankable) else None,
            "rankable_per_week_median": _round(rankable.median()) if len(rankable) else None,
            "weeks_with_at_least_20": int(rankable.ge(TOP_N).sum()),
            "weeks_with_at_least_20_pct": _round(
                weekly_top_share * 100.0 if weekly_top_share is not None else None,
            ),
            "at_least_20_on_95pct_weeks": bool(
                weekly_top_share is not None and weekly_top_share >= MIN_WEEKLY_TOP_N_SHARE,
            ),
        }
    return out


def _valuation_input_audit(
    conversion: pd.DataFrame,
    floor: pd.DataFrame,
    eligible: pd.DataFrame,
) -> dict:
    fields = {
        "conv_value_em": _field_quality(conversion, eligible),
        "bond_floor": _field_quality(floor, eligible),
    }
    frozen = any(
        item["max_frozen_consecutive_trading_days"] >= MAX_FROZEN_TRADING_DAYS
        for item in fields.values()
    )
    stale = any(
        item["max_tail_stale_trading_days"] > MAX_TAIL_STALE_TRADING_DAYS
        for item in fields.values()
    )
    nonpositive = any(item["nonpositive_cells"] > 0 for item in fields.values())
    return {
        "fields": fields,
        "nonpositive_values_present": nonpositive,
        "frozen_field_block": frozen,
        "tail_stale_block": stale,
        "passed": not (nonpositive or frozen or stale),
    }


def _field_quality(values: pd.DataFrame, eligible: pd.DataFrame) -> dict:
    numeric = _numeric(values)
    mask = eligible.reindex_like(numeric).fillna(False).astype(bool)
    scoped = numeric.where(mask)
    finite = _finite(scoped)
    per_bond = {}
    for code in numeric.columns:
        series = numeric[code]
        per_bond[str(code)] = {
            "longest_frozen_consecutive_trading_days": _longest_frozen_run(
                series.where(mask[code]),
            ),
            "tail_stale_trading_days": _eligible_tail_missing_run(
                series,
                mask[code],
            ),
        }
    frozen_values = [item["longest_frozen_consecutive_trading_days"] for item in per_bond.values()]
    stale_values = [item["tail_stale_trading_days"] for item in per_bond.values()]
    return {
        "eligible_cells": int(mask.to_numpy(dtype=bool).sum()),
        "missing_or_nonfinite_eligible_cells": int(
            (mask & ~finite).to_numpy(dtype=bool).sum()
        ),
        "nonpositive_cells": int(
            (mask & finite & numeric.le(0)).to_numpy(dtype=bool).sum()
        ),
        "max_frozen_consecutive_trading_days": int(max(frozen_values, default=0)),
        "max_tail_stale_trading_days": int(max(stale_values, default=0)),
        "per_bond": per_bond,
    }


def _longest_frozen_run(series: pd.Series) -> int:
    previous = None
    run = 0
    longest = 0
    for value in pd.to_numeric(series, errors="coerce"):
        if not np.isfinite(value):
            previous = None
            run = 0
        elif previous is not None and value == previous:
            run += 1
        else:
            previous = float(value)
            run = 1
        longest = max(longest, run)
    return longest


def _eligible_tail_missing_run(series: pd.Series, eligible: pd.Series) -> int:
    values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    active = eligible.fillna(False).to_numpy(dtype=bool)
    positions = np.flatnonzero(active)
    if not len(positions):
        return 0
    count = 0
    for position in range(int(positions[-1]), -1, -1):
        if not active[position]:
            break
        if np.isfinite(values[position]):
            break
        count += 1
    return count


def _redundancy_audit(
    candidate: pd.DataFrame,
    neighbors: dict[str, pd.DataFrame],
    eligible: pd.DataFrame,
    signal_dates: pd.DatetimeIndex,
    *,
    neighbor_errors: dict[str, str] | None = None,
) -> dict:
    errors = neighbor_errors or {}
    result = {"status": "READY", "neighbors": {}}
    for name in NEIGHBORS:
        if name not in neighbors:
            result["neighbors"][name] = {
                "status": "BLOCKED",
                "reason": errors.get(name, "not constructed"),
            }
            continue
        by_phase = {}
        for phase, (start, end) in PHASES.items():
            rows = []
            for day in _phase_dates(signal_dates, start, end):
                left = candidate.loc[day]
                right = neighbors[name].loc[day]
                mask = (
                    eligible.loc[day]
                    & _finite(left.to_frame()).iloc[:, 0]
                    & _finite(right.to_frame()).iloc[:, 0]
                )
                left, right = left[mask], right[mask]
                rho = (
                    left.corr(right, method="spearman")
                    if len(left) >= 3 and left.nunique() >= 2 and right.nunique() >= 2
                    else np.nan
                )
                left_top = set(left.nsmallest(TOP_N).index) if len(left) >= TOP_N else set()
                right_top = set(right.nsmallest(TOP_N).index) if len(right) >= TOP_N else set()
                overlap = 100.0 * len(left_top & right_top) / TOP_N if left_top and right_top else np.nan
                rows.append((rho, overlap))
            values = pd.DataFrame(rows, columns=["rho", "overlap_pct"])
            mean_rho = values["rho"].mean() if not values.empty else np.nan
            mean_overlap = values["overlap_pct"].mean() if not values.empty else np.nan
            duplicate = bool(
                (np.isfinite(mean_rho) and abs(mean_rho) >= 0.70)
                or (np.isfinite(mean_overlap) and mean_overlap >= 70.0)
            )
            by_phase[phase] = {
                "signal_weeks": int(len(values)),
                "weeks_with_rank_correlation": int(values["rho"].notna().sum()),
                "mean_weekly_spearman_rho": _round(mean_rho),
                "weeks_with_top20_overlap": int(values["overlap_pct"].notna().sum()),
                "mean_top20_overlap_pct": _round(mean_overlap),
                "duplicate": duplicate,
            }
        duplicate = any(
            by_phase[phase]["duplicate"]
            for phase in ("historical_validation_2023_2024", "historical_holdout_2025_plus")
        )
        result["neighbors"][name] = {
            "status": "DUPLICATE" if duplicate else "NOT_DUPLICATE",
            "phases": by_phase,
        }
    return result


def _balance_status(
    coverage: dict[str, dict],
    valuation_input: dict,
    neighbor_errors: dict[str, str],
    redundancy: dict,
) -> tuple[str, str]:
    if not valuation_input["passed"]:
        return "BLOCKED_DATA_GATE", "valuation fields have nonpositive, frozen, or tail-stale observations"
    if any(
        (segment["eligibility_row_coverage_pct"] is None or segment["eligibility_row_coverage_pct"] < 95.0)
        or not segment["at_least_20_on_95pct_weeks"]
        for segment in coverage.values()
    ):
        return "BLOCKED_DATA_GATE", "coverage or weekly Top20 availability is below the pre-registered floor"
    if neighbor_errors:
        return "BLOCKED_DEPENDENCY_SIGNALS", "at least one fixed redundancy neighbor is not reliably constructed"
    duplicate = [
        name for name, item in redundancy["neighbors"].items()
        if item["status"] == "DUPLICATE"
    ]
    if duplicate:
        return "REJECTED_DUPLICATE_EXISTING_SIGNAL", f"duplicate of fixed neighbor(s): {', '.join(duplicate)}"
    return "DATA_READY_PENDING_RETURN_RESEARCH", "data and fixed-neighbor redundancy gates passed"


def _through(frames: dict[str, pd.DataFrame], through: pd.Timestamp | str | None) -> dict[str, pd.DataFrame]:
    if through is None:
        return frames
    cutoff = pd.Timestamp(through)
    return {name: frame.loc[frame.index <= cutoff].copy() for name, frame in frames.items()}


def _through_series(
    series: pd.Series | None,
    through: pd.Timestamp | str | None,
) -> pd.Series | None:
    if series is None or through is None:
        return series
    cutoff = pd.Timestamp(through)
    index = pd.to_datetime(series.index, errors="coerce")
    return series.loc[index <= cutoff].copy()


def _phase_dates(dates: pd.DatetimeIndex, start: pd.Timestamp | None, end: pd.Timestamp | None) -> pd.DatetimeIndex:
    selected = dates
    if start is not None:
        selected = selected[selected >= start]
    if end is not None:
        selected = selected[selected <= end]
    return selected


def _phase_text(start: pd.Timestamp | None, end: pd.Timestamp | None) -> str:
    return f"{start.date() if start is not None else 'start'} to {end.date() if end is not None else 'latest'}"


def _numeric(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)


def _finite(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.notna() & np.isfinite(frame)


def _require_same_axes(frames: dict[str, pd.DataFrame]) -> None:
    first_name, first = next(iter(frames.items()))
    if first.index.has_duplicates or not first.index.is_monotonic_increasing:
        raise ValueError(f"{first_name} index must be unique and sorted")
    for name, frame in frames.items():
        if not isinstance(frame, pd.DataFrame):
            raise TypeError(f"{name} must be a DataFrame")
        if not frame.index.equals(first.index) or not frame.columns.equals(first.columns):
            raise ValueError(f"{name} axes must match {first_name}")


def _file_descriptors(paths: tuple[Path, ...]) -> list[dict]:
    entries = []
    for path in sorted({Path(item).resolve() for item in paths}):
        if not path.is_file():
            raise FileNotFoundError(f"audit input is missing: {path}")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        entries.append({"path": str(path), "sha256": digest})
    return entries


def _round(value: float | None) -> float | None:
    return round(float(value), 4) if value is not None and np.isfinite(value) else None


def _write_reports(result: dict) -> None:
    stamp = result["run_date"]
    json_path = REPORTS_DIR / f"data_audit_convexity_factors_{stamp}.json"
    md_path = REPORTS_DIR / f"data_audit_convexity_factors_{stamp}.md"
    json_path.write_text(json.dumps(result, ensure_ascii=True, indent=2, allow_nan=False), encoding="utf-8")
    lines = [
        "# Convexity Factor Data Audit",
        "",
        "RETURN_NOT_READ / IC_NOT_RUN / ACCOUNT_NOT_RUN",
        "",
        "| Factor | Status |",
        "| --- | --- |",
    ]
    for name, item in result["factors"].items():
        lines.append(f"| {name} | {item['status']} |")
    lines.extend(["", "## Input Files", ""])
    for item in result["input_files"]:
        lines.append(f"- `{item['path']}`: `{item['sha256']}`")
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[convexity-data-audit] JSON: {json_path}")
    print(f"[convexity-data-audit] Markdown: {md_path}")


if __name__ == "__main__":
    run()
