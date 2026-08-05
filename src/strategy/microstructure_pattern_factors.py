"""Microstructure and causal candlestick factors for CB research."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.strategy.option_linkage_factors import observed_simple_returns

AMIHUD_WINDOW = 120
AMIHUD_MIN_PERIODS = 80
STOCK_RETURN_GUARD = 0.22
KLINE_TRAIN_DAYS = 480
KLINE_HORIZON = 20
KLINE_RECENT_DAYS = 40
KLINE_HALF_LIFE = 20.0
KLINE_MIN_PATTERN_OBS = 30
KLINE_MIN_RECENT_OBS = 20
KLINE_MAX_TEMPORARY_GAP = 40

LABEL_OBSERVED = "OBSERVED_HORIZON_CLOSE"
LABEL_TEMPORARY_RESOLVED = "TEMPORARY_MISSING_RESOLVED"
LABEL_CONFIRMED_TERMINAL = "CONFIRMED_TERMINAL_CASH"
LABEL_DATA_TAIL_IMMATURE = "DATA_TAIL_IMMATURE"
LABEL_UNRESOLVED_TERMINAL = "UNRESOLVED_LONG_MISSING_OR_TERMINAL"
LABEL_NO_BASE_PRICE = "NO_BASE_PRICE"
LABEL_BENCHMARK_UNAVAILABLE = "BENCHMARK_UNAVAILABLE"

FACTOR_NAMES = (
    "stock_amihud_120",
    "causal_kline_pattern_480_20_40",
)


@dataclass(frozen=True)
class KlineForwardLabelResult:
    """Auditable forward labels used by the causal candlestick factor."""

    excess_return: pd.DataFrame
    label_status: pd.DataFrame
    label_end_value: pd.DataFrame
    label_end_date: pd.DataFrame
    label_available_at: pd.DataFrame
    evidence_id: pd.DataFrame

    def status_counts(self) -> dict[str, int]:
        values = self.label_status.to_numpy(dtype=object).reshape(-1)
        counts = pd.Series(values, dtype=object).value_counts(dropna=False)
        return {str(key): int(value) for key, value in counts.items()}


class UnresolvedTerminalLabelsError(RuntimeError):
    """Raised when an unresolved terminal label enters a training window."""

    def __init__(
        self,
        *,
        signal_date: pd.Timestamp,
        count: int,
        samples: list[str],
    ) -> None:
        self.signal_date = pd.Timestamp(signal_date)
        self.count = int(count)
        self.samples = tuple(samples)
        sample_text = ", ".join(samples)
        super().__init__(
            "causal K-line research gate failed: "
            f"{count} unresolved long-missing/terminal labels were observable by "
            f"{self.signal_date.date()}; samples={sample_text}. "
            "Provide confirmed terminal cash evidence before computing IC."
        )


def stock_amihud_score(
    stock_close: pd.DataFrame,
    stock_amount: pd.DataFrame,
    *,
    window: int = AMIHUD_WINDOW,
    min_periods: int = AMIHUD_MIN_PERIODS,
    max_abs_return: float = STOCK_RETURN_GUARD,
) -> pd.DataFrame:
    """Favor high trailing stock illiquidity under the frozen hypothesis."""
    _validate_window(window, min_periods)
    close, amount = stock_close.align(stock_amount, join="outer")
    returns = observed_simple_returns(
        close,
        max_abs_return=max_abs_return,
    )
    amount = amount.apply(pd.to_numeric, errors="coerce")
    amount = amount.where(amount.gt(0))
    illiquidity = returns.abs() / amount
    trailing = illiquidity.rolling(
        window,
        min_periods=min_periods,
    ).mean()
    return -np.log(trailing.where(trailing > 0))


def candle_pattern_codes(
    open_wide: pd.DataFrame,
    high_wide: pd.DataFrame,
    low_wide: pd.DataFrame,
    close_wide: pd.DataFrame,
    *,
    body_threshold: float = 0.02,
    shadow_threshold: float = 0.01,
) -> pd.DataFrame:
    """Encode four frozen candle flags into integer patterns 0..15."""
    if body_threshold <= 0 or shadow_threshold <= 0:
        raise ValueError("candle thresholds must be positive")
    frames = {
        "open": open_wide,
        "high": high_wide,
        "low": low_wide,
        "close": close_wide,
    }
    _require_same_axes(frames)
    previous_close = close_wide.shift(1)
    body_high = open_wide.where(open_wide.ge(close_wide), close_wide)
    body_low = open_wide.where(open_wide.le(close_wide), close_wide)
    valid = (
        open_wide.gt(0)
        & high_wide.gt(0)
        & low_wide.gt(0)
        & close_wide.gt(0)
        & previous_close.gt(0)
        & high_wide.ge(body_high)
        & low_wide.le(body_low)
    )
    bullish = close_wide.ge(open_wide)
    large_body = close_wide.sub(open_wide).abs().div(previous_close).gt(
        body_threshold,
    )
    upper_shadow = high_wide.sub(body_high).div(previous_close).gt(shadow_threshold)
    lower_shadow = (
        body_low
        .sub(low_wide)
        .div(previous_close)
        .gt(shadow_threshold)
    )
    code = (
        bullish.astype(int) * 8
        + large_body.astype(int) * 4
        + upper_shadow.astype(int) * 2
        + lower_shadow.astype(int)
    )
    return code.where(valid).astype(float)


def build_kline_forward_labels(
    cb_close: pd.DataFrame,
    benchmark_close: pd.Series,
    *,
    horizon: int = KLINE_HORIZON,
    max_temporary_gap: int = KLINE_MAX_TEMPORARY_GAP,
    corporate_actions: pd.DataFrame | None = None,
) -> KlineForwardLabelResult:
    """Build point-in-time forward labels without silently dropping delistings.

    Exact-horizon closes retain the original fixed-horizon definition.  If the
    bond is temporarily unpriced at the horizon but resumes within
    ``max_temporary_gap`` market rows, the first resumed close and same-date
    benchmark close form a delayed executable label.  A confirmed official
    redemption or maturity cash amount can value a bond that terminated by the
    horizon.  All other sufficiently seasoned long-missing observations remain
    explicit unresolved terminal labels; data-tail observations remain immature.
    """
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    if max_temporary_gap <= 0:
        raise ValueError("max_temporary_gap must be positive")
    if not cb_close.index.is_unique or not cb_close.index.is_monotonic_increasing:
        raise ValueError("cb_close index must be unique and increasing")

    index = pd.DatetimeIndex(pd.to_datetime(cb_close.index))
    close = cb_close.apply(pd.to_numeric, errors="coerce")
    close.index = index
    benchmark = _normalise_benchmark(benchmark_close, index)
    terminal_actions = _prepare_terminal_cash_actions(
        _load_default_corporate_actions()
        if corporate_actions is None
        else corporate_actions
    )

    shape = close.shape
    returns = np.full(shape, np.nan, dtype=float)
    end_values = np.full(shape, np.nan, dtype=float)
    statuses = np.full(shape, LABEL_NO_BASE_PRICE, dtype=object)
    end_dates = np.full(shape, np.datetime64("NaT"), dtype="datetime64[ns]")
    available_at = np.full(shape, np.datetime64("NaT"), dtype="datetime64[ns]")
    evidence = np.full(shape, "", dtype=object)
    benchmark_values = benchmark.to_numpy(dtype=float)
    close_values = close.to_numpy(dtype=float)
    n_rows = len(index)

    for column_position, column in enumerate(close.columns):
        prices = close_values[:, column_position]
        observed = np.flatnonzero(np.isfinite(prices) & (prices > 0))
        if not len(observed):
            continue
        actions = terminal_actions.get(str(column).zfill(6))
        for origin in observed:
            target = origin + horizon
            if target >= n_rows:
                statuses[origin, column_position] = LABEL_DATA_TAIL_IMMATURE
                continue

            target_price = prices[target]
            if np.isfinite(target_price) and target_price > 0:
                _store_kline_label(
                    returns,
                    end_values,
                    statuses,
                    end_dates,
                    available_at,
                    evidence,
                    row=origin,
                    column=column_position,
                    base_price=prices[origin],
                    end_price=target_price,
                    base_benchmark=benchmark_values[origin],
                    end_benchmark=benchmark_values[target],
                    end_date=index[target],
                    available_date=index[target],
                    status=LABEL_OBSERVED,
                )
                continue

            next_offset = int(np.searchsorted(observed, target + 1))
            resumed = (
                int(observed[next_offset])
                if next_offset < len(observed)
                else None
            )
            if resumed is not None and resumed <= target + max_temporary_gap:
                _store_kline_label(
                    returns,
                    end_values,
                    statuses,
                    end_dates,
                    available_at,
                    evidence,
                    row=origin,
                    column=column_position,
                    base_price=prices[origin],
                    end_price=prices[resumed],
                    base_benchmark=benchmark_values[origin],
                    end_benchmark=benchmark_values[resumed],
                    end_date=index[resumed],
                    available_date=index[resumed],
                    status=LABEL_TEMPORARY_RESOLVED,
                )
                continue

            action = _terminal_cash_by_target(
                actions,
                after=index[origin],
                by=index[target],
            )
            if action is not None:
                available_date = max(
                    index[target],
                    pd.Timestamp(action["known_at"]),
                    pd.Timestamp(action["effective_date"]),
                )
                _store_kline_label(
                    returns,
                    end_values,
                    statuses,
                    end_dates,
                    available_at,
                    evidence,
                    row=origin,
                    column=column_position,
                    base_price=prices[origin],
                    end_price=float(action["cash_per_bond"]),
                    base_benchmark=benchmark_values[origin],
                    end_benchmark=benchmark_values[target],
                    end_date=index[target],
                    available_date=available_date,
                    status=LABEL_CONFIRMED_TERMINAL,
                    evidence_id=str(action["evidence_id"]),
                )
                continue

            seasoned_at = target + max_temporary_gap
            if seasoned_at >= n_rows:
                statuses[origin, column_position] = LABEL_DATA_TAIL_IMMATURE
                continue
            statuses[origin, column_position] = LABEL_UNRESOLVED_TERMINAL
            end_dates[origin, column_position] = index[target].to_datetime64()
            available_at[origin, column_position] = index[
                seasoned_at
            ].to_datetime64()

    axes = {"index": index, "columns": close.columns}
    return KlineForwardLabelResult(
        excess_return=pd.DataFrame(returns, **axes),
        label_status=pd.DataFrame(statuses, **axes),
        label_end_value=pd.DataFrame(end_values, **axes),
        label_end_date=pd.DataFrame(end_dates, **axes),
        label_available_at=pd.DataFrame(available_at, **axes),
        evidence_id=pd.DataFrame(evidence, **axes),
    )


def causal_kline_pattern_score(
    pattern_codes: pd.DataFrame,
    cb_close: pd.DataFrame,
    benchmark_close: pd.Series,
    *,
    signal_dates: pd.Index | None = None,
    train_days: int = KLINE_TRAIN_DAYS,
    horizon: int = KLINE_HORIZON,
    recent_days: int = KLINE_RECENT_DAYS,
    half_life: float = KLINE_HALF_LIFE,
    min_pattern_obs: int = KLINE_MIN_PATTERN_OBS,
    min_recent_obs: int = KLINE_MIN_RECENT_OBS,
    max_temporary_gap: int = KLINE_MAX_TEMPORARY_GAP,
    corporate_actions: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Build a causal pattern score using only labels completed by signal day."""
    _validate_window(train_days, 1)
    _validate_window(recent_days, min_recent_obs)
    if horizon <= 0:
        raise ValueError("horizon must be positive")
    if half_life <= 0:
        raise ValueError("half_life must be positive")
    if min_pattern_obs <= 0:
        raise ValueError("min_pattern_obs must be positive")
    if not pattern_codes.index.equals(cb_close.index) or not pattern_codes.columns.equals(
        cb_close.columns,
    ):
        raise ValueError("pattern_codes axes must match cb_close")

    index = pd.DatetimeIndex(cb_close.index)
    forward = build_kline_forward_labels(
        cb_close,
        benchmark_close,
        horizon=horizon,
        max_temporary_gap=max_temporary_gap,
        corporate_actions=corporate_actions,
    )

    eval_dates = (
        index
        if signal_dates is None
        else index.intersection(pd.DatetimeIndex(signal_dates))
    )
    positions = {pd.Timestamp(day): pos for pos, day in enumerate(index)}
    patterns = pattern_codes.to_numpy(dtype=float)
    labels = forward.excess_return.to_numpy(dtype=float)
    label_status = forward.label_status.to_numpy(dtype=object)
    label_available = forward.label_available_at.to_numpy(dtype="datetime64[ns]")
    _raise_for_unresolved_terminal_labels(
        patterns,
        label_status,
        label_available,
        index=index,
        columns=cb_close.columns,
        eval_dates=eval_dates,
    )
    out = pd.DataFrame(
        np.nan,
        index=index,
        columns=cb_close.columns,
        dtype=float,
    )
    ages = np.arange(recent_days - 1, -1, -1, dtype=float)
    recent_weights = np.power(2.0, -ages / float(half_life))[:, None]

    for day in eval_dates:
        position = positions[pd.Timestamp(day)]
        train_end = position - horizon
        if train_end < 0:
            continue
        train_start = max(0, train_end - train_days + 1)
        train_pattern = patterns[train_start:train_end + 1].reshape(-1)
        train_label = labels[train_start:train_end + 1].reshape(-1)
        train_available = label_available[train_start:train_end + 1].reshape(-1)
        pattern_candidate = (
            np.isfinite(train_pattern)
            & (train_pattern >= 0)
            & (train_pattern < 16)
        )
        valid = (
            pattern_candidate
            & np.isfinite(train_label)
            & (train_available <= np.datetime64(day, "ns"))
        )
        if not valid.any():
            continue
        pattern_int = train_pattern[valid].astype(int)
        label_valid = train_label[valid]
        counts = np.bincount(pattern_int, minlength=16).astype(float)
        sums = np.bincount(
            pattern_int,
            weights=label_valid,
            minlength=16,
        )
        squared = np.bincount(
            pattern_int,
            weights=label_valid**2,
            minlength=16,
        )
        mean = np.divide(
            sums,
            counts,
            out=np.full(16, np.nan),
            where=counts > 0,
        )
        variance = np.divide(
            squared,
            counts,
            out=np.full(16, np.nan),
            where=counts > 0,
        ) - mean**2
        std = np.sqrt(np.maximum(variance, 0.0))
        pattern_score = np.divide(
            mean,
            std,
            out=np.full(16, np.nan),
            where=(counts >= min_pattern_obs) & (std > 0),
        )

        recent_start = max(0, position - recent_days + 1)
        recent_pattern = patterns[recent_start:position + 1]
        weight_slice = recent_weights[-len(recent_pattern):]
        valid_pattern = (
            np.isfinite(recent_pattern)
            & (recent_pattern >= 0)
            & (recent_pattern < 16)
        )
        pattern_index = np.where(valid_pattern, recent_pattern, 0).astype(int)
        mapped = pattern_score[pattern_index]
        mapped = np.where(valid_pattern & np.isfinite(mapped), mapped, np.nan)
        weighted = np.where(np.isfinite(mapped), mapped * weight_slice, 0.0)
        denominator = np.where(np.isfinite(mapped), weight_slice, 0.0).sum(axis=0)
        n_recent = np.isfinite(mapped).sum(axis=0)
        kp = np.divide(
            weighted.sum(axis=0),
            denominator,
            out=np.full(mapped.shape[1], np.nan),
            where=(denominator > 0) & (n_recent >= min_recent_obs),
        )
        out.loc[day] = -kp
    return out


def _raise_for_unresolved_terminal_labels(
    patterns: np.ndarray,
    label_status: np.ndarray,
    label_available: np.ndarray,
    *,
    index: pd.DatetimeIndex,
    columns: pd.Index,
    eval_dates: pd.DatetimeIndex,
) -> None:
    if not len(eval_dates):
        return
    pattern_candidate = (
        np.isfinite(patterns)
        & (patterns >= 0)
        & (patterns < 16)
    )
    unresolved = pattern_candidate & (label_status == LABEL_UNRESOLVED_TERMINAL)
    if not unresolved.any():
        return
    last_eval = np.datetime64(pd.Timestamp(eval_dates.max()), "ns")
    matured = unresolved & (label_available <= last_eval)
    if not matured.any():
        return
    first_available = label_available[matured].min()
    signal_date = next(
        pd.Timestamp(day)
        for day in eval_dates
        if np.datetime64(pd.Timestamp(day), "ns") >= first_available
    )
    visible = matured & (
        label_available <= np.datetime64(signal_date, "ns")
    )
    coordinates = np.argwhere(visible)
    samples = [
        f"{index[int(row)].date()}/{columns[int(column)]}"
        for row, column in coordinates[:5]
    ]
    raise UnresolvedTerminalLabelsError(
        signal_date=signal_date,
        count=int(visible.sum()),
        samples=samples,
    )


def _normalise_benchmark(
    benchmark_close: pd.Series,
    index: pd.DatetimeIndex,
) -> pd.Series:
    benchmark = pd.to_numeric(benchmark_close, errors="coerce").copy()
    benchmark.index = pd.to_datetime(benchmark.index)
    benchmark = benchmark.sort_index()
    benchmark = benchmark[~benchmark.index.duplicated(keep="last")].reindex(index)
    return benchmark.where(benchmark > 0)


def _load_default_corporate_actions() -> pd.DataFrame:
    try:
        from src.data.corporate_actions import load_history

        return load_history()
    except FileNotFoundError:
        return pd.DataFrame()


def _prepare_terminal_cash_actions(
    corporate_actions: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    if corporate_actions is None or corporate_actions.empty:
        return {}
    required = {
        "bond_code",
        "event_type",
        "known_at",
        "effective_date",
        "cash_per_bond",
        "cash_basis",
        "match_state",
        "status",
    }
    if not required.issubset(corporate_actions.columns):
        return {}
    actions = corporate_actions.copy()
    actions["bond_code"] = actions["bond_code"].astype(str).str.zfill(6)
    actions["known_at"] = pd.to_datetime(actions["known_at"], errors="coerce")
    actions["effective_date"] = pd.to_datetime(
        actions["effective_date"],
        errors="coerce",
    )
    actions["cash_per_bond"] = pd.to_numeric(
        actions["cash_per_bond"].astype(str).str.replace(",", "", regex=False),
        errors="coerce",
    )
    event_id = actions.get(
        "event_id",
        pd.Series("", index=actions.index, dtype=object),
    ).fillna("").astype(str)
    announcement_id = actions.get(
        "announcement_id",
        pd.Series("", index=actions.index, dtype=object),
    ).fillna("").astype(str)
    actions["evidence_id"] = event_id.where(event_id.ne(""), announcement_id)
    valid = (
        actions["event_type"].isin(
            {"OFFICIAL_REDEEM", "OFFICIAL_MATURITY_REDEMPTION"},
        )
        & actions["match_state"].eq("MATCHED")
        & actions["status"].eq("ACTIVE")
        & actions["known_at"].notna()
        & actions["effective_date"].notna()
        & actions["cash_per_bond"].gt(0)
        & actions["cash_basis"].fillna("").astype(str).str.strip().ne("")
        & actions["evidence_id"].str.strip().ne("")
    )
    actions = actions.loc[
        valid,
        [
            "bond_code",
            "known_at",
            "effective_date",
            "cash_per_bond",
            "evidence_id",
        ],
    ].copy()
    if actions.empty:
        return {}
    key = ["bond_code", "effective_date"]
    conflict = actions.groupby(key)["cash_per_bond"].transform("nunique").gt(1)
    actions = actions.loc[~conflict].drop_duplicates(
        key + ["cash_per_bond"],
        keep="last",
    )
    return {
        code: group.sort_values(["effective_date", "known_at"]).reset_index(
            drop=True,
        )
        for code, group in actions.groupby("bond_code", sort=False)
    }


def _terminal_cash_by_target(
    actions: pd.DataFrame | None,
    *,
    after: pd.Timestamp,
    by: pd.Timestamp,
) -> pd.Series | None:
    if actions is None or actions.empty:
        return None
    eligible = actions.loc[
        actions["effective_date"].gt(after)
        & actions["effective_date"].le(by)
    ]
    if eligible.empty:
        return None
    return eligible.iloc[0]


def _store_kline_label(
    returns: np.ndarray,
    end_values: np.ndarray,
    statuses: np.ndarray,
    end_dates: np.ndarray,
    available_at: np.ndarray,
    evidence: np.ndarray,
    *,
    row: int,
    column: int,
    base_price: float,
    end_price: float,
    base_benchmark: float,
    end_benchmark: float,
    end_date: pd.Timestamp,
    available_date: pd.Timestamp,
    status: str,
    evidence_id: str = "",
) -> None:
    end_values[row, column] = float(end_price)
    end_dates[row, column] = pd.Timestamp(end_date).to_datetime64()
    available_at[row, column] = pd.Timestamp(available_date).to_datetime64()
    evidence[row, column] = evidence_id
    if not (
        np.isfinite(base_benchmark)
        and base_benchmark > 0
        and np.isfinite(end_benchmark)
        and end_benchmark > 0
    ):
        statuses[row, column] = LABEL_BENCHMARK_UNAVAILABLE
        return
    returns[row, column] = (
        float(end_price) / float(base_price)
        - float(end_benchmark) / float(base_benchmark)
    )
    statuses[row, column] = status


def _validate_window(window: int, min_periods: int) -> None:
    if window <= 0:
        raise ValueError("window must be positive")
    if min_periods <= 0 or min_periods > window:
        raise ValueError("min_periods must be in [1, window]")


def _require_same_axes(frames: dict[str, pd.DataFrame]) -> None:
    first_name, first = next(iter(frames.items()))
    for name, frame in frames.items():
        if not frame.index.equals(first.index) or not frame.columns.equals(first.columns):
            raise ValueError(f"{name} axes must match {first_name}")
