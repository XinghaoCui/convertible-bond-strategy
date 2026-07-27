"""Pre-registered OHLC factors reproduced from convertible-bond research.

Every function returns a ``date x bond_code`` score where lower is preferred.
Rolling calculations use only the current row and earlier observed rows.  The
backtest engine is responsible for next-trading-day execution.
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

AMP_WINDOW = 20
AMP_MIN_PERIODS = 15
PRICE_TO_HIGH_WINDOW = 60
PRICE_TO_HIGH_MIN_PERIODS = 40
PRICE_JUMP_GUARD = 0.22
IDEAL_AMPLITUDE_TAIL = 0.25

FACTOR_NAMES = (
    "stock_minus_cb_amplitude_20",
    "cb_ideal_amplitude_20",
    "stock_price_to_high_60",
)


def daily_amplitude(high: pd.DataFrame, low: pd.DataFrame) -> pd.DataFrame:
    """Compute ``high / low - 1`` and reject impossible OHLC observations."""
    _validate_frame(high, "high")
    _validate_frame(low, "low")
    high_numeric, low_numeric = high.align(low, join="outer")
    high_numeric = high_numeric.apply(pd.to_numeric, errors="coerce")
    low_numeric = low_numeric.apply(pd.to_numeric, errors="coerce")
    valid = (
        np.isfinite(high_numeric)
        & np.isfinite(low_numeric)
        & high_numeric.gt(0)
        & low_numeric.gt(0)
        & high_numeric.ge(low_numeric)
    )
    return (high_numeric / low_numeric - 1.0).where(valid)


def rolling_valid_mean(
    values: pd.DataFrame,
    *,
    window: int,
    min_periods: int,
) -> pd.DataFrame:
    """Rolling mean over each instrument's last valid observations.

    Suspensions do not become artificial zero-amplitude days.  A result is
    emitted only on a date where the instrument itself has an observation.
    """
    _validate_window(window, min_periods)
    _validate_frame(values, "values")
    out = pd.DataFrame(index=values.index, columns=values.columns, dtype=float)
    for column in values.columns:
        observed = pd.to_numeric(values[column], errors="coerce").dropna()
        if observed.empty:
            continue
        rolled = observed.rolling(window, min_periods=min_periods).mean()
        out.loc[rolled.index, column] = rolled
    return out


def amplitude_gap_score(
    cb_high: pd.DataFrame,
    cb_low: pd.DataFrame,
    stock_high: pd.DataFrame,
    stock_low: pd.DataFrame,
    *,
    window: int = AMP_WINDOW,
    min_periods: int = AMP_MIN_PERIODS,
) -> pd.DataFrame:
    """Favor a large stock-minus-bond trailing amplitude gap.

    The source factor direction is positive for
    ``mean(stock amplitude) - mean(CB amplitude)``.  Scores are negated so the
    project-wide convention remains lower-is-better.
    """
    _validate_window(window, min_periods)
    cb_amp = daily_amplitude(cb_high, cb_low)
    stock_amp = daily_amplitude(stock_high, stock_low)
    cb_amp, stock_amp = cb_amp.align(stock_amp, join="outer")
    # Use the same observed dates for both legs.  Otherwise a suspension in
    # only one market would make "20 days" refer to different calendar spans.
    paired_difference = (stock_amp - cb_amp).where(
        stock_amp.notna() & cb_amp.notna(),
    )
    raw = rolling_valid_mean(
        paired_difference,
        window=window,
        min_periods=min_periods,
    )
    return -raw


def ideal_amplitude_score(
    cb_high: pd.DataFrame,
    cb_low: pd.DataFrame,
    cb_close: pd.DataFrame,
    *,
    window: int = AMP_WINDOW,
    min_periods: int = AMP_MIN_PERIODS,
    tail_fraction: float = IDEAL_AMPLITUDE_TAIL,
) -> pd.DataFrame:
    """Compute ``V_high - V_low`` from high- and low-price days.

    For each instrument and signal date, ``V_high`` is mean amplitude on the
    highest-close tail of the trailing observed window; ``V_low`` is the same
    statistic on the lowest-close tail.  The frozen research direction favors
    a smaller raw value, so no sign flip is needed.
    """
    _validate_window(window, min_periods)
    _validate_frame(cb_high, "cb_high")
    _validate_frame(cb_low, "cb_low")
    _validate_frame(cb_close, "cb_close")
    if not 0 < tail_fraction <= 0.5:
        raise ValueError("tail_fraction must be in (0, 0.5]")

    high, low = cb_high.align(cb_low, join="outer")
    amplitude = daily_amplitude(high, low)
    amplitude, close = amplitude.align(cb_close, join="outer")
    close = close.apply(pd.to_numeric, errors="coerce")
    high = high.reindex(index=amplitude.index, columns=amplitude.columns)
    low = low.reindex(index=amplitude.index, columns=amplitude.columns)
    valid_close = (
        np.isfinite(close)
        & close.gt(0)
        & close.ge(low)
        & close.le(high)
    )
    close = close.where(valid_close)
    out = pd.DataFrame(
        index=amplitude.index,
        columns=amplitude.columns,
        dtype=float,
    )
    for column in amplitude.columns:
        observed = pd.concat(
            [
                amplitude[column].rename("amplitude"),
                close[column].rename("close"),
            ],
            axis=1,
        ).dropna()
        if observed.empty:
            continue
        for position in range(min_periods - 1, len(observed)):
            start = max(0, position - window + 1)
            trailing = observed.iloc[start:position + 1]
            if len(trailing) < min_periods:
                continue
            if trailing["close"].nunique() < 2:
                continue
            tail_size = max(1, int(math.floor(len(trailing) * tail_fraction)))
            ordered = trailing.sort_values("close", kind="mergesort")
            low_days = ordered.iloc[:tail_size]
            high_days = ordered.iloc[-tail_size:]
            value = (
                float(high_days["amplitude"].mean())
                - float(low_days["amplitude"].mean())
            )
            out.at[observed.index[position], column] = value
    return out


def stock_price_to_high_score(
    stock_close: pd.DataFrame,
    *,
    window: int = PRICE_TO_HIGH_WINDOW,
    min_periods: int = PRICE_TO_HIGH_MIN_PERIODS,
    max_abs_return: float = PRICE_JUMP_GUARD,
) -> pd.DataFrame:
    """Favor stocks trading near their trailing high.

    Source stock prices are unadjusted.  A trailing window containing a daily
    jump beyond ``max_abs_return`` is therefore suppressed so a split or rights
    event cannot masquerade as price momentum.
    """
    _validate_window(window, min_periods)
    _validate_frame(stock_close, "stock_close")
    if max_abs_return <= 0:
        raise ValueError("max_abs_return must be positive")
    out = pd.DataFrame(
        index=stock_close.index,
        columns=stock_close.columns,
        dtype=float,
    )
    for column in stock_close.columns:
        observed = pd.to_numeric(
            stock_close[column], errors="coerce",
        ).dropna()
        observed = observed[observed > 0]
        if observed.empty:
            continue
        trailing_high = observed.rolling(
            window, min_periods=min_periods,
        ).max()
        positions = pd.Series(
            np.arange(len(stock_close.index), dtype=float),
            index=stock_close.index,
        ).reindex(observed.index)
        consecutive = positions.diff().eq(1.0)
        jump = (
            observed.pct_change(fill_method=None).abs().gt(max_abs_return)
            & consecutive
        )
        contaminated = jump.rolling(window, min_periods=1).max().astype(bool)
        raw = (observed / trailing_high).where(~contaminated)
        out.loc[raw.index, column] = -raw
    return out


def build_literature_ohlc_signals(
    cb_high: pd.DataFrame,
    cb_low: pd.DataFrame,
    cb_close: pd.DataFrame,
    stock_high: pd.DataFrame,
    stock_low: pd.DataFrame,
    stock_close: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Build the three pre-registered literature-reproduction scores."""
    frames = {
        "cb_high": cb_high,
        "cb_low": cb_low,
        "cb_close": cb_close,
        "stock_high": stock_high,
        "stock_low": stock_low,
        "stock_close": stock_close,
    }
    _require_same_axes(frames)
    index, columns = cb_close.index, cb_close.columns

    def aligned(frame: pd.DataFrame) -> pd.DataFrame:
        return frame.reindex(index=index, columns=columns)

    return {
        "stock_minus_cb_amplitude_20": amplitude_gap_score(
            aligned(cb_high),
            aligned(cb_low),
            aligned(stock_high),
            aligned(stock_low),
        ),
        "cb_ideal_amplitude_20": ideal_amplitude_score(
            aligned(cb_high),
            aligned(cb_low),
            aligned(cb_close),
        ),
        "stock_price_to_high_60": stock_price_to_high_score(
            aligned(stock_close),
        ),
    }


def _validate_window(window: int, min_periods: int) -> None:
    if window <= 0:
        raise ValueError("window must be positive")
    if min_periods <= 0 or min_periods > window:
        raise ValueError("min_periods must be in [1, window]")


def _validate_frame(frame: pd.DataFrame, name: str) -> None:
    if frame.index.has_duplicates:
        raise ValueError(f"{name} index must not contain duplicate dates")
    if not frame.index.is_monotonic_increasing:
        raise ValueError(f"{name} index must be sorted ascending")
    if frame.columns.has_duplicates:
        raise ValueError(f"{name} columns must be unique")


def _require_same_axes(frames: dict[str, pd.DataFrame]) -> None:
    first_name, first = next(iter(frames.items()))
    _validate_frame(first, first_name)
    for name, frame in frames.items():
        _validate_frame(frame, name)
        if not frame.index.equals(first.index) or not frame.columns.equals(first.columns):
            raise ValueError(
                f"{name} axes must match {first_name}; map stock codes to bond "
                "codes before building signals"
            )
