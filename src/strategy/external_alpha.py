"""Pre-registered convertible-bond alpha candidates sourced from external research.

All outputs are ``date x bond_code`` score tables where a lower value is
preferred.  Every rolling calculation includes only the signal-day observation
and earlier data.  The backtest engine is responsible for next-open execution.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.strategy.recent_factors import STOCK_RETURN_GUARD, simple_returns

RETURN_WINDOW = 10
RETURN_MIN_PERIODS = 8
VOLUME_FAST_WINDOW = 5
VOLUME_SLOW_WINDOW = 20
VOLUME_SLOW_MIN_PERIODS = 15
NEUTRALIZATION_MIN_COUNT = 20

FACTOR_NAMES = (
    "stock_cb_gap_10_premium_neutral",
    "premium_volume_confirmation",
)


def trailing_compounded_return(
    prices: pd.DataFrame,
    *,
    window: int = RETURN_WINDOW,
    min_periods: int = RETURN_MIN_PERIODS,
    max_abs_daily_return: float | None = None,
) -> pd.DataFrame:
    """Compound current/past simple returns over a fixed trailing window."""
    _validate_window(window, min_periods)
    daily = simple_returns(prices, max_abs_return=max_abs_daily_return)
    daily = daily.where(daily > -1.0)
    log_return = np.log1p(daily)
    counts = daily.rolling(window, min_periods=1).count()
    compounded = np.expm1(log_return.rolling(window, min_periods=1).sum())
    return compounded.where(counts >= min_periods)


def cross_sectional_rank_residual(
    signal: pd.DataFrame,
    control: pd.DataFrame,
    *,
    min_count: int = NEUTRALIZATION_MIN_COUNT,
) -> pd.DataFrame:
    """Remove each day's linear exposure to a control using robust ranks.

    Both variables are first converted to cross-sectional percentile ranks.
    The returned residual is therefore scale-free.  A lower residual means the
    signal is unusually low after accounting for the control rank.
    """
    if min_count < 2:
        raise ValueError("min_count must be at least 2")
    left, right = signal.align(control, join="outer")
    out = pd.DataFrame(np.nan, index=left.index, columns=left.columns, dtype=float)
    for day in left.index:
        y = pd.to_numeric(left.loc[day], errors="coerce")
        x = pd.to_numeric(right.loc[day], errors="coerce")
        valid = y.notna() & x.notna()
        if int(valid.sum()) < min_count:
            continue
        y_rank = y[valid].rank(method="average", pct=True)
        x_rank = x[valid].rank(method="average", pct=True)
        y_centered = y_rank - y_rank.mean()
        x_centered = x_rank - x_rank.mean()
        denominator = float(x_centered.pow(2).sum())
        beta = (
            float((x_centered * y_centered).sum()) / denominator
            if denominator > 0 else 0.0
        )
        out.loc[day, valid] = y_centered - beta * x_centered
    return out


def stock_cb_gap_signal(
    stock_close_wide: pd.DataFrame,
    cb_close_wide: pd.DataFrame,
    premium_wide: pd.DataFrame,
    *,
    window: int = RETURN_WINDOW,
    min_periods: int = RETURN_MIN_PERIODS,
    stock_return_guard: float = STOCK_RETURN_GUARD,
    neutralization_min_count: int = NEUTRALIZATION_MIN_COUNT,
) -> pd.DataFrame:
    """Premium-neutralized CB-minus-stock trailing-return gap.

    A low score means the underlying stock rose more (or fell less) than the
    convertible bond over the same trailing window, beyond the relationship
    explained by the bond's current conversion-premium rank.  This is the
    report-motivated "stock pulled first, bond lagged" catch-up hypothesis.
    """
    index, columns = cb_close_wide.index, cb_close_wide.columns
    cb_close = cb_close_wide.reindex(index=index, columns=columns)
    stock_close = stock_close_wide.reindex(index=index, columns=columns)
    premium = premium_wide.reindex(index=index, columns=columns)
    cb_return = trailing_compounded_return(
        cb_close, window=window, min_periods=min_periods,
    )
    stock_return = trailing_compounded_return(
        stock_close,
        window=window,
        min_periods=min_periods,
        max_abs_daily_return=stock_return_guard,
    )
    raw_gap = cb_return - stock_return
    return cross_sectional_rank_residual(
        raw_gap,
        premium,
        min_count=neutralization_min_count,
    )


def volume_acceleration(
    volume_wide: pd.DataFrame,
    *,
    fast_window: int = VOLUME_FAST_WINDOW,
    slow_window: int = VOLUME_SLOW_WINDOW,
    slow_min_periods: int = VOLUME_SLOW_MIN_PERIODS,
) -> pd.DataFrame:
    """Log ratio of recent volume to the preceding, non-overlapping baseline."""
    _validate_window(slow_window, slow_min_periods)
    if fast_window <= 0:
        raise ValueError("fast_window must be positive")
    numeric = volume_wide.apply(pd.to_numeric, errors="coerce")
    recent = numeric.rolling(fast_window, min_periods=fast_window).mean()
    prior = numeric.shift(fast_window).rolling(
        slow_window,
        min_periods=slow_min_periods,
    ).mean()
    ratio = recent / prior.where(prior > 0)
    return np.log(ratio.where(ratio > 0)).replace([np.inf, -np.inf], np.nan)


def premium_volume_confirmation_score(
    premium_wide: pd.DataFrame,
    volume_wide: pd.DataFrame,
) -> pd.DataFrame:
    """Equal-rank blend of low premium and improving trading activity."""
    premium, volume = premium_wide.align(volume_wide, join="outer")
    acceleration = volume_acceleration(volume)
    low_premium_rank = premium.rank(axis=1, pct=True, ascending=True)
    high_acceleration_rank = acceleration.rank(axis=1, pct=True, ascending=False)
    score = 0.5 * low_premium_rank + 0.5 * high_acceleration_rank
    return score.where(premium.notna() & acceleration.notna())


def build_external_alpha_signals(
    stock_close_wide: pd.DataFrame,
    cb_close_wide: pd.DataFrame,
    premium_wide: pd.DataFrame,
    volume_wide: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Build the two frozen literature-led score tables."""
    return {
        "stock_cb_gap_10_premium_neutral": stock_cb_gap_signal(
            stock_close_wide,
            cb_close_wide,
            premium_wide,
        ),
        "premium_volume_confirmation": premium_volume_confirmation_score(
            premium_wide,
            volume_wide,
        ),
    }


def _validate_window(window: int, min_periods: int) -> None:
    if window <= 0:
        raise ValueError("window must be positive")
    if min_periods <= 0 or min_periods > window:
        raise ValueError("min_periods must be in [1, window]")
