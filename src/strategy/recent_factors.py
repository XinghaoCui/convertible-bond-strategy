"""Frozen recent-market factor candidates for convertible-bond research.

All outputs are ``date x bond_code`` score tables where a lower value is
preferred.  Rolling statistics include the signal-day close and never use a
future row; the backtest engine is responsible for next-trading-day execution.

The stock history in this repository is unadjusted because it is also used to
reconstruct historical conversion value.  ``simple_returns`` therefore drops
large one-day stock moves instead of clipping them, so obvious split/rights
mechanics do not become a volatility signal.  This is only a guardrail: small
cash-dividend jumps can remain in the series and are documented as a limitation.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 244
WINDOW = 40
MIN_PERIODS = 20
STOCK_RETURN_GUARD = 0.22

FACTOR_NAMES = (
    "stock_downside_vol_40",
    "stock_rsj_40",
    "cb_rsj_40",
    "cheap_option_proxy_40",
)


def simple_returns(
    prices: pd.DataFrame,
    *,
    max_abs_return: float | None = None,
) -> pd.DataFrame:
    """Return close-to-close simple returns using only current/past prices.

    A return is defined only when both the current and immediately preceding
    market-trading-day closes are valid.  Suspension days therefore remain
    missing, and a cumulative move on the first quoted day after a gap is not
    treated as an ordinary one-day return.  If ``max_abs_return`` is supplied,
    observations strictly outside that band become missing; they are not
    winsorized into fake returns.
    """
    if max_abs_return is not None and max_abs_return <= 0:
        raise ValueError("max_abs_return must be positive or None")
    numeric = prices.apply(pd.to_numeric, errors="coerce")
    returns = numeric.pct_change(fill_method=None)
    if max_abs_return is not None:
        returns = returns.where(returns.abs() <= float(max_abs_return))
    return returns


def downside_semivolatility(
    returns: pd.DataFrame,
    *,
    window: int = WINDOW,
    min_periods: int = MIN_PERIODS,
    annualization: int = TRADING_DAYS,
) -> pd.DataFrame:
    """Annualized downside semivolatility over a trailing window."""
    _validate_window(window, min_periods)
    if annualization <= 0:
        raise ValueError("annualization must be positive")
    downside_squared = returns.where(returns < 0, 0.0).pow(2).where(returns.notna())
    mean_square = downside_squared.rolling(window, min_periods=min_periods).mean()
    return np.sqrt(float(annualization) * mean_square)


def realized_volatility(
    returns: pd.DataFrame,
    *,
    window: int = WINDOW,
    min_periods: int = MIN_PERIODS,
    annualization: int = TRADING_DAYS,
) -> pd.DataFrame:
    """Annualized trailing standard deviation of daily returns."""
    _validate_window(window, min_periods)
    if annualization <= 0:
        raise ValueError("annualization must be positive")
    return returns.rolling(window, min_periods=min_periods).std() * np.sqrt(
        float(annualization)
    )


def realized_signed_jump(
    returns: pd.DataFrame,
    *,
    window: int = WINDOW,
    min_periods: int = MIN_PERIODS,
) -> pd.DataFrame:
    """Compute RSJ = (positive semivariance - negative semivariance) / total.

    RSJ lies in [-1, 1] when defined.  Positive values mean more of the recent
    squared return came from up days.  Flat windows have no signed information
    and remain missing rather than being assigned zero.
    """
    _validate_window(window, min_periods)
    valid = returns.notna()
    positive = returns.where(returns > 0, 0.0).pow(2).where(valid)
    negative = returns.where(returns < 0, 0.0).pow(2).where(valid)
    positive_sum = positive.rolling(window, min_periods=min_periods).sum()
    negative_sum = negative.rolling(window, min_periods=min_periods).sum()
    total = positive_sum + negative_sum
    return ((positive_sum - negative_sum) / total).where(total > 0)


def cheap_option_proxy(
    premium_pct: pd.DataFrame,
    stock_realized_vol: pd.DataFrame,
) -> pd.DataFrame:
    """Low-premium/high-realized-volatility proxy, fixed at equal rank weight.

    This is not implied volatility.  It is a transparent cross-sectional proxy
    for a cheap conversion option when historical contract terms are incomplete.
    """
    premium, stock_vol = premium_pct.align(stock_realized_vol, join="outer")
    premium = premium.apply(pd.to_numeric, errors="coerce")
    stock_vol = stock_vol.apply(pd.to_numeric, errors="coerce")
    premium_rank = premium.rank(axis=1, pct=True, ascending=True)
    high_vol_rank = stock_vol.rank(axis=1, pct=True, ascending=False)
    score = 0.5 * premium_rank + 0.5 * high_vol_rank
    return score.where(premium.notna() & stock_vol.notna())


def build_recent_factor_signals(
    stock_close_wide: pd.DataFrame,
    cb_close_wide: pd.DataFrame,
    premium_wide: pd.DataFrame,
    *,
    window: int = WINDOW,
    min_periods: int = MIN_PERIODS,
    stock_return_guard: float = STOCK_RETURN_GUARD,
) -> dict[str, pd.DataFrame]:
    """Build the four pre-registered candidate score tables."""
    _validate_window(window, min_periods)
    index, columns = cb_close_wide.index, cb_close_wide.columns
    stock_close = stock_close_wide.reindex(index=index, columns=columns)
    premium = premium_wide.reindex(index=index, columns=columns)

    stock_ret = simple_returns(stock_close, max_abs_return=stock_return_guard)
    cb_ret = simple_returns(cb_close_wide.reindex(index=index, columns=columns))
    stock_vol = realized_volatility(
        stock_ret, window=window, min_periods=min_periods,
    )
    stock_downside = downside_semivolatility(
        stock_ret, window=window, min_periods=min_periods,
    )
    stock_rsj = realized_signed_jump(
        stock_ret, window=window, min_periods=min_periods,
    )
    cb_rsj = realized_signed_jump(
        cb_ret, window=window, min_periods=min_periods,
    )

    return {
        "stock_downside_vol_40": stock_downside,
        "stock_rsj_40": -stock_rsj,
        "cb_rsj_40": -cb_rsj,
        "cheap_option_proxy_40": cheap_option_proxy(premium, stock_vol),
    }


def _validate_window(window: int, min_periods: int) -> None:
    if window <= 0:
        raise ValueError("window must be positive")
    if min_periods <= 0 or min_periods > window:
        raise ValueError("min_periods must be in [1, window]")
