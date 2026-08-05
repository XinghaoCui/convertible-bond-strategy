"""Point-in-time stock-market classics translated into CB ranking scores.

All returned matrices are lower-is-better scores.  The functions consume only
same-day or older underlying-stock closes and deliberately leave missing data
missing.  Large one-day moves outside ``STOCK_RETURN_GUARD`` are discarded so
unadjusted-price corporate actions cannot silently become alpha signals.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.strategy.recent_factors import STOCK_RETURN_GUARD, simple_returns

TRADING_DAYS = 244

FACTOR_NAMES = (
    "stock_momentum_12_1",
    "stock_reversal_20",
    "stock_lowvol_60",
    "stock_max_return_20",
    "stock_skewness_60",
)


def _validate_window(window: int, min_periods: int) -> None:
    if window <= 0:
        raise ValueError("window must be positive")
    if min_periods <= 0 or min_periods > window:
        raise ValueError("min_periods must be in [1, window]")


def _guarded_returns(stock_close: pd.DataFrame) -> pd.DataFrame:
    return simple_returns(stock_close, max_abs_return=STOCK_RETURN_GUARD)


def compounded_return(
    returns: pd.DataFrame,
    *,
    window: int,
    min_periods: int,
    skip: int = 0,
) -> pd.DataFrame:
    """Trailing compounded return ending ``skip`` trading days before t."""
    _validate_window(window, min_periods)
    if skip < 0:
        raise ValueError("skip must be non-negative")
    usable = returns.shift(skip)
    log_return = np.log1p(usable.where(usable > -1.0))
    count = usable.rolling(window, min_periods=1).count()
    total = log_return.rolling(window, min_periods=min_periods).sum()
    return np.expm1(total).where(count >= min_periods)


def stock_momentum_12_1_score(
    stock_close: pd.DataFrame,
    *,
    window: int = 231,
    skip: int = 21,
    min_periods: int = 180,
) -> pd.DataFrame:
    """Classic 12-1 momentum; winners receive lower ranking scores."""
    momentum = compounded_return(
        _guarded_returns(stock_close),
        window=window,
        min_periods=min_periods,
        skip=skip,
    )
    return -momentum


def stock_reversal_20_score(
    stock_close: pd.DataFrame,
    *,
    window: int = 20,
    min_periods: int = 15,
) -> pd.DataFrame:
    """One-month reversal; recent losers receive lower ranking scores."""
    return compounded_return(
        _guarded_returns(stock_close),
        window=window,
        min_periods=min_periods,
    )


def stock_lowvol_60_score(
    stock_close: pd.DataFrame,
    *,
    window: int = 60,
    min_periods: int = 40,
    annualization: int = TRADING_DAYS,
) -> pd.DataFrame:
    """Annualized trailing stock volatility; lower volatility ranks first."""
    _validate_window(window, min_periods)
    if annualization <= 0:
        raise ValueError("annualization must be positive")
    return (
        _guarded_returns(stock_close)
        .rolling(window, min_periods=min_periods)
        .std()
        * np.sqrt(float(annualization))
    )


def stock_max_return_20_score(
    stock_close: pd.DataFrame,
    *,
    window: int = 20,
    min_periods: int = 15,
) -> pd.DataFrame:
    """Bali-style MAX proxy; lower maximum daily return ranks first."""
    _validate_window(window, min_periods)
    return _guarded_returns(stock_close).rolling(
        window,
        min_periods=min_periods,
    ).max()


def stock_skewness_60_score(
    stock_close: pd.DataFrame,
    *,
    window: int = 60,
    min_periods: int = 40,
) -> pd.DataFrame:
    """Realized-skewness proxy; lower positive skew ranks first."""
    _validate_window(window, min_periods)
    return _guarded_returns(stock_close).rolling(
        window,
        min_periods=min_periods,
    ).skew()


def build_stock_classic_factor_signals(
    stock_close: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Build the preregistered five-factor batch on common axes."""
    signals = {
        "stock_momentum_12_1": stock_momentum_12_1_score(stock_close),
        "stock_reversal_20": stock_reversal_20_score(stock_close),
        "stock_lowvol_60": stock_lowvol_60_score(stock_close),
        "stock_max_return_20": stock_max_return_20_score(stock_close),
        "stock_skewness_60": stock_skewness_60_score(stock_close),
    }
    if tuple(signals) != FACTOR_NAMES:
        raise RuntimeError("stock classic factor catalog drifted")
    return signals
