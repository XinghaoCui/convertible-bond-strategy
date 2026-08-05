"""Option-value and CB/stock-linkage factors for convertible-bond research.

All public score tables follow the project convention that a lower score is
preferred.  The Black-Scholes calculations are transparent approximations:
they do not model call, put, reset, credit, or path-dependent clauses.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.strategy.recent_factors import STOCK_RETURN_GUARD

TRADING_DAYS = 244
REALIZED_VOL_WINDOW = 20
REALIZED_VOL_MIN_PERIODS = 15
CORRELATION_WINDOW = 20
CORRELATION_MIN_PERIODS = 15
OPTION_STRIKE = 100.0
MIN_SIGMA = 1e-4
MAX_SIGMA = 5.0
BISECTION_STEPS = 60

FACTOR_NAMES = (
    "iv_realized_vol_gap_20",
    "bs_return_gamma",
    "cb_stock_corr_20",
)


def observed_simple_returns(
    prices: pd.DataFrame,
    *,
    max_abs_return: float | None = None,
) -> pd.DataFrame:
    """Market-day simple returns without turning suspensions into zeros.

    Both the current and immediately preceding market-day closes must exist.
    The first resumed close after a gap therefore remains missing: its
    multi-day move must not be annualized as one daily observation or divided
    by only the resumption day's turnover.
    """
    if max_abs_return is not None and max_abs_return <= 0:
        raise ValueError("max_abs_return must be positive or None")
    numeric = prices.apply(pd.to_numeric, errors="coerce")
    numeric = numeric.where(numeric.gt(0))
    returns = numeric.pct_change(fill_method=None)
    if max_abs_return is not None:
        returns = returns.where(returns.abs() <= float(max_abs_return))
    return returns


def normal_cdf(value: np.ndarray | float) -> np.ndarray:
    """Vectorized standard-normal CDF without adding a SciPy dependency."""
    x = np.asarray(value, dtype=float)
    absolute = np.abs(x)
    t = 1.0 / (1.0 + 0.2316419 * absolute)
    polynomial = (
        0.319381530 * t
        - 0.356563782 * t**2
        + 1.781477937 * t**3
        - 1.821255978 * t**4
        + 1.330274429 * t**5
    )
    density = np.exp(-0.5 * absolute**2) / np.sqrt(2.0 * np.pi)
    upper = 1.0 - density * polynomial
    return np.where(x >= 0.0, upper, 1.0 - upper)


def normal_pdf(value: np.ndarray | float) -> np.ndarray:
    """Vectorized standard-normal density."""
    x = np.asarray(value, dtype=float)
    return np.exp(-0.5 * x**2) / np.sqrt(2.0 * np.pi)


def bs_call_value(
    conversion_value: np.ndarray | float,
    time_to_maturity: np.ndarray | float,
    risk_free_rate: np.ndarray | float,
    volatility: np.ndarray | float,
    *,
    strike: float = OPTION_STRIKE,
) -> np.ndarray:
    """Standard Black-Scholes European call value on conversion value."""
    if strike <= 0:
        raise ValueError("strike must be positive")
    s, t, r, sigma = np.broadcast_arrays(
        np.asarray(conversion_value, dtype=float),
        np.asarray(time_to_maturity, dtype=float),
        np.asarray(risk_free_rate, dtype=float),
        np.asarray(volatility, dtype=float),
    )
    out = np.full(s.shape, np.nan, dtype=float)
    valid = (
        np.isfinite(s)
        & np.isfinite(t)
        & np.isfinite(r)
        & np.isfinite(sigma)
        & (s > 0.0)
        & (t > 0.0)
        & (sigma > 0.0)
    )
    if not valid.any():
        return out
    sqrt_t = np.sqrt(t[valid])
    sigma_sqrt_t = sigma[valid] * sqrt_t
    d1 = (
        np.log(s[valid] / float(strike))
        + (r[valid] + 0.5 * sigma[valid] ** 2) * t[valid]
    ) / sigma_sqrt_t
    d2 = d1 - sigma_sqrt_t
    out[valid] = (
        s[valid] * normal_cdf(d1)
        - float(strike) * np.exp(-r[valid] * t[valid]) * normal_cdf(d2)
    )
    return out


def implied_volatility(
    option_value: np.ndarray | float,
    conversion_value: np.ndarray | float,
    time_to_maturity: np.ndarray | float,
    risk_free_rate: np.ndarray | float,
    *,
    strike: float = OPTION_STRIKE,
    min_sigma: float = MIN_SIGMA,
    max_sigma: float = MAX_SIGMA,
    steps: int = BISECTION_STEPS,
) -> np.ndarray:
    """Invert Black-Scholes calls with a fixed, deterministic bisection.

    Observations outside no-arbitrage/model bounds remain missing.  They are
    never clipped into an artificial implied volatility.
    """
    if strike <= 0:
        raise ValueError("strike must be positive")
    if not 0 < min_sigma < max_sigma:
        raise ValueError("require 0 < min_sigma < max_sigma")
    if steps <= 0:
        raise ValueError("steps must be positive")
    option, s, t, r = np.broadcast_arrays(
        np.asarray(option_value, dtype=float),
        np.asarray(conversion_value, dtype=float),
        np.asarray(time_to_maturity, dtype=float),
        np.asarray(risk_free_rate, dtype=float),
    )
    out = np.full(option.shape, np.nan, dtype=float)
    discounted_strike = float(strike) * np.exp(-r * t)
    lower_bound = np.maximum(s - discounted_strike, 0.0)
    valid = (
        np.isfinite(option)
        & np.isfinite(s)
        & np.isfinite(t)
        & np.isfinite(r)
        & (option > 0.0)
        & (s > 0.0)
        & (t > 0.0)
        & (option >= lower_bound - 1e-10)
        & (option < s)
    )
    if not valid.any():
        return out

    low_value = bs_call_value(s, t, r, min_sigma, strike=strike)
    high_value = bs_call_value(s, t, r, max_sigma, strike=strike)
    valid &= (
        np.isfinite(low_value)
        & np.isfinite(high_value)
        & (option >= low_value - 1e-10)
        & (option <= high_value + 1e-10)
    )
    if not valid.any():
        return out

    low = np.full(option.shape, float(min_sigma), dtype=float)
    high = np.full(option.shape, float(max_sigma), dtype=float)
    for _ in range(int(steps)):
        middle = 0.5 * (low + high)
        model = bs_call_value(s, t, r, middle, strike=strike)
        too_low = model < option
        low = np.where(valid & too_low, middle, low)
        high = np.where(valid & ~too_low, middle, high)
    out[valid] = (0.5 * (low + high))[valid]
    return out


def bs_return_gamma(
    bond_price: np.ndarray | float,
    conversion_value: np.ndarray | float,
    time_to_maturity: np.ndarray | float,
    risk_free_rate: np.ndarray | float,
    volatility: np.ndarray | float,
    *,
    strike: float = OPTION_STRIKE,
) -> np.ndarray:
    """Return-normalized BS gamma for a percentage move in the stock."""
    price, s, t, r, sigma = np.broadcast_arrays(
        np.asarray(bond_price, dtype=float),
        np.asarray(conversion_value, dtype=float),
        np.asarray(time_to_maturity, dtype=float),
        np.asarray(risk_free_rate, dtype=float),
        np.asarray(volatility, dtype=float),
    )
    out = np.full(price.shape, np.nan, dtype=float)
    valid = (
        np.isfinite(price)
        & np.isfinite(s)
        & np.isfinite(t)
        & np.isfinite(r)
        & np.isfinite(sigma)
        & (price > 0.0)
        & (s > 0.0)
        & (t > 0.0)
        & (sigma > 0.0)
    )
    if not valid.any():
        return out
    sqrt_t = np.sqrt(t[valid])
    d1 = (
        np.log(s[valid] / float(strike))
        + (r[valid] + 0.5 * sigma[valid] ** 2) * t[valid]
    ) / (sigma[valid] * sqrt_t)
    option_gamma = normal_pdf(d1) / (
        s[valid] * sigma[valid] * sqrt_t
    )
    out[valid] = option_gamma * s[valid] ** 2 / price[valid]
    return out


def cb_stock_correlation_score(
    cb_close: pd.DataFrame,
    stock_close: pd.DataFrame,
    *,
    window: int = CORRELATION_WINDOW,
    min_periods: int = CORRELATION_MIN_PERIODS,
    stock_return_guard: float = STOCK_RETURN_GUARD,
) -> pd.DataFrame:
    """Favor high trailing CB/stock return correlation."""
    _validate_window(window, min_periods)
    cb, stock = cb_close.align(stock_close, join="outer")
    cb_returns = observed_simple_returns(cb)
    stock_returns = observed_simple_returns(
        stock.reindex(index=cb.index, columns=cb.columns),
        max_abs_return=stock_return_guard,
    )
    correlation = pd.DataFrame(np.nan, index=cb.index, columns=cb.columns)
    for column in cb.columns:
        # Keep the market-day index intact.  Dropping missing pairs before
        # rolling changes "20 trading days" into "20 valid observations" and
        # can silently stretch the window across long suspensions.
        rolled = cb_returns[column].rolling(
            window,
            min_periods=min_periods,
        ).corr(stock_returns[column])
        correlation.loc[rolled.index, column] = rolled
    return -correlation


def build_option_linkage_signals(
    bond_price: pd.DataFrame,
    bond_floor: pd.DataFrame,
    conversion_value: pd.DataFrame,
    cb_close: pd.DataFrame,
    stock_close: pd.DataFrame,
    maturity_date: pd.Series,
    risk_free_rate: pd.Series,
    *,
    signal_dates: pd.Index | None = None,
) -> dict[str, pd.DataFrame]:
    """Build the three frozen option/linkage score tables."""
    frames = {
        "bond_price": bond_price,
        "bond_floor": bond_floor,
        "conversion_value": conversion_value,
        "cb_close": cb_close,
        "stock_close": stock_close,
    }
    _require_same_axes(frames)
    index = pd.DatetimeIndex(bond_price.index)
    columns = pd.Index(bond_price.columns.astype(str))
    eval_dates = (
        index
        if signal_dates is None
        else index.intersection(pd.DatetimeIndex(signal_dates))
    )

    stock_returns = observed_simple_returns(
        stock_close,
        max_abs_return=STOCK_RETURN_GUARD,
    )
    realized_vol = (
        stock_returns.rolling(
            REALIZED_VOL_WINDOW,
            min_periods=REALIZED_VOL_MIN_PERIODS,
        ).std()
        * np.sqrt(float(TRADING_DAYS))
    )
    correlation = cb_stock_correlation_score(cb_close, stock_close)

    maturity = pd.to_datetime(
        maturity_date.reindex(columns),
        errors="coerce",
    )
    rate = pd.to_numeric(risk_free_rate, errors="coerce")
    rate.index = pd.to_datetime(rate.index)
    rate = rate.sort_index()
    rate = rate[~rate.index.duplicated(keep="last")]
    rate = rate.reindex(index, method="ffill")

    price_eval = bond_price.loc[eval_dates].to_numpy(dtype=float)
    floor_eval = bond_floor.loc[eval_dates].to_numpy(dtype=float)
    conversion_eval = conversion_value.loc[eval_dates].to_numpy(dtype=float)
    rate_eval = np.broadcast_to(
        rate.reindex(eval_dates).to_numpy(dtype=float)[:, None],
        price_eval.shape,
    )
    day_grid = np.asarray([
        (maturity - pd.Timestamp(day)).dt.days.to_numpy(dtype=float)
        for day in eval_dates
    ])
    time_eval = day_grid / 365.25
    option_eval = price_eval - floor_eval
    implied = implied_volatility(
        option_eval,
        conversion_eval,
        time_eval,
        rate_eval,
    )
    gamma = bs_return_gamma(
        price_eval,
        conversion_eval,
        time_eval,
        rate_eval,
        implied,
    )

    iv_frame = pd.DataFrame(
        np.nan, index=index, columns=columns, dtype=float,
    )
    gamma_frame = iv_frame.copy()
    iv_frame.loc[eval_dates] = (
        implied
        - realized_vol.loc[eval_dates].to_numpy(dtype=float)
    )
    gamma_frame.loc[eval_dates] = -gamma
    return {
        "iv_realized_vol_gap_20": iv_frame,
        "bs_return_gamma": gamma_frame,
        "cb_stock_corr_20": correlation.reindex(index=index, columns=columns),
    }


def _validate_window(window: int, min_periods: int) -> None:
    if window <= 0:
        raise ValueError("window must be positive")
    if min_periods <= 0 or min_periods > window:
        raise ValueError("min_periods must be in [1, window]")


def _require_same_axes(frames: dict[str, pd.DataFrame]) -> None:
    first_name, first = next(iter(frames.items()))
    if first.index.has_duplicates or not first.index.is_monotonic_increasing:
        raise ValueError(f"{first_name} index must be unique and sorted")
    if first.columns.has_duplicates:
        raise ValueError(f"{first_name} columns must be unique")
    for name, frame in frames.items():
        if not frame.index.equals(first.index) or not frame.columns.equals(first.columns):
            raise ValueError(f"{name} axes must match {first_name}")
