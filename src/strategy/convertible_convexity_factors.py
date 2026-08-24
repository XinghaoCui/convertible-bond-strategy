"""Pre-registered convertible-bond convexity and valuation-balance scores.

All public functions return ``date x bond_code`` tables where lower scores are
preferred.  The caller owns any corporate-action-adjustment audit for
``stock_close``; this module only consumes the supplied close series.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.strategy.option_linkage_factors import observed_simple_returns

REALIZED_CONVEXITY_WINDOW = 60
REALIZED_CONVEXITY_MIN_PAIRS = 45
REALIZED_CONVEXITY_MIN_SIDE_PAIRS = 15
STOCK_RETURN_GUARD = 0.22

FACTOR_NAMES = (
    "realized_convexity_asymmetry_60",
    "parity_floor_balance_distance",
)


def realized_convexity_asymmetry_60(
    cb_close: pd.DataFrame,
    stock_close: pd.DataFrame,
) -> pd.DataFrame:
    """Score trailing 60-market-day CB/stock beta asymmetry, lower preferred.

    A signal-day window contains its 60 close rows, hence at most 59 adjacent
    close-to-close return pairs.  Both assets must have closes on both dates
    of a pair.  Missing closes therefore keep suspension days and the first
    resumed day out of the calculation instead of joining observations across
    a gap.  Stock returns whose absolute value exceeds 22% are also missing.
    """
    _require_same_axes({"cb_close": cb_close, "stock_close": stock_close})

    cb_prices = cb_close.apply(pd.to_numeric, errors="coerce").where(
        lambda frame: np.isfinite(frame),
    )
    stock_prices = stock_close.apply(pd.to_numeric, errors="coerce").where(
        lambda frame: np.isfinite(frame),
    )
    cb_returns = observed_simple_returns(cb_prices).where(
        lambda frame: np.isfinite(frame),
    )
    stock_returns = observed_simple_returns(
        stock_prices,
        max_abs_return=STOCK_RETURN_GUARD,
    ).where(lambda frame: np.isfinite(frame))
    paired = cb_returns.notna() & stock_returns.notna()
    up = paired & stock_returns.gt(0.0)
    down = paired & stock_returns.lt(0.0)

    pair_count = _trailing_sum(paired.astype(float))
    up_count = _trailing_sum(up.astype(float))
    down_count = _trailing_sum(down.astype(float))
    product = stock_returns * cb_returns
    stock_square = stock_returns.pow(2)
    up_denominator = _trailing_sum(stock_square.where(up))
    down_denominator = _trailing_sum(stock_square.where(down))
    beta_up = _trailing_sum(product.where(up)).div(
        up_denominator.where(up_denominator.gt(0.0)),
    )
    beta_down = _trailing_sum(product.where(down)).div(
        down_denominator.where(down_denominator.gt(0.0)),
    )

    eligible = (
        pair_count.ge(REALIZED_CONVEXITY_MIN_PAIRS)
        & up_count.ge(REALIZED_CONVEXITY_MIN_SIDE_PAIRS)
        & down_count.ge(REALIZED_CONVEXITY_MIN_SIDE_PAIRS)
    )
    score = (beta_down - beta_up).where(eligible)
    # A complete 60-market-day close window is required, not merely enough
    # observations from an earlier history.
    score.iloc[: REALIZED_CONVEXITY_WINDOW - 1] = np.nan
    return score


def parity_floor_balance_distance(
    conversion_value: pd.DataFrame,
    bond_floor: pd.DataFrame,
) -> pd.DataFrame:
    """Return absolute log parity/floor distance, with lower preferred."""
    _require_same_axes(
        {
            "conversion_value": conversion_value,
            "bond_floor": bond_floor,
        },
    )
    parity = conversion_value.apply(pd.to_numeric, errors="coerce")
    floor = bond_floor.apply(pd.to_numeric, errors="coerce")
    valid = (
        np.isfinite(parity)
        & np.isfinite(floor)
        & parity.gt(0.0)
        & floor.gt(0.0)
    )
    ratio = (parity / floor).where(valid)
    return np.abs(np.log(ratio))


def _trailing_sum(values: pd.DataFrame) -> pd.DataFrame:
    """Sum return-pair values inside the current 60-close market-day window."""
    return values.rolling(REALIZED_CONVEXITY_WINDOW - 1, min_periods=1).sum()


def _require_same_axes(frames: dict[str, pd.DataFrame]) -> None:
    first_name, first = next(iter(frames.items()))
    _validate_frame(first, first_name)
    for name, frame in frames.items():
        _validate_frame(frame, name)
        if not frame.index.equals(first.index) or not frame.columns.equals(first.columns):
            raise ValueError(f"{name} axes must match {first_name}")


def _validate_frame(frame: pd.DataFrame, name: str) -> None:
    if not isinstance(frame, pd.DataFrame):
        raise TypeError(f"{name} must be a DataFrame")
    if frame.index.has_duplicates or not frame.index.is_monotonic_increasing:
        raise ValueError(f"{name} index must be unique and sorted")
    if frame.columns.has_duplicates:
        raise ValueError(f"{name} columns must be unique")
