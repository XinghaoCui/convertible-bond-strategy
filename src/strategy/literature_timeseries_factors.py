"""Pre-registered time-series valuation factors from CB research.

Every function returns a ``date x bond_code`` score where lower is preferred.
Rolling calculations use each bond's observed values through the current date;
missing dates are not converted into artificial observations.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

HALF_YEAR_WINDOW = 126
HALF_YEAR_MIN_PERIODS = 80
QUARTER_WINDOW = 63
QUARTER_MIN_PERIODS = 40

FACTOR_NAMES = (
    "double_low_zscore_126",
    "premium_zscore_63",
    "parity_floor_zscore_126",
)


def rolling_observed_zscore(
    values: pd.DataFrame,
    *,
    window: int,
    min_periods: int,
) -> pd.DataFrame:
    """Compute a trailing population ZScore on each instrument's observations."""
    _validate_window(window, min_periods)
    _validate_frame(values, "values")
    out = pd.DataFrame(index=values.index, columns=values.columns, dtype=float)
    for column in values.columns:
        observed = pd.to_numeric(values[column], errors="coerce").dropna()
        if observed.empty:
            continue
        rolling = observed.rolling(window, min_periods=min_periods)
        mean = rolling.mean()
        std = rolling.std(ddof=0).replace(0.0, np.nan)
        score = (observed - mean) / std
        out.loc[score.index, column] = score
    return out


def parity_floor_ratio(
    conversion_value: pd.DataFrame,
    bond_floor: pd.DataFrame,
) -> pd.DataFrame:
    """Return parity divided by bond floor, rejecting non-positive floors."""
    _validate_frame(conversion_value, "conversion_value")
    _validate_frame(bond_floor, "bond_floor")
    conversion_value, bond_floor = conversion_value.align(bond_floor, join="outer")
    parity = conversion_value.apply(pd.to_numeric, errors="coerce")
    floor = bond_floor.apply(pd.to_numeric, errors="coerce")
    return (parity / floor).where(parity.ge(0) & floor.gt(0))


def build_literature_timeseries_signals(
    double_low: pd.DataFrame,
    premium: pd.DataFrame,
    conversion_value: pd.DataFrame,
    bond_floor: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Build the three pre-registered valuation-history scores."""
    frames = {
        "double_low": double_low,
        "premium": premium,
        "conversion_value": conversion_value,
        "bond_floor": bond_floor,
    }
    _require_same_axes(frames)
    index, columns = double_low.index, double_low.columns

    def aligned(frame: pd.DataFrame) -> pd.DataFrame:
        return frame.reindex(index=index, columns=columns)

    double_low_aligned = aligned(double_low)
    premium_aligned = aligned(premium)
    ratio = parity_floor_ratio(
        aligned(conversion_value),
        aligned(bond_floor),
    )
    return {
        "double_low_zscore_126": rolling_observed_zscore(
            double_low_aligned,
            window=HALF_YEAR_WINDOW,
            min_periods=HALF_YEAR_MIN_PERIODS,
        ),
        "premium_zscore_63": rolling_observed_zscore(
            premium_aligned,
            window=QUARTER_WINDOW,
            min_periods=QUARTER_MIN_PERIODS,
        ),
        "parity_floor_zscore_126": rolling_observed_zscore(
            ratio,
            window=HALF_YEAR_WINDOW,
            min_periods=HALF_YEAR_MIN_PERIODS,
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
            raise ValueError(f"{name} axes must match {first_name}")
