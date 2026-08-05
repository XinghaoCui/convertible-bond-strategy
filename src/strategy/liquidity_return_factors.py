"""Frozen short-return and convertible-bond liquidity factor candidates."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.strategy.option_linkage_factors import observed_simple_returns

REVERSAL_DAYS = 5
AMIHUD_WINDOW = 120
AMIHUD_MIN_PERIODS = 80
VOLUME_STABILITY_WINDOW = 60
VOLUME_STABILITY_MIN_PERIODS = 40

FACTOR_NAMES = (
    "cb_reversal_5",
    "cb_amihud_120",
    "cb_dollar_volume_stability_60",
)


def cb_reversal_score(
    close_wide: pd.DataFrame,
    *,
    lookback: int = REVERSAL_DAYS,
) -> pd.DataFrame:
    """Past close-to-close return; lower values implement the frozen reversal sign."""
    if lookback <= 0:
        raise ValueError("lookback must be positive")
    close = close_wide.apply(pd.to_numeric, errors="coerce")
    close = close.where(close.gt(0))
    return close / close.shift(int(lookback)) - 1.0


def cb_amihud_score(
    close_wide: pd.DataFrame,
    volume_wide: pd.DataFrame,
    *,
    window: int = AMIHUD_WINDOW,
    min_periods: int = AMIHUD_MIN_PERIODS,
) -> pd.DataFrame:
    """Favor high CB price impact per notional under the frozen hypothesis."""
    _validate_window(window, min_periods)
    close, volume = close_wide.align(volume_wide, join="outer")
    close = close.apply(pd.to_numeric, errors="coerce")
    close = close.where(close.gt(0))
    volume = volume.apply(pd.to_numeric, errors="coerce")
    volume = volume.where(volume.gt(0))
    notional = close * volume
    returns = observed_simple_returns(close)
    daily = returns.abs() / notional
    trailing = daily.rolling(window, min_periods=min_periods).mean()
    valid_today = close.notna() & volume.notna()
    return (-np.log(trailing.where(trailing > 0))).where(valid_today)


def cb_dollar_volume_stability_score(
    close_wide: pd.DataFrame,
    volume_wide: pd.DataFrame,
    *,
    window: int = VOLUME_STABILITY_WINDOW,
    min_periods: int = VOLUME_STABILITY_MIN_PERIODS,
) -> pd.DataFrame:
    """Trailing log-notional volatility; lower scores mean steadier trading flow."""
    _validate_window(window, min_periods)
    close, volume = close_wide.align(volume_wide, join="outer")
    close = close.apply(pd.to_numeric, errors="coerce")
    close = close.where(close.gt(0))
    volume = volume.apply(pd.to_numeric, errors="coerce")
    volume = volume.where(volume.gt(0))
    log_notional = np.log((close * volume).where((close * volume) > 0))
    valid_today = close.notna() & volume.notna()
    return log_notional.rolling(window, min_periods=min_periods).std().where(
        valid_today
    )


def build_liquidity_return_signals(
    close_wide: pd.DataFrame,
    volume_wide: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Return all frozen batch-two factor scores on common axes."""
    return {
        "cb_reversal_5": cb_reversal_score(close_wide),
        "cb_amihud_120": cb_amihud_score(close_wide, volume_wide),
        "cb_dollar_volume_stability_60": cb_dollar_volume_stability_score(
            close_wide,
            volume_wide,
        ),
    }


def _validate_window(window: int, min_periods: int) -> None:
    if window <= 0:
        raise ValueError("window must be positive")
    if min_periods <= 0 or min_periods > window:
        raise ValueError("min_periods must be in [1, window]")
