"""Shared signal-day market-observation guards for factor research."""
from __future__ import annotations

import numpy as np
import pandas as pd


def observed_signal_day_mask(
    raw_score: pd.DataFrame,
    close_wide: pd.DataFrame,
) -> pd.DataFrame:
    """Require a finite raw score and a finite positive same-day CB close."""

    close = close_wide.reindex(
        index=raw_score.index,
        columns=raw_score.columns,
    )
    raw = raw_score.apply(pd.to_numeric, errors="coerce")
    close = close.apply(pd.to_numeric, errors="coerce")
    return (
        raw.notna()
        & np.isfinite(raw)
        & close.gt(0)
        & np.isfinite(close)
    ).fillna(False)
