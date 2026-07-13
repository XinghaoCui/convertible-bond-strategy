"""Transparent hard-value residual proxy for convertible bonds."""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import DATA_DIR

FLOOR_HEALTH_RATIO = 0.90


def hard_value_residual_from_wides(
    price: pd.DataFrame,
    floor: pd.DataFrame,
    conv_value: pd.DataFrame,
    *,
    floor_health_ratio: float = FLOOR_HEALTH_RATIO,
) -> pd.DataFrame:
    """Return ``(price - max(floor, conversion value)) / price``.

    Lower is better.  Bonds below the fixed floor-health guard are missing, not
    labelled as bargains, because that gap can reflect stale supplier floors or
    credit distress rather than mispricing.
    """
    if not 0 < floor_health_ratio <= 1:
        raise ValueError("floor_health_ratio must be in (0, 1]")
    index = price.index.union(floor.index).union(conv_value.index).sort_values()
    columns = price.columns.union(floor.columns).union(conv_value.columns).sort_values()
    p = price.reindex(index=index, columns=columns).astype(float)
    f = floor.reindex(index=index, columns=columns).astype(float)
    cv = conv_value.reindex(index=index, columns=columns).astype(float)
    hard_value = np.maximum(f, cv)
    valid = (
        p.gt(0)
        & f.gt(0)
        & cv.gt(0)
        & p.ge(f * floor_health_ratio)
        & np.isfinite(p)
        & np.isfinite(f)
        & np.isfinite(cv)
    )
    return ((p - hard_value) / p).where(valid)


def hard_value_residual_signal(
    index: pd.Index | None = None,
    columns: pd.Index | None = None,
    *,
    floor_health_ratio: float = FLOOR_HEALTH_RATIO,
) -> pd.DataFrame:
    """Load point-in-time panel fields and build the frozen residual score."""
    panel = pd.read_csv(
        DATA_DIR / "daily" / "double_low_panel.csv",
        dtype={"bond_code": str},
        parse_dates=["date"],
    )

    def wide(field: str) -> pd.DataFrame:
        return panel.pivot_table(index="date", columns="bond_code", values=field)

    score = hard_value_residual_from_wides(
        wide("bond_price"),
        wide("bond_floor"),
        wide("conv_value_em"),
        floor_health_ratio=floor_health_ratio,
    )
    if index is not None:
        score = score.reindex(index=index, columns=columns)
    return score
