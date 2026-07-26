"""Small, dependency-light statistics for factor multiple-testing control."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd


def moving_block_max_mean_test(
    samples: pd.DataFrame,
    *,
    block_size: int = 8,
    n_boot: int = 2_000,
    seed: int = 20_260_713,
) -> dict:
    """One-sided max-mean Reality-Check-style test for several candidates.

    Rows are ordered, non-overlapping observations such as weekly active returns.
    Columns are candidate signals tested against mean <= 0.  The same circular
    moving-block indices are used for every column, preserving cross-candidate
    dependence.  Each series is centered before resampling; the bootstrap maximum
    mean supplies family-wise adjusted p-values.

    This deliberately modest helper is inspired by the multiple-comparison and
    block-bootstrap workflow in ``bashtage/arch``.  It is not a complete SPA or
    Model Confidence Set implementation.
    """
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    if n_boot <= 0:
        raise ValueError("n_boot must be positive")
    if samples.empty:
        return _empty_result(samples.columns, block_size, n_boot, seed)

    numeric = samples.apply(pd.to_numeric, errors="coerce").dropna(how="any")
    if numeric.empty or len(numeric.columns) == 0:
        return _empty_result(samples.columns, block_size, n_boot, seed)

    values = numeric.to_numpy(dtype=float)
    n_obs = len(values)
    block = min(int(block_size), n_obs)
    n_blocks = int(math.ceil(n_obs / block))
    observed = values.mean(axis=0)
    centered = values - observed

    rng = np.random.default_rng(seed)
    starts = rng.integers(0, n_obs, size=(n_boot, n_blocks))
    offsets = np.arange(block, dtype=int)
    indices = (starts[:, :, None] + offsets[None, None, :]) % n_obs
    indices = indices.reshape(n_boot, -1)[:, :n_obs]
    boot_means = centered[indices].mean(axis=1)
    max_boot_mean = boot_means.max(axis=1)

    raw_p = (1.0 + (boot_means >= observed[None, :]).sum(axis=0)) / (n_boot + 1.0)
    adjusted_p = (
        1.0 + (max_boot_mean[:, None] >= observed[None, :]).sum(axis=0)
    ) / (n_boot + 1.0)
    return {
        "n_obs": int(n_obs),
        "n_candidates": int(len(numeric.columns)),
        "block_size": int(block),
        "n_boot": int(n_boot),
        "seed": int(seed),
        "observed_mean": {
            str(name): float(value) for name, value in zip(numeric.columns, observed)
        },
        "raw_pvalue": {
            str(name): float(value) for name, value in zip(numeric.columns, raw_p)
        },
        "adjusted_pvalue": {
            str(name): float(value) for name, value in zip(numeric.columns, adjusted_p)
        },
        "method": "centered circular moving-block max-mean bootstrap",
        "note": "Reality-Check-style family-wise correction; not full SPA/MCS.",
    }


def _empty_result(columns, block_size: int, n_boot: int, seed: int) -> dict:
    names = [str(name) for name in columns]
    return {
        "n_obs": 0,
        "n_candidates": len(names),
        "block_size": int(block_size),
        "n_boot": int(n_boot),
        "seed": int(seed),
        "observed_mean": {name: None for name in names},
        "raw_pvalue": {name: None for name in names},
        "adjusted_pvalue": {name: None for name in names},
        "method": "centered circular moving-block max-mean bootstrap",
        "note": "No complete shared observations.",
    }
