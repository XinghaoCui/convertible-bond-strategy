"""Path-dependent ML trade gate for post-hoc buffer mechanism research.

The mixed score decides which bonds may challenge.  The weekly cross-sectional
ML prediction gap decides whether a voluntary one-for-one swap is allowed.
Hard eligibility exits are represented by a previous holding disappearing from
the current candidate score row and are never blocked by the gate.
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd


def prediction_wide(predicted_rows: pd.DataFrame, columns) -> pd.DataFrame:
    """Convert walk-forward prediction rows into a signal-date wide table."""
    columns = list(columns)
    if predicted_rows.empty:
        return pd.DataFrame(index=pd.DatetimeIndex([]), columns=columns, dtype=float)
    rows = predicted_rows.copy()
    rows["signal_date"] = pd.to_datetime(rows["signal_date"], errors="coerce")
    rows["bond_code"] = rows["bond_code"].astype(str)
    rows["prediction"] = pd.to_numeric(rows["prediction"], errors="coerce")
    return rows.pivot_table(
        index="signal_date", columns="bond_code", values="prediction",
    ).reindex(columns=columns)


def _threshold_for_year(
    thresholds_by_year: Mapping[int, float | None] | float,
    year: int,
) -> float | None:
    if isinstance(thresholds_by_year, Mapping):
        value = thresholds_by_year.get(year)
    else:
        value = thresholds_by_year
    if value is None:
        return None
    value = float(value)
    if not 0.0 <= value <= 1.0:
        raise ValueError("trade-gate threshold must be in [0, 1]")
    return value


def gated_target_weights(
    mixed_scores: pd.DataFrame,
    predictions: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    thresholds_by_year: Mapping[int, float | None] | float,
    *,
    n_hold: int = 20,
    fallback_buffer_mult: float = 2.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build weekly equal-weight targets and a deterministic gate audit log.

    A ``None`` threshold means the year failed calibration and falls back to the
    established static buffer.  A numeric threshold keeps any incumbent still
    inside the current candidate pool unless a strict-top-N challenger has a
    sufficiently better weekly ML prediction percentile.
    """
    if n_hold <= 0:
        raise ValueError("n_hold must be positive")
    if fallback_buffer_mult < 1.0:
        raise ValueError("fallback_buffer_mult must be at least 1")

    columns = list(mixed_scores.columns)
    signal_dates = pd.DatetimeIndex(mixed_scores.index)
    targets = pd.DataFrame(0.0, index=signal_dates, columns=columns)
    predictions = predictions.reindex(index=signal_dates, columns=columns)
    previous: list[str] = []
    events: list[dict] = []

    for day in signal_dates:
        scores = pd.to_numeric(mixed_scores.loc[day], errors="coerce").dropna()
        ranked = sorted(scores.index.astype(str), key=lambda c: (float(scores[c]), c))
        if not ranked:
            continue
        candidate_set = set(ranked)
        threshold = _threshold_for_year(thresholds_by_year, pd.Timestamp(day).year)

        forced = [code for code in previous if code not in candidate_set]
        for old in forced:
            events.append({
                "signal_date": pd.Timestamp(day), "event": "FORCED_EXIT",
                "old_code": old, "new_code": None, "prediction_gap": None,
                "threshold": threshold,
            })

        if threshold is None:
            band_n = max(n_hold, int(round(fallback_buffer_mult * n_hold)))
            band = set(ranked[:band_n])
            target = [code for code in previous if code in band]
        else:
            target = [code for code in previous if code in candidate_set]
        if len(target) > n_hold:
            target = sorted(target, key=lambda c: (float(scores[c]), c))[:n_hold]

        for code in ranked:
            if len(target) >= n_hold:
                break
            if code not in target:
                target.append(code)
                events.append({
                    "signal_date": pd.Timestamp(day), "event": "VACANCY_FILL",
                    "old_code": None, "new_code": code, "prediction_gap": None,
                    "threshold": threshold,
                })

        if threshold is not None and len(target) == n_hold:
            strict_top = set(ranked[:n_hold])
            pred = pd.to_numeric(predictions.loc[day], errors="coerce")
            pred_pct = pred.rank(pct=True, method="average")
            challengers = [
                code for code in ranked[:n_hold]
                if code not in target and pd.notna(pred_pct.get(code))
            ]
            incumbents = [
                code for code in target
                if code not in strict_top and pd.notna(pred_pct.get(code))
            ]
            challengers.sort(
                key=lambda c: (-float(pred_pct[c]), float(scores[c]), c),
            )
            incumbents.sort(
                key=lambda c: (float(pred_pct[c]), -float(scores[c]), c),
            )
            for new, old in zip(challengers, incumbents):
                gap = float(pred_pct[new] - pred_pct[old])
                if gap > 0.0 and gap + 1e-12 >= threshold:
                    target.remove(old)
                    target.append(new)
                    events.append({
                        "signal_date": pd.Timestamp(day), "event": "VOLUNTARY_SWAP",
                        "old_code": old, "new_code": new,
                        "prediction_gap": gap, "threshold": threshold,
                    })

        previous = sorted(target, key=lambda c: (float(scores[c]), c))
        if previous:
            weight = 1.0 / len(previous)
            targets.loc[day, previous] = weight

    out = targets.reindex(index=calendar, columns=columns)
    non_signal = ~out.index.isin(signal_dates)
    out.loc[non_signal] = np.nan
    audit_columns = [
        "signal_date", "event", "old_code", "new_code", "prediction_gap", "threshold",
    ]
    audit = pd.DataFrame(events, columns=audit_columns)
    return out, audit


def swap_edge_statistics(
    events: pd.DataFrame,
    prediction_rows: pd.DataFrame,
    *,
    cutoff,
    round_trip_cost_bps: float = 40.0,
) -> dict:
    """Score voluntary swaps using only labels completed before ``cutoff``.

    Multiple swaps on the same signal date are averaged before computing the
    standard error so a busy week cannot masquerade as many independent dates.
    """
    cutoff = pd.Timestamp(cutoff)
    if events.empty:
        return _empty_edge_stats()
    voluntary = events[events["event"].eq("VOLUNTARY_SWAP")].copy()
    if voluntary.empty:
        return _empty_edge_stats()

    labels = prediction_rows.copy()
    labels["signal_date"] = pd.to_datetime(labels["signal_date"], errors="coerce")
    labels["exit_date"] = pd.to_datetime(labels["exit_date"], errors="coerce")
    labels["bond_code"] = labels["bond_code"].astype(str)
    labels["future_return"] = pd.to_numeric(labels["future_return"], errors="coerce")
    labels = labels[labels["exit_date"].lt(cutoff)]
    lookup = labels.set_index(["signal_date", "bond_code"])["future_return"]

    edges = []
    cost = float(round_trip_cost_bps) / 10000.0
    for row in voluntary.itertuples(index=False):
        key_new = (pd.Timestamp(row.signal_date), str(row.new_code))
        key_old = (pd.Timestamp(row.signal_date), str(row.old_code))
        new_ret = lookup.get(key_new, np.nan)
        old_ret = lookup.get(key_old, np.nan)
        if pd.isna(new_ret) or pd.isna(old_ret):
            continue
        edges.append({
            "signal_date": pd.Timestamp(row.signal_date),
            "net_edge": float(new_ret - old_ret - cost),
        })
    if not edges:
        return _empty_edge_stats()

    edge_frame = pd.DataFrame(edges)
    weekly = edge_frame.groupby("signal_date")["net_edge"].mean()
    mean = float(weekly.mean())
    se = (float(weekly.std(ddof=1) / np.sqrt(len(weekly)))
          if len(weekly) > 1 else np.inf)
    lower = mean - 1.282 * se if np.isfinite(se) else -np.inf
    return {
        "n_swaps": int(len(edge_frame)),
        "n_weeks": int(len(weekly)),
        "mean_net_edge_bp": round(mean * 10000, 2),
        "standard_error_bp": round(se * 10000, 2) if np.isfinite(se) else None,
        "lower_90_bp": round(lower * 10000, 2) if np.isfinite(lower) else None,
    }


def _empty_edge_stats() -> dict:
    return {
        "n_swaps": 0,
        "n_weeks": 0,
        "mean_net_edge_bp": None,
        "standard_error_bp": None,
        "lower_90_bp": None,
    }
