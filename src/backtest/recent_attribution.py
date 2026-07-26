"""Pure helpers for recent double-low opportunity attribution.

The module reconstructs the weekly signal opportunity set with the same rank,
eligibility, next-open tradability and buffer semantics as the baseline engine.
It deliberately labels candidates with the *next execution open to the following
execution open* return.  Those labels are diagnostic hindsight, never a trading
input.
"""
from __future__ import annotations

from collections.abc import Mapping

import numpy as np
import pandas as pd

from src.backtest.calendar import next_trading_day, rebalance_dates


def complete_signal_windows(
    calendar: pd.DatetimeIndex,
    *,
    freq: str = "W",
    start: str | pd.Timestamp | None = None,
    end: str | pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Return signal/entry/exit triples with two known execution opens.

    The last signal is normally incomplete because its next execution window has
    not ended.  It is omitted instead of being assigned a zero return.
    """
    cal = pd.DatetimeIndex(sorted(pd.DatetimeIndex(calendar).unique()))
    signals = rebalance_dates(cal, freq)
    rows: list[dict] = []
    for pos in range(len(signals) - 1):
        signal = pd.Timestamp(signals[pos])
        next_signal = pd.Timestamp(signals[pos + 1])
        entry = next_trading_day(cal, signal)
        exit_day = next_trading_day(cal, next_signal)
        if entry is None or exit_day is None:
            continue
        if start is not None and signal < pd.Timestamp(start):
            continue
        if end is not None and signal > pd.Timestamp(end):
            continue
        rows.append({
            "signal_date": signal,
            "entry_date": pd.Timestamp(entry),
            "exit_date": pd.Timestamp(exit_day),
        })
    return pd.DataFrame(rows, columns=["signal_date", "entry_date", "exit_date"])


def build_opportunity_rows(
    score_wide: pd.DataFrame,
    open_wide: pd.DataFrame,
    close_wide: pd.DataFrame,
    eligible_wide: pd.DataFrame | None,
    windows: pd.DataFrame,
    *,
    features: Mapping[str, pd.DataFrame] | None = None,
    n_hold: int = 20,
    buffer_mult: float = 2.0,
    missing_exit_policy: str = "drop",
) -> pd.DataFrame:
    """Build one row per eligible candidate and complete weekly window.

    Selection mirrors the baseline engine's simple research path:
    - the signal is known at ``signal_date`` close;
    - a candidate needs a positive ``entry_date`` open;
    - existing tradable holdings inside top ``buffer_mult * n_hold`` are kept;
    - suspended old holdings remain stuck but are not relabelled as target names;
    - holdings more than ten trading days beyond their final close are removed,
      matching the engine's legacy terminal heuristic.

    ``forward_return`` is hindsight.  The default keeps it missing when the
    scheduled exit open is absent.  ``missing_exit_policy='prior_close_mark'``
    instead values the bond at its last valid close strictly before the exit
    date.  That mirrors a stuck account's mark rather than inventing a fill;
    ``exit_price_source`` keeps the proxy explicit for sensitivity checks.
    """
    if n_hold <= 0:
        raise ValueError("n_hold must be positive")
    if buffer_mult < 1.0:
        raise ValueError("buffer_mult must be at least 1")
    if missing_exit_policy not in {"drop", "prior_close_mark"}:
        raise ValueError("missing_exit_policy must be 'drop' or 'prior_close_mark'")
    if windows.empty:
        return _empty_rows(features)

    columns = pd.Index(score_wide.columns.astype(str))
    score = score_wide.copy()
    score.columns = score.columns.astype(str)
    opens = open_wide.reindex(index=score.index, columns=columns).copy()
    opens.columns = opens.columns.astype(str)
    closes = close_wide.reindex(index=score.index, columns=columns).copy()
    closes.columns = closes.columns.astype(str)
    prior_close_marks = closes.ffill().shift(1)
    eligible = None
    if eligible_wide is not None:
        eligible = eligible_wide.reindex(index=score.index, columns=columns)
    feature_wides = {
        name: wide.reindex(index=score.index, columns=columns)
        for name, wide in (features or {}).items()
    }

    calendar = pd.DatetimeIndex(score.index)
    pos_by_day = {pd.Timestamp(day): pos for pos, day in enumerate(calendar)}
    final_close = closes.apply(lambda col: col.last_valid_index())
    held: set[str] = set()
    out: list[pd.DataFrame] = []
    band_n = max(n_hold, int(round(n_hold * buffer_mult)))

    for window in windows.itertuples(index=False):
        signal = pd.Timestamp(window.signal_date)
        entry = pd.Timestamp(window.entry_date)
        exit_day = pd.Timestamp(window.exit_date)
        if signal not in score.index or entry not in opens.index or exit_day not in opens.index:
            continue

        entry_pos = pos_by_day.get(entry, -1)
        held = {
            code for code in held
            if final_close.get(code) is not None
            and pos_by_day.get(pd.Timestamp(final_close.get(code)), -1) >= entry_pos - 10
        }
        entry_open = pd.to_numeric(opens.loc[entry], errors="coerce")
        tradable = set(entry_open[(entry_open > 0) & np.isfinite(entry_open)].index.astype(str))
        held_before = set(held)
        stuck = held_before - tradable

        signal_score = pd.to_numeric(score.loc[signal], errors="coerce")
        candidates = signal_score[signal_score.notna()].index.astype(str)
        candidates = pd.Index([code for code in candidates if code in tradable])
        if eligible is not None:
            ok = eligible.loc[signal].reindex(candidates).fillna(False).astype(bool)
            candidates = candidates[ok.to_numpy()]
        ranked = list(signal_score.reindex(candidates).sort_values(kind="mergesort").index.astype(str))

        strict = set(ranked[:n_hold])
        if buffer_mult <= 1.0:
            target = ranked[:n_hold]
        else:
            band = set(ranked[:band_n])
            retained = [code for code in ranked if code in held_before and code in band]
            target = retained[:n_hold]
            for code in ranked:
                if len(target) >= n_hold:
                    break
                if code not in target:
                    target.append(code)
        target_set = set(target)
        held = target_set | stuck

        if not ranked:
            continue
        exit_open = pd.to_numeric(opens.loc[exit_day], errors="coerce")
        prior_close_mark = pd.to_numeric(
            prior_close_marks.loc[exit_day], errors="coerce",
        )
        frame = pd.DataFrame({
            "signal_date": signal,
            "entry_date": entry,
            "exit_date": exit_day,
            "bond_code": ranked,
            "score": [float(signal_score.get(code)) for code in ranked],
            "rank": np.arange(1, len(ranked) + 1, dtype=int),
        })
        frame["rank_pct"] = frame["rank"] / float(len(ranked))
        frame["selected"] = frame["bond_code"].isin(target_set)
        frame["strict_topn"] = frame["bond_code"].isin(strict)
        frame["buffer_only"] = frame["selected"] & ~frame["strict_topn"]
        frame["retained"] = frame["selected"] & frame["bond_code"].isin(held_before)
        frame["new_entry"] = frame["selected"] & ~frame["bond_code"].isin(held_before)
        frame["stuck_holdings_count"] = len(stuck)
        frame["entry_open"] = frame["bond_code"].map(entry_open)
        frame["exit_open"] = frame["bond_code"].map(exit_open)
        valid_open = frame["exit_open"].gt(0) & np.isfinite(frame["exit_open"])
        frame["exit_label_price"] = frame["exit_open"]
        frame["exit_price_source"] = np.where(valid_open, "open", "missing")
        if missing_exit_policy == "prior_close_mark":
            fallback = frame["bond_code"].map(prior_close_mark)
            valid_fallback = fallback.gt(0) & np.isfinite(fallback) & ~valid_open
            frame.loc[valid_fallback, "exit_label_price"] = fallback[valid_fallback]
            frame.loc[valid_fallback, "exit_price_source"] = "prior_close_mark"
        valid_label = (
            frame["exit_label_price"].gt(0)
            & np.isfinite(frame["exit_label_price"])
        )
        frame["forward_return"] = np.where(
            valid_label,
            frame["exit_label_price"] / frame["entry_open"] - 1.0,
            np.nan,
        )
        frame["label_complete"] = valid_label
        frame["label_is_proxy"] = frame["exit_price_source"].eq("prior_close_mark")
        for name, wide in feature_wides.items():
            values = pd.to_numeric(wide.loc[signal], errors="coerce")
            frame[name] = frame["bond_code"].map(values)

        complete = frame["forward_return"].notna()
        realized_rank = frame.loc[complete, "forward_return"].rank(
            method="first", ascending=False,
        )
        return_pct = frame.loc[complete, "forward_return"].rank(
            method="average", pct=True,
        )
        frame["realized_rank"] = np.nan
        frame.loc[complete, "realized_rank"] = realized_rank
        frame["return_pct_rank"] = np.nan
        frame.loc[complete, "return_pct_rank"] = return_pct
        frame["realized_topn"] = frame["realized_rank"].le(n_hold).fillna(False)
        frame["missed_winner"] = frame["realized_topn"] & ~frame["selected"]
        frame["held_loser"] = (
            frame["selected"] & frame["return_pct_rank"].le(0.20).fillna(False)
        )
        out.append(frame)

    if not out:
        return _empty_rows(features)
    return pd.concat(out, ignore_index=True)


def weekly_portfolio_returns(rows: pd.DataFrame) -> pd.DataFrame:
    """Aggregate candidate rows to equal-weight weekly diagnostic sleeves."""
    if rows.empty:
        return pd.DataFrame()
    records: list[dict] = []
    cohorts = {
        "selected": lambda g: g["selected"],
        "strict_topn": lambda g: g["strict_topn"],
        "universe": lambda g: pd.Series(True, index=g.index),
        "oracle_topn": lambda g: g["realized_topn"],
        "strict_core": lambda g: g["selected"] & g["strict_topn"],
        "buffer_only": lambda g: g["buffer_only"],
        "retained": lambda g: g["retained"],
        "new_entry": lambda g: g["new_entry"],
    }
    for signal, group in rows.groupby("signal_date", sort=True):
        record = {
            "signal_date": pd.Timestamp(signal),
            "entry_date": pd.Timestamp(group["entry_date"].iloc[0]),
            "exit_date": pd.Timestamp(group["exit_date"].iloc[0]),
            "candidate_count": int(len(group)),
            "complete_label_count": int(group["forward_return"].notna().sum()),
            "stuck_holdings_count": int(group["stuck_holdings_count"].iloc[0]),
        }
        for name, mask_fn in cohorts.items():
            mask = mask_fn(group).astype(bool) & group["forward_return"].notna()
            record[f"{name}_return"] = (
                float(group.loc[mask, "forward_return"].mean()) if mask.any() else np.nan
            )
            record[f"{name}_count"] = int(mask.sum())
        selected_top = group["selected"] & group["realized_topn"]
        denom = int(group["realized_topn"].sum())
        record["winner_capture_rate"] = (
            float(selected_top.sum() / denom) if denom else np.nan
        )
        records.append(record)
    return pd.DataFrame(records).set_index("signal_date").sort_index()


def rank_ic_by_week(rows: pd.DataFrame) -> pd.DataFrame:
    """Spearman IC where a lower score is predicted to earn a higher return."""
    records = []
    for signal, group in rows.groupby("signal_date", sort=True):
        complete = group.dropna(subset=["score", "forward_return"])
        if len(complete) < 3:
            continue
        prediction_rank = (-complete["score"]).rank(method="average")
        return_rank = complete["forward_return"].rank(method="average")
        records.append({
            "signal_date": pd.Timestamp(signal),
            "rank_ic": float(prediction_rank.corr(return_rank)),
            "n": int(len(complete)),
        })
    return pd.DataFrame(records)


def factor_quintile_returns(
    rows: pd.DataFrame,
    feature_names: list[str],
) -> pd.DataFrame:
    """Return week-equal-weight feature quintile returns.

    Quintile 1 always contains the lowest feature values.  Cross-sections with
    fewer than five non-missing observations are excluded for that feature.
    """
    weekly: list[dict] = []
    for signal, group in rows.groupby("signal_date", sort=True):
        for feature in feature_names:
            if feature not in group.columns:
                continue
            complete = group.dropna(subset=[feature, "forward_return"]).copy()
            if len(complete) < 5:
                continue
            pct = complete[feature].rank(method="average", pct=True)
            complete["quintile"] = np.ceil(pct * 5.0).clip(1, 5).astype(int)
            for quintile, q_group in complete.groupby("quintile"):
                weekly.append({
                    "signal_date": pd.Timestamp(signal),
                    "feature": feature,
                    "quintile": int(quintile),
                    "weekly_return": float(q_group["forward_return"].mean()),
                    "n": int(len(q_group)),
                })
    if not weekly:
        return pd.DataFrame(columns=[
            "feature", "quintile", "mean_weekly_return", "n_weeks", "mean_n",
        ])
    detail = pd.DataFrame(weekly)
    return (detail.groupby(["feature", "quintile"], as_index=False)
            .agg(mean_weekly_return=("weekly_return", "mean"),
                 n_weeks=("signal_date", "nunique"),
                 mean_n=("n", "mean")))


def weekly_series_summary(weekly: pd.DataFrame, column: str) -> dict:
    """Summarize a non-overlapping weekly gross-return series."""
    if weekly.empty or column not in weekly:
        return _empty_series_summary()
    series = weekly[column].dropna().astype(float)
    if series.empty:
        return _empty_series_summary()
    total = float((1.0 + series).prod() - 1.0)
    years = max(len(series) / 52.0, 1.0 / 52.0)
    cagr = float((1.0 + total) ** (1.0 / years) - 1.0) if total > -1 else -1.0
    std = float(series.std(ddof=1))
    sharpe = float(series.mean() / std * np.sqrt(52.0)) if std > 0 else np.nan
    return {
        "n_weeks": int(len(series)),
        "total_return_pct": round(total * 100.0, 2),
        "annualized_return_pct": round(cagr * 100.0, 2),
        "weekly_mean_pct": round(float(series.mean()) * 100.0, 4),
        "weekly_sharpe": round(sharpe, 3) if np.isfinite(sharpe) else None,
        "positive_week_pct": round(float((series > 0).mean()) * 100.0, 2),
    }


def cohort_summary(
    rows: pd.DataFrame,
    feature_names: list[str],
) -> dict[str, dict]:
    """Describe selected/missed/loser cohorts with equal week weighting."""
    masks = {
        "selected": rows["selected"],
        "strict_core": rows["selected"] & rows["strict_topn"],
        "buffer_only": rows["buffer_only"],
        "retained": rows["retained"],
        "new_entry": rows["new_entry"],
        "missed_winner": rows["missed_winner"],
        "held_loser": rows["held_loser"],
    }
    out: dict[str, dict] = {}
    for name, mask in masks.items():
        subset = rows.loc[mask].copy()
        row = {
            "occurrences": int(len(subset)),
            "n_weeks": int(subset["signal_date"].nunique()) if len(subset) else 0,
        }
        values = ["forward_return"] + [f for f in feature_names if f in subset.columns]
        for value in values:
            if subset.empty:
                mean_value = np.nan
            else:
                per_week = subset.groupby("signal_date")[value].mean()
                mean_value = float(per_week.mean()) if per_week.notna().any() else np.nan
            key = "mean_weekly_return_pct" if value == "forward_return" else f"mean_{value}"
            row[key] = round(mean_value * 100.0, 4) if value == "forward_return" and np.isfinite(mean_value) else (
                round(mean_value, 4) if np.isfinite(mean_value) else None
            )
        out[name] = row
    return out


def top_occurrences(
    rows: pd.DataFrame,
    flag: str,
    *,
    names: Mapping[str, str] | None = None,
    limit: int = 10,
) -> list[dict]:
    """List bonds most often appearing in a diagnostic cohort."""
    if flag not in rows or rows.empty:
        return []
    subset = rows.loc[rows[flag].fillna(False)].copy()
    if subset.empty:
        return []
    grouped = (subset.groupby("bond_code", as_index=False)
               .agg(occurrences=("signal_date", "size"),
                    n_weeks=("signal_date", "nunique"),
                    mean_forward_return=("forward_return", "mean")))
    grouped = grouped.sort_values(
        ["occurrences", "mean_forward_return", "bond_code"],
        ascending=[False, False, True],
    ).head(limit)
    name_map = names or {}
    return [{
        "bond_code": str(row.bond_code),
        "bond_name": str(name_map.get(str(row.bond_code), "")),
        "occurrences": int(row.occurrences),
        "n_weeks": int(row.n_weeks),
        "mean_forward_return_pct": round(float(row.mean_forward_return) * 100.0, 2),
    } for row in grouped.itertuples(index=False)]


def _empty_rows(features: Mapping[str, pd.DataFrame] | None) -> pd.DataFrame:
    columns = [
        "signal_date", "entry_date", "exit_date", "bond_code", "score", "rank",
        "rank_pct", "selected", "strict_topn", "buffer_only", "retained", "new_entry",
        "stuck_holdings_count", "entry_open", "exit_open", "exit_label_price",
        "exit_price_source", "forward_return", "label_complete", "label_is_proxy",
        "realized_rank", "return_pct_rank", "realized_topn",
        "missed_winner", "held_loser",
    ] + list((features or {}).keys())
    return pd.DataFrame(columns=columns)


def _empty_series_summary() -> dict:
    return {
        "n_weeks": 0,
        "total_return_pct": None,
        "annualized_return_pct": None,
        "weekly_mean_pct": None,
        "weekly_sharpe": None,
        "positive_week_pct": None,
    }
