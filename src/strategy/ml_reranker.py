"""双低候选池的机器学习重排序：纯数据与权重函数，不负责拟合模型。

研究边界：先用主策略资格条件与双低分圈定候选池，再让模型只在候选池内重排。
所有特征取信号日收盘及以前的数据；标签是本次执行开盘到下次执行开盘的收益。
模型拟合与滚动样本外验证在 ``src.backtest.run_ml_reranker``，本模块保持 pandas 纯函数，
便于单元测试锁住时序和权重契约。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.backtest.calendar import next_trading_day, rebalance_dates
from src.backtest.portfolio import topn_weights
from src.strategy.downward import cumulative_revisions_wide


FEATURE_COLUMNS = (
    "double_low",
    "bond_price",
    "premium",
    "price_to_floor",
    "conv_value",
    "downward_revisions",
    "bond_ret_5",
    "bond_ret_20",
    "bond_ret_60",
    "bond_vol_20",
    "bond_vol_60",
    "volume_20",
    "volume_trend",
    "stock_price",
    "stock_ret_20",
    "stock_ret_60",
    "stock_vol_20",
    "stock_vol_60",
    "missing_frac",
)


def _panel_wide(panel: pd.DataFrame, field: str, index, columns) -> pd.DataFrame:
    if field not in panel:
        return pd.DataFrame(np.nan, index=index, columns=columns)
    return panel.pivot_table(index="date", columns="bond_code", values=field).reindex(
        index=index, columns=columns,
    )


def make_feature_wides(
    panel: pd.DataFrame,
    raw_score: pd.DataFrame,
    close_wide: pd.DataFrame,
    volume_wide: pd.DataFrame | None = None,
    stock_close_wide: pd.DataFrame | None = None,
) -> dict[str, pd.DataFrame]:
    """构造信号日可见的逐日特征宽表；不做跨全样本标准化。

    收益和波动先把停牌日收盘向前填充，表示停牌期间价格不变；上市前仍为 NaN。
    所有 rolling 都是向后窗口，行 t 只依赖 <=t 的数据。
    """
    idx, cols = raw_score.index, raw_score.columns
    panel = panel.copy()
    panel["date"] = pd.to_datetime(panel["date"], errors="coerce")
    panel["bond_code"] = panel["bond_code"].astype(str).str.zfill(6)

    price = _panel_wide(panel, "bond_price", idx, cols).combine_first(close_wide)
    premium = _panel_wide(panel, "premium_em_pct", idx, cols)
    floor = _panel_wide(panel, "bond_floor", idx, cols).replace(0, np.nan)
    conv_value = _panel_wide(panel, "conv_value_em", idx, cols)
    # The panel field is a full-history per-bond constant and is look-ahead biased.
    revisions = cumulative_revisions_wide(pd.DatetimeIndex(idx), cols)

    close_ff = close_wide.reindex(index=idx, columns=cols).ffill()
    bond_ret = close_ff.pct_change(fill_method=None)
    volume = (volume_wide.reindex(index=idx, columns=cols)
              if volume_wide is not None else pd.DataFrame(np.nan, index=idx, columns=cols))
    volume = volume.apply(pd.to_numeric, errors="coerce")
    volume_5 = volume.rolling(5, min_periods=3).mean()
    volume_20 = volume.rolling(20, min_periods=10).mean()

    stock = (stock_close_wide.reindex(index=idx, columns=cols).apply(
        pd.to_numeric, errors="coerce",
    ).ffill()
             if stock_close_wide is not None
             else pd.DataFrame(np.nan, index=idx, columns=cols))
    stock_ret = stock.pct_change(fill_method=None)

    return {
        "double_low": raw_score.reindex(index=idx, columns=cols),
        "bond_price": price,
        "premium": premium,
        "price_to_floor": price / floor,
        "conv_value": conv_value,
        "downward_revisions": revisions,
        "bond_ret_5": close_ff / close_ff.shift(5) - 1.0,
        "bond_ret_20": close_ff / close_ff.shift(20) - 1.0,
        "bond_ret_60": close_ff / close_ff.shift(60) - 1.0,
        "bond_vol_20": bond_ret.rolling(20, min_periods=10).std(),
        "bond_vol_60": bond_ret.rolling(60, min_periods=30).std(),
        "volume_20": np.log1p(volume_20.clip(lower=0)),
        "volume_trend": volume_5 / volume_20.replace(0, np.nan) - 1.0,
        "stock_price": stock,
        "stock_ret_20": stock / stock.shift(20) - 1.0,
        "stock_ret_60": stock / stock.shift(60) - 1.0,
        "stock_vol_20": stock_ret.rolling(20, min_periods=10).std(),
        "stock_vol_60": stock_ret.rolling(60, min_periods=30).std(),
    }


def build_weekly_dataset(
    raw_score: pd.DataFrame,
    open_wide: pd.DataFrame,
    close_wide: pd.DataFrame,
    eligible_wide: pd.DataFrame,
    feature_wides: dict[str, pd.DataFrame],
    *,
    candidate_pool: int = 60,
) -> pd.DataFrame:
    """生成 date x bond 的周度训练/预测长表。

    标签严格匹配策略时序：信号日 t 收盘后决定，entry_date=t 后首个交易日开盘，
    exit_date=下一信号日后的首个交易日开盘。退出开盘缺失时退回 exit_date 当日已知的
    最后有效收盘用于训练标签，避免退市/停牌坏样本因 NaN 被静默删掉；入口无开盘则不可买，
    标签保持 NaN。最后一个可预测信号日没有下一周标签，但仍保留供真实滚动预测。
    """
    if candidate_pool <= 0:
        raise ValueError("candidate_pool 必须为正数")
    cal = pd.DatetimeIndex(raw_score.index)
    signals = rebalance_dates(cal, "W")
    exec_days = {sd: next_trading_day(cal, sd) for sd in signals}
    close_ff = close_wide.reindex(index=cal, columns=raw_score.columns).ffill()
    prior_close_ff = close_ff.shift(1)
    base_features = [c for c in FEATURE_COLUMNS if c != "missing_frac"]
    rows: list[pd.DataFrame] = []

    for i, sd in enumerate(signals):
        entry = exec_days.get(sd)
        if entry is None:
            continue
        raw = raw_score.loc[sd]
        ok_row = (eligible_wide.loc[sd] if sd in eligible_wide.index
                  else pd.Series(False, index=raw.index))
        ok = ok_row.reindex(raw.index).fillna(False).astype(bool)
        candidates = list(raw[ok & raw.notna()].nsmallest(candidate_pool).index)
        if not candidates:
            continue

        x = pd.DataFrame(index=pd.Index(candidates, name="bond_code"))
        for name in base_features:
            wide = feature_wides.get(name)
            values = (wide.loc[sd].reindex(candidates) if wide is not None and sd in wide.index
                      else pd.Series(np.nan, index=candidates))
            # 每个信号日只做横截面百分位；不使用未来日期的均值/方差。
            x[name] = pd.to_numeric(values, errors="coerce").rank(
                pct=True, method="average",
            )
        x["missing_frac"] = x[base_features].isna().mean(axis=1)

        next_signal = signals[i + 1] if i + 1 < len(signals) else None
        exit_day = exec_days.get(next_signal) if next_signal is not None else None
        future = pd.Series(np.nan, index=candidates, dtype=float)
        used_exit_fallback = pd.Series(False, index=candidates, dtype=bool)
        if exit_day is not None:
            entry_row = (open_wide.loc[entry] if entry in open_wide.index
                         else pd.Series(np.nan, index=open_wide.columns))
            exit_row = (open_wide.loc[exit_day] if exit_day in open_wide.index
                        else pd.Series(np.nan, index=open_wide.columns))
            entry_px = pd.to_numeric(entry_row.reindex(candidates), errors="coerce")
            exit_open = pd.to_numeric(exit_row.reindex(candidates), errors="coerce")
            # The exit-day close is not known at the intended exit open. When the
            # open is missing, use only the last close known before that open.
            exit_fallback = pd.to_numeric(
                prior_close_ff.loc[exit_day].reindex(candidates), errors="coerce",
            )
            used_exit_fallback = exit_open.isna() & exit_fallback.notna()
            exit_px = exit_open.where(exit_open.notna(), exit_fallback)
            valid = entry_px.notna() & (entry_px > 0) & exit_px.notna() & (exit_px > 0)
            future.loc[valid] = exit_px.loc[valid] / entry_px.loc[valid] - 1.0

        target = future.rank(pct=True, method="average") - 0.5
        x = x.reset_index()
        x.insert(0, "signal_date", pd.Timestamp(sd))
        x.insert(1, "entry_date", pd.Timestamp(entry))
        x.insert(2, "exit_date", pd.Timestamp(exit_day) if exit_day is not None else pd.NaT)
        x["future_return"] = x["bond_code"].map(future)
        median = float(future.median()) if future.notna().any() else np.nan
        x["future_excess"] = x["future_return"] - median
        x["target_rank"] = x["bond_code"].map(target)
        x["used_exit_fallback"] = x["bond_code"].map(used_exit_fallback).fillna(False)
        rows.append(x)

    if not rows:
        return pd.DataFrame(columns=["signal_date", "entry_date", "exit_date", "bond_code",
                                     *FEATURE_COLUMNS, "future_return", "future_excess",
                                     "target_rank", "used_exit_fallback"])
    return pd.concat(rows, ignore_index=True).sort_values(
        ["signal_date", "bond_code"], kind="stable",
    ).reset_index(drop=True)


def strict_train_mask(dataset: pd.DataFrame, cutoff) -> pd.Series:
    """只允许标签结束日严格早于预测期，边界重叠样本也排除。"""
    cutoff = pd.Timestamp(cutoff)
    exits = pd.to_datetime(dataset["exit_date"], errors="coerce")
    target = pd.to_numeric(dataset["target_rank"], errors="coerce")
    return target.notna() & exits.notna() & exits.lt(cutoff)


def validation_mask(dataset: pd.DataFrame, year: int) -> pd.Series:
    """Use only labels that both start and finish inside the validation year."""
    signals = pd.to_datetime(dataset["signal_date"], errors="coerce")
    exits = pd.to_datetime(dataset["exit_date"], errors="coerce")
    target = pd.to_numeric(dataset["target_rank"], errors="coerce")
    return (
        signals.dt.year.eq(year)
        & exits.lt(pd.Timestamp(f"{year + 1}-01-01"))
        & target.notna()
    )


def mean_rank_ic(rows: pd.DataFrame, prediction_col: str = "prediction") -> dict:
    """逐信号日算预测与未来收益的 Spearman IC，再等权汇总各日期。"""
    ics = []
    for _, group in rows.groupby("signal_date"):
        g = group[[prediction_col, "future_return"]].dropna()
        if len(g) < 5 or g[prediction_col].nunique() < 2 or g["future_return"].nunique() < 2:
            continue
        a = g[prediction_col].rank(method="average")
        b = g["future_return"].rank(method="average")
        ic = a.corr(b)
        if pd.notna(ic):
            ics.append(float(ic))
    if not ics:
        return {"mean_ic": None, "median_ic": None, "positive_rate_pct": None, "n_dates": 0}
    s = pd.Series(ics)
    return {
        "mean_ic": round(float(s.mean()), 4),
        "median_ic": round(float(s.median()), 4),
        "positive_rate_pct": round(float((s > 0).mean()) * 100, 2),
        "n_dates": int(len(s)),
    }


def scores_from_predictions(
    predicted_rows: pd.DataFrame,
    columns,
    *,
    ml_weight: float = 0.30,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """返回同候选池的 (纯双低分数, 双低+ML混合分数)，均为越小越优。"""
    if not 0.0 <= ml_weight <= 1.0:
        raise ValueError("ml_weight 必须在 [0,1]")
    columns = list(columns)
    if predicted_rows.empty or not {"signal_date", "bond_code"}.issubset(predicted_rows):
        empty = pd.DataFrame(np.nan, index=pd.DatetimeIndex([]), columns=columns, dtype=float)
        return empty, empty.copy()
    dates = pd.DatetimeIndex(sorted(pd.to_datetime(predicted_rows["signal_date"]).unique()))
    base = pd.DataFrame(np.nan, index=dates, columns=columns, dtype=float)
    blend = base.copy()
    for day, group in predicted_rows.groupby("signal_date"):
        day = pd.Timestamp(day)
        g = group.dropna(subset=["prediction", "double_low"]).copy()
        if g.empty:
            continue
        g["bond_code"] = g["bond_code"].astype(str)
        g = g[g["bond_code"].isin(columns)]
        if g.empty:
            continue
        g["base_rank"] = pd.to_numeric(g["double_low"], errors="coerce")
        g["ml_rank"] = pd.to_numeric(g["prediction"], errors="coerce").rank(
            ascending=False, pct=True, method="average",
        )
        g["blend_score"] = (1.0 - ml_weight) * g["base_rank"] + ml_weight * g["ml_rank"]
        codes = g["bond_code"].tolist()
        base.loc[day, codes] = g["base_rank"].to_numpy()
        blend.loc[day, codes] = g["blend_score"].to_numpy()
    return base, blend


def signal_scores_to_weights(
    signal_scores: pd.DataFrame,
    calendar: pd.DatetimeIndex,
    *,
    n_hold: int = 20,
    buffer_mult: float = 2.0,
    execution_open_wide: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """只在周度信号行更新缓冲带，非信号日保持整行 NaN（引擎语义=无指令）。"""
    weights = topn_weights(
        signal_scores, None, n_hold, buffer_mult, rebalance_freq="W",
        execution_open_wide=execution_open_wide,
    )
    return weights.reindex(index=calendar, columns=signal_scores.columns)
