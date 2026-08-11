"""主策略固定窗口监控的纯计算函数。

窗口统一在策略净值与基准的真实共同交易日上计算，不前向填充过期基准；
13/26/52 周按共同截止日向前取目标日当日或之前最后一个共同交易日。
"""
from __future__ import annotations

from collections.abc import Mapping
import hashlib
import json

import numpy as np
import pandas as pd

from src.backtest.metrics import TRADING_DAYS
from src.paper_trading.realistic_account import (
    EVIDENCE_LIVE_PROXY,
    EVIDENCE_RECONSTRUCTION,
    EVIDENCE_UNCLASSIFIED,
    classify_fill_evidence,
)

WINDOW_WEEKS = (13, 26, 52)
ACTIVE_ORDER_STATUSES = frozenset({"PLANNED", "PARTIAL"})
EXECUTED_FILL_STATUSES = frozenset({"FILLED", "PARTIAL"})
ZERO_TOLERANCE = 1e-12


def clean_series(series: pd.Series, *, positive: bool = False) -> pd.Series:
    """规范日期索引、去重并排序；同日重复取最后一条。"""
    out = pd.to_numeric(series, errors="coerce").dropna().copy()
    out.index = pd.to_datetime(out.index)
    out = out.groupby(level=0).last().sort_index()
    if positive:
        if bool((out <= 0).any()):
            raise ValueError("净值或指数水平包含非正值")
    return out


def strategy_config_hash(parameters: Mapping) -> str:
    """为策略参数生成稳定短哈希，键顺序变化不应改变版本标识。"""
    encoded = json.dumps(
        dict(parameters),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:12]


def last_observed_date(frame: pd.DataFrame):
    """Return the last row containing data instead of a date added only by reindexing."""
    observed = frame.dropna(axis=0, how="all")
    return observed.index.max() if not observed.empty else None


def trailing_window_metrics(
    nav: pd.Series,
    benchmark: pd.Series,
    *,
    weeks: int,
    turnover: pd.Series | None = None,
) -> dict:
    """计算一个固定周数窗口，数据不足时显式返回 ``available=False``。"""
    if weeks <= 0:
        raise ValueError("weeks 必须为正整数")

    strategy = clean_series(nav, positive=True)
    bench = clean_series(benchmark, positive=True)
    common = strategy.index.intersection(bench.index).sort_values()
    if len(common) < 2:
        return _unavailable(weeks, "策略与基准共同交易日不足2个")

    end = common[-1]
    target = end - pd.Timedelta(weeks=weeks)
    start_pos = int(common.searchsorted(target, side="right")) - 1
    if start_pos < 0 or start_pos >= len(common) - 1:
        return _unavailable(weeks, "历史长度不足")
    start = common[start_pos]

    # 起点取边界日当日或之前最后一个共同交易日，确保覆盖完整N周。
    # 若此前超过一周都没有共同数据，则不把大缺口冒充正常窗口。
    if start < target - pd.Timedelta(days=7):
        return _unavailable(weeks, "历史长度不足完整窗口")

    common_window = common[(common >= start) & (common <= end)]
    if len(common_window) < 2:
        return _unavailable(weeks, "窗口内共同交易日不足2个")

    # 共同交易日只负责确定可公平比较的起止点。风险指标仍使用窗口内全部策略日；
    # 若基准偶尔缺一天，不能顺手把策略那天的回撤和波动也删掉。
    strategy_window = strategy[(strategy.index >= start) & (strategy.index <= end)]
    strategy_return = float(strategy.loc[end] / strategy.loc[start] - 1.0)
    benchmark_return = float(bench.loc[end] / bench.loc[start] - 1.0)
    geometric_excess = float(
        (1.0 + strategy_return) / (1.0 + benchmark_return) - 1.0
    )

    daily_returns = strategy_window.pct_change().dropna()
    volatility = (
        float(daily_returns.std(ddof=1) * np.sqrt(TRADING_DAYS))
        if len(daily_returns) >= 2 else np.nan
    )
    daily_std = daily_returns.std(ddof=1)
    sharpe = (
        float(daily_returns.mean() / daily_std * np.sqrt(TRADING_DAYS))
        if len(daily_returns) >= 2 and daily_std > ZERO_TOLERANCE else np.nan
    )
    max_drawdown = float(
        (strategy_window / strategy_window.cummax() - 1.0).min()
    )
    calendar_days = int((end - start).days)
    annualized_return = (
        float((1.0 + strategy_return) ** (365.25 / calendar_days) - 1.0)
        if calendar_days > 0 and strategy_return > -1.0 else np.nan
    )
    calmar = (
        float(annualized_return / abs(max_drawdown))
        if max_drawdown < 0 and np.isfinite(annualized_return) else np.nan
    )

    weekly_nav = strategy_window.resample("W-FRI").last().dropna()
    weekly_returns = weekly_nav.pct_change().dropna()
    weekly_win_rate = (
        float((weekly_returns > 0).mean()) if len(weekly_returns) else np.nan
    )
    best_week = float(weekly_returns.max()) if len(weekly_returns) else np.nan
    worst_week = float(weekly_returns.min()) if len(weekly_returns) else np.nan

    # Compare both legs over the same common-date intervals. If the benchmark misses
    # a date, both returns span the same multi-day interval.
    paired_levels = pd.concat(
        [
            strategy.reindex(common_window).rename("strategy"),
            bench.reindex(common_window).rename("benchmark"),
        ],
        axis=1,
    ).dropna()
    paired_returns = paired_levels.pct_change().dropna()
    active_returns = (
        paired_returns["strategy"] - paired_returns["benchmark"]
    ).dropna()
    active_std = active_returns.std(ddof=1)
    tracking_error = (
        float(active_std * np.sqrt(TRADING_DAYS))
        if len(active_returns) >= 2 else np.nan
    )
    information_ratio = (
        float(active_returns.mean() / active_std * np.sqrt(TRADING_DAYS))
        if len(active_returns) >= 2 and active_std > ZERO_TOLERANCE else np.nan
    )

    turnover_pct = None
    rebalance_count = None
    if turnover is not None:
        turn = clean_series(turnover)
        # 净值起点已经包含 start 当日执行后的结果，因此换手只统计 (start, end]。
        selected = turn[(turn.index > start) & (turn.index <= end)]
        turnover_pct = round(float(selected.sum()) * 100.0, 2)
        rebalance_count = int(len(selected))

    return {
        "available": True,
        "weeks": int(weeks),
        "target_start": str(target.date()),
        "start": str(start.date()),
        "end": str(end.date()),
        "calendar_days": calendar_days,
        "strategy_observations": int(len(strategy_window)),
        "common_observations": int(len(common_window)),
        "active_return_observations": int(len(active_returns)),
        "strategy_return_decimal": strategy_return,
        "strategy_return_pct": round(strategy_return * 100.0, 2),
        "annualized_return_pct": round(annualized_return * 100.0, 2)
        if np.isfinite(annualized_return) else None,
        "benchmark_return_pct": round(benchmark_return * 100.0, 2),
        "geometric_excess_decimal": geometric_excess,
        "geometric_excess_pct": round(geometric_excess * 100.0, 2),
        "max_drawdown_pct": round(max_drawdown * 100.0, 2),
        "annualized_vol_pct": round(volatility * 100.0, 2)
        if np.isfinite(volatility) else None,
        "sharpe": round(sharpe, 2) if np.isfinite(sharpe) else None,
        "calmar": round(calmar, 2) if np.isfinite(calmar) else None,
        "weekly_win_rate_pct": round(weekly_win_rate * 100.0, 2)
        if np.isfinite(weekly_win_rate) else None,
        "best_week_pct": round(best_week * 100.0, 2)
        if np.isfinite(best_week) else None,
        "worst_week_pct": round(worst_week * 100.0, 2)
        if np.isfinite(worst_week) else None,
        "tracking_error_pct": round(tracking_error * 100.0, 2)
        if np.isfinite(tracking_error) else None,
        "information_ratio": round(information_ratio, 2)
        if np.isfinite(information_ratio) else None,
        "turnover_pct": turnover_pct,
        "rebalance_count": rebalance_count,
    }


def all_window_metrics(
    nav: pd.Series,
    benchmark: pd.Series,
    *,
    turnover: pd.Series | None = None,
    windows: tuple[int, ...] = WINDOW_WEEKS,
) -> dict[str, dict]:
    """一次计算全部固定窗口。"""
    return {
        str(weeks): trailing_window_metrics(
            nav, benchmark, weeks=weeks, turnover=turnover,
        )
        for weeks in windows
    }


def classify_state(windows: Mapping[str, Mapping]) -> dict:
    """按项目既定纪律给出绿/黄/红，不把单个短窗口亏损当失效。"""
    required = ("13", "26", "52")
    if any(not windows.get(key, {}).get("available") for key in required):
        return {
            "state": "INSUFFICIENT",
            "label": "样本不足",
            "reason": "13/26/52周窗口尚未全部可计算，不做策略失效判断。",
        }

    def weak(key: str) -> bool:
        row = windows[key]
        strategy_return = row.get("strategy_return_decimal")
        if strategy_return is None:
            strategy_return = float(row["strategy_return_pct"]) / 100.0
        geometric_excess = row.get("geometric_excess_decimal")
        if geometric_excess is None:
            geometric_excess = float(row["geometric_excess_pct"]) / 100.0
        return (
            float(strategy_return) < -ZERO_TOLERANCE
            and float(geometric_excess) < -ZERO_TOLERANCE
        )

    weak_13 = weak("13")
    weak_26 = weak("26")
    weak_52 = weak("52")
    if weak_26 and weak_52:
        return {
            "state": "RED",
            "label": "红色",
            "reason": "26周和52周同时绝对亏损且跑输基准，应先做数据/执行/风格/结构归因，再决定是否优化。",
        }
    if weak_13 or weak_26 or weak_52:
        return {
            "state": "YELLOW",
            "label": "黄色",
            "reason": "至少一个窗口绝对亏损且跑输基准，但中长期尚未同时确认；保持规则冻结并继续归因观察。",
        }
    return {
        "state": "GREEN",
        "label": "绿色",
        "reason": "没有窗口同时出现绝对亏损与相对跑输；继续按冻结规则跟踪。",
    }


def freshness_summary(
    *,
    panel_end,
    benchmark_end,
    paper_end=None,
    signal_end=None,
) -> dict:
    """集中披露各层截止日，不把半新半旧的数据称为同一时点结果。"""
    dates = {
        "panel_end": _date_text(panel_end),
        "benchmark_end": _date_text(benchmark_end),
        "paper_end": _date_text(paper_end),
        "signal_end": _date_text(signal_end),
    }
    historical_aligned = (
        dates["panel_end"] is not None
        and dates["panel_end"] == dates["benchmark_end"]
    )
    paper_aligned = (
        dates["panel_end"] is not None
        and dates["panel_end"] == dates["paper_end"]
    )
    return {
        **dates,
        "historical_aligned": historical_aligned,
        "paper_aligned": paper_aligned,
        "status": "ALIGNED" if historical_aligned and paper_aligned else "MISMATCH",
    }


def assess_monitor_status(
    freshness: Mapping,
    state: Mapping,
    paper: Mapping | None = None,
) -> dict:
    """先判数据与执行，再映射策略窗口状态。"""
    if freshness.get("status") != "ALIGNED":
        return {
            "status": "DATA_STALE",
            "label": "数据未对齐",
            "reason": "面板、基准或现实账户截止日不一致，先完成数据闭环，不判断策略强弱。",
        }
    if state.get("state") == "INSUFFICIENT":
        return {
            "status": "INSUFFICIENT_HISTORY",
            "label": "历史不足",
            "reason": state.get("reason"),
        }
    if paper and int(paper.get("failed_orders", 0)) > 0:
        return {
            "status": "EXECUTION_ALERT",
            "label": "执行告警",
            "reason": f"现实账户存在 {paper['failed_orders']} 笔失败订单，先核查执行原因。",
        }
    mapping = {
        "GREEN": ("HEALTHY", "正常跟踪"),
        "YELLOW": ("WATCH", "观察"),
        "RED": ("WEAK", "持续弱化"),
    }
    status, label = mapping.get(state.get("state"), ("WATCH", "观察"))
    return {"status": status, "label": label, "reason": state.get("reason")}


def summarize_paper_account(
    nav_frame: pd.DataFrame,
    pending_frame: pd.DataFrame | None = None,
    fills_frame: pd.DataFrame | None = None,
    *,
    strategy: str = "baseline_buffer",
) -> dict:
    """汇总现实纸面账户；历史不足时只报告实际覆盖，不外推固定窗口。"""
    required = {"date", "strategy", "nav", "cash"}
    missing = required.difference(nav_frame.columns)
    if missing:
        raise ValueError(f"nav_realistic 缺少字段：{sorted(missing)}")

    frame = nav_frame.loc[nav_frame["strategy"].astype(str) == strategy].copy()
    if frame.empty:
        return {"available": False, "strategy": strategy, "reason": "没有现实账户净值"}
    frame["date"] = pd.to_datetime(frame["date"])
    frame["nav"] = pd.to_numeric(frame["nav"], errors="coerce")
    frame["cash"] = pd.to_numeric(frame["cash"], errors="coerce")
    frame = frame.dropna(subset=["date", "nav", "cash"])
    if bool((frame["nav"] <= 0).any()):
        raise ValueError("现实账户净值包含非正值")
    frame = frame.sort_values("date").drop_duplicates("date", keep="last")
    if frame.empty or float(frame.iloc[-1]["nav"]) <= 0:
        return {"available": False, "strategy": strategy, "reason": "现实账户净值无有效值"}

    first = frame.iloc[0]
    latest = frame.iloc[-1]
    nav_latest = float(latest["nav"])
    active_orders = 0
    active_remaining_shares = 0
    failed_orders = 0
    historical_failed_orders = 0
    order_status_counts: dict[str, int] = {}
    pending_for_join = pd.DataFrame()
    if pending_frame is not None and not pending_frame.empty:
        pending = pending_frame.copy()
        if {"strategy", "status"}.issubset(pending.columns):
            pending = pending[pending["strategy"].astype(str) == strategy]
            if "updated_at" in pending.columns:
                pending = pending.sort_values("updated_at")
            if "order_id" in pending.columns:
                pending = pending.drop_duplicates("order_id", keep="last")
            pending_for_join = pending
            statuses = pending["status"].astype(str)
            order_status_counts = {
                key: int(value) for key, value in statuses.value_counts().items()
            }
            active = pending[statuses.isin(ACTIVE_ORDER_STATUSES)]
            active_orders = int(len(active))
            historical_failed_orders = int((statuses == "FAILED").sum())
            current_batch = pending
            if "signal_date" in pending.columns:
                signal_dates = pd.to_datetime(
                    pending["signal_date"], errors="coerce",
                )
                if signal_dates.notna().any():
                    current_batch = pending.loc[
                        signal_dates == signal_dates.max()
                    ]
            failed_orders = int(
                (current_batch["status"].astype(str) == "FAILED").sum()
            )
            if "remaining_shares" in active.columns:
                active_remaining_shares = int(
                    pd.to_numeric(active["remaining_shares"], errors="coerce")
                    .fillna(0).clip(lower=0).sum()
                )

    fill_metrics = _paper_fill_metrics(
        fills_frame, pending_for_join, strategy=strategy,
    )
    fixed_windows = _paper_fixed_windows(frame.set_index("date")["nav"])
    fixed_windows_available = all(
        row.get("available") for row in fixed_windows.values()
    )
    return {
        "available": True,
        "strategy": strategy,
        "start": str(first["date"].date()),
        "end": str(latest["date"].date()),
        "observations": int(len(frame)),
        "covered_days": int((latest["date"] - first["date"]).days),
        "nav": round(nav_latest, 2),
        "return_since_start_pct": round(
            (nav_latest / float(first["nav"]) - 1.0) * 100.0, 2,
        ),
        "cash": round(float(latest["cash"]), 2),
        "cash_weight_pct": round(float(latest["cash"]) / nav_latest * 100.0, 2),
        "active_orders": active_orders,
        "active_remaining_shares": active_remaining_shares,
        "failed_orders": failed_orders,
        "historical_failed_orders": historical_failed_orders,
        "order_status_counts": order_status_counts,
        **fill_metrics,
        "fixed_windows": fixed_windows,
        "fixed_windows_available": fixed_windows_available,
        "fixed_windows_note": (
            "现实账本已覆盖全部固定窗口。"
            if fixed_windows_available
            else "现实账本覆盖不足全部固定窗口；缺失窗口不计算或外推纸面收益。"
        ),
    }


def _unavailable(weeks: int, reason: str) -> dict:
    return {"available": False, "weeks": int(weeks), "reason": reason}


def _paper_fixed_windows(nav: pd.Series) -> dict[str, dict]:
    series = clean_series(nav, positive=True)
    if series.empty:
        return {
            str(weeks): _unavailable(weeks, "现实账户净值不可用")
            for weeks in WINDOW_WEEKS
        }
    end = series.index[-1]
    out: dict[str, dict] = {}
    for weeks in WINDOW_WEEKS:
        target = end - pd.Timedelta(weeks=weeks)
        pos = int(series.index.searchsorted(target, side="right")) - 1
        if (
            pos < 0
            or pos >= len(series) - 1
            or series.index[pos] < target - pd.Timedelta(days=7)
        ):
            out[str(weeks)] = _unavailable(weeks, "现实账本历史不足")
            continue
        window = series.iloc[pos:]
        start = window.index[0]
        ret = float(window.iloc[-1] / window.iloc[0] - 1.0)
        drawdown = float((window / window.cummax() - 1.0).min())
        out[str(weeks)] = {
            "available": True,
            "weeks": weeks,
            "start": str(start.date()),
            "end": str(end.date()),
            "return_pct": round(ret * 100.0, 2),
            "max_drawdown_pct": round(drawdown * 100.0, 2),
            "observations": int(len(window)),
        }
    return out


def _paper_fill_metrics(
    fills_frame: pd.DataFrame | None,
    pending_frame: pd.DataFrame,
    *,
    strategy: str,
) -> dict:
    empty = {
        "ledger_fill_records": 0,
        "live_proxy_fill_records": 0,
        "reconstruction_fill_records": 0,
        "unclassified_fill_records": 0,
        "fill_records": 0,
        "filled_orders": 0,
        "filled_gross_amount": 0.0,
        "weighted_implementation_shortfall_bp": None,
        "latest_execution_date": None,
        "median_calendar_lag_days": None,
        "max_calendar_lag_days": None,
    }
    if fills_frame is None or fills_frame.empty:
        return empty
    fills = fills_frame.copy()
    required = {"strategy", "status", "order_id", "action", "price", "gross_amount"}
    if not required.issubset(fills.columns):
        return empty
    fills = fills[
        (fills["strategy"].astype(str) == strategy)
        & (fills["status"].astype(str).isin(EXECUTED_FILL_STATUSES))
    ].copy()
    if fills.empty:
        return empty
    if "evidence_class" not in fills.columns:
        fills["evidence_class"] = ""
    fills["evidence_class"] = fills.apply(
        lambda row: classify_fill_evidence(
            row.get("evidence_class", ""),
            notes=row.get("notes", ""),
            price_source=row.get("price_source", ""),
        ),
        axis=1,
    )
    evidence_counts = {
        "ledger_fill_records": int(len(fills)),
        "live_proxy_fill_records": int(
            fills["evidence_class"].eq(EVIDENCE_LIVE_PROXY).sum()
        ),
        "reconstruction_fill_records": int(
            fills["evidence_class"].eq(EVIDENCE_RECONSTRUCTION).sum()
        ),
        "unclassified_fill_records": int(
            fills["evidence_class"].eq(EVIDENCE_UNCLASSIFIED).sum()
        ),
    }
    fills = fills[fills["evidence_class"].eq(EVIDENCE_LIVE_PROXY)].copy()
    if fills.empty:
        return {**empty, **evidence_counts}
    fills["price"] = pd.to_numeric(fills["price"], errors="coerce")
    fills["gross_amount"] = pd.to_numeric(fills["gross_amount"], errors="coerce")
    fills = fills.dropna(subset=["price", "gross_amount"])
    fills = fills[(fills["price"] > 0) & (fills["gross_amount"] > 0)]
    if fills.empty:
        return empty

    weighted_shortfall = None
    if (
        not pending_frame.empty
        and {"order_id", "planned_price"}.issubset(pending_frame.columns)
    ):
        planned = pending_frame[["order_id", "planned_price"]].copy()
        planned["planned_price"] = pd.to_numeric(
            planned["planned_price"], errors="coerce",
        )
        merged = fills.merge(planned, on="order_id", how="left")
        merged = merged[merged["planned_price"] > 0].copy()
        if not merged.empty:
            buy = merged["action"].astype(str).str.upper() == "BUY"
            merged["implementation_shortfall_bp"] = np.where(
                buy,
                (merged["price"] - merged["planned_price"])
                / merged["planned_price"] * 10000.0,
                (merged["planned_price"] - merged["price"])
                / merged["planned_price"] * 10000.0,
            )
            weighted_shortfall = float(
                np.average(
                    merged["implementation_shortfall_bp"],
                    weights=merged["gross_amount"],
                )
            )

    execution_dates = (
        pd.to_datetime(fills["execution_date"], errors="coerce")
        if "execution_date" in fills.columns
        else pd.Series(pd.NaT, index=fills.index)
    )
    signal_dates = (
        pd.to_datetime(fills["signal_date"], errors="coerce")
        if "signal_date" in fills.columns
        else pd.Series(pd.NaT, index=fills.index)
    )
    calendar_lags = (execution_dates - signal_dates).dt.days.dropna()
    calendar_lags = calendar_lags[calendar_lags >= 0]

    return {
        **evidence_counts,
        "fill_records": int(len(fills)),
        "filled_orders": int(fills["order_id"].nunique()),
        "filled_gross_amount": round(float(fills["gross_amount"].sum()), 2),
        "weighted_implementation_shortfall_bp": round(weighted_shortfall, 2)
        if weighted_shortfall is not None and np.isfinite(weighted_shortfall)
        else None,
        "latest_execution_date": (
            str(execution_dates.max().date())
            if execution_dates.notna().any()
            else None
        ),
        "median_calendar_lag_days": (
            round(float(calendar_lags.median()), 1)
            if len(calendar_lags)
            else None
        ),
        "max_calendar_lag_days": (
            int(calendar_lags.max()) if len(calendar_lags) else None
        ),
    }


def _date_text(value) -> str | None:
    if value is None or pd.isna(value):
        return None
    return str(pd.Timestamp(value).date())
