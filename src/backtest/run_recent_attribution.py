"""Run the pre-registered recent double-low performance attribution.

Usage from the repository root::

    py -3.14 -B -m src.backtest.run_recent_attribution

The formal engine comparison is a net backtest.  Candidate labels and cohort
returns are gross, hindsight diagnostics from one execution open to the next;
they explain mechanisms but are not a tradable backtest or fresh OOS evidence.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.backtest.engine import BacktestResult, run_backtest
from src.backtest.loader import aligned_wides
from src.backtest.metrics import compute_metrics
from src.backtest.recent_attribution import (
    build_opportunity_rows,
    cohort_summary,
    complete_signal_windows,
    factor_quintile_returns,
    rank_ic_by_week,
    top_occurrences,
    weekly_portfolio_returns,
    weekly_series_summary,
)
from src.config import DATA_DIR, REPORTS_DIR, ensure_dirs
from src.data.storage import load_latest_universe
from src.strategy.filters import _stock_close_wide, main_strategy_eligible

N_HOLD = 20
BUFFER = 2.0
COST_BPS = 10.0
RECENT_START = pd.Timestamp("2025-01-01")
CONTEXT_START = pd.Timestamp("2023-01-01")
FEATURES = [
    "bond_price",
    "premium_pct",
    "conv_value_em",
    "price_to_floor",
    "double_low",
    "stock_price",
]


def _panel_features(index: pd.Index, columns: pd.Index) -> dict[str, pd.DataFrame]:
    panel = pd.read_csv(
        DATA_DIR / "daily" / "double_low_panel.csv",
        dtype={"bond_code": str},
        parse_dates=["date"],
    )

    def wide(value: str) -> pd.DataFrame:
        return (panel.pivot_table(index="date", columns="bond_code", values=value)
                .reindex(index=index, columns=columns))

    price = wide("bond_price")
    floor = wide("bond_floor").where(lambda value: value > 0)
    return {
        "bond_price": price,
        "premium_pct": wide("premium_pct"),
        "conv_value_em": wide("conv_value_em"),
        "price_to_floor": price / floor,
        "double_low": wide("double_low"),
        "stock_price": _stock_close_wide(index, columns),
    }


def _slice_metrics(result: BacktestResult, start: pd.Timestamp | None) -> dict:
    if start is None:
        nav = result.nav
        base_date = None
    else:
        in_period = result.nav.index[result.nav.index >= start]
        prior = result.nav.index[result.nav.index < start]
        if not len(in_period):
            raise ValueError(f"No NAV observations on or after {start.date()}")
        base_date = prior[-1] if len(prior) else None
        first = base_date if base_date is not None else in_period[0]
        nav = result.nav[result.nav.index >= first]
    turnover = result.turnover
    if start is not None:
        turnover = turnover[turnover.index >= start]
    metrics = compute_metrics(nav, turnover=turnover)
    if start is not None:
        metrics["analysis_start"] = str(in_period[0].date())
        metrics["base_date"] = str(base_date.date()) if base_date is not None else None
        metrics["by_year_pct"] = {
            year: value for year, value in metrics["by_year_pct"].items()
            if int(year) >= start.year
        }
    return metrics


def _engine_slices(result: BacktestResult) -> dict[str, dict]:
    return {
        "full": _slice_metrics(result, None),
        "from_2023": _slice_metrics(result, CONTEXT_START),
        "from_2025": _slice_metrics(result, RECENT_START),
    }


def _weekly_summaries(weekly: pd.DataFrame) -> dict[str, dict]:
    names = [
        "selected",
        "strict_topn",
        "universe",
        "oracle_topn",
        "strict_core",
        "buffer_only",
        "retained",
        "new_entry",
    ]
    return {
        name: weekly_series_summary(weekly, f"{name}_return")
        for name in names
    }


def _ic_summary(ic: pd.DataFrame) -> dict:
    if ic.empty:
        return {
            "n_weeks": 0,
            "mean": None,
            "median": None,
            "positive_week_pct": None,
        }
    values = ic["rank_ic"].dropna()
    return {
        "n_weeks": int(len(values)),
        "mean": round(float(values.mean()), 4),
        "median": round(float(values.median()), 4),
        "positive_week_pct": round(float((values > 0).mean()) * 100.0, 2),
    }


def _quintile_summary(rows: pd.DataFrame) -> tuple[list[dict], dict[str, dict]]:
    table = factor_quintile_returns(rows, FEATURES)
    records = table.to_dict(orient="records")
    spreads: dict[str, dict] = {}
    for feature in FEATURES:
        group = table[table["feature"] == feature].set_index("quintile")
        low = group.at[1, "mean_weekly_return"] if 1 in group.index else np.nan
        high = group.at[5, "mean_weekly_return"] if 5 in group.index else np.nan
        low_high = low - high if np.isfinite(low) and np.isfinite(high) else np.nan
        spreads[feature] = {
            "q1_low_pct": round(float(low) * 100.0, 4) if np.isfinite(low) else None,
            "q5_high_pct": round(float(high) * 100.0, 4) if np.isfinite(high) else None,
            "low_minus_high_pct": (
                round(float(low_high) * 100.0, 4) if np.isfinite(low_high) else None
            ),
            "stronger_side": (
                "low" if np.isfinite(low_high) and low_high > 0
                else "high" if np.isfinite(low_high) and low_high < 0
                else None
            ),
        }
    return records, spreads


def _window_pack(rows: pd.DataFrame, start: pd.Timestamp) -> dict:
    sample = rows[rows["signal_date"] >= start].copy()
    weekly = weekly_portfolio_returns(sample)
    ic = rank_ic_by_week(sample)
    quintiles, spreads = _quintile_summary(sample)
    feature_coverage = {
        feature: round(float(sample[feature].notna().mean()) * 100.0, 2)
        if len(sample) else None
        for feature in FEATURES
    }
    winner_capture = weekly["winner_capture_rate"].dropna()
    coverage = {
        "signal_start": (
            str(pd.Timestamp(sample["signal_date"].min()).date()) if len(sample) else None
        ),
        "signal_end": (
            str(pd.Timestamp(sample["signal_date"].max()).date()) if len(sample) else None
        ),
        "n_weeks": int(sample["signal_date"].nunique()),
        "candidate_rows": int(len(sample)),
        "complete_label_pct": round(float(sample["label_complete"].mean()) * 100.0, 2)
        if len(sample) else None,
        "mean_candidates_per_week": round(
            float(sample.groupby("signal_date").size().mean()), 2,
        ) if len(sample) else None,
        "mean_selected_per_week": round(
            float(sample.groupby("signal_date")["selected"].sum().mean()), 2,
        ) if len(sample) else None,
        "weeks_with_stuck_holdings": int(
            sample.loc[sample["stuck_holdings_count"] > 0, "signal_date"].nunique()
        ) if len(sample) else 0,
        "mean_winner_capture_pct": round(float(winner_capture.mean()) * 100.0, 2)
        if len(winner_capture) else None,
        "feature_coverage_pct": feature_coverage,
    }
    return {
        "coverage": coverage,
        "weekly_summaries": _weekly_summaries(weekly),
        "rank_ic": _ic_summary(ic),
        "cohorts": cohort_summary(sample, FEATURES),
        "quintiles": quintiles,
        "quintile_spreads": spreads,
        "weekly": weekly.reset_index().to_dict(orient="records"),
    }


def _name_map() -> dict[str, str]:
    universe = load_latest_universe()
    name_col = "bond_name" if "bond_name" in universe else "债券简称"
    if name_col not in universe:
        return {}
    return dict(zip(
        universe["bond_code"].astype(str).str.zfill(6),
        universe[name_col].fillna("").astype(str),
    ))


def run() -> dict:
    ensure_dirs()
    score, open_wide, close_wide = aligned_wides()
    score.columns = score.columns.astype(str)
    open_wide.columns = open_wide.columns.astype(str)
    close_wide.columns = close_wide.columns.astype(str)
    eligible = main_strategy_eligible(score)

    print("[recent_attribution] formal x2 and strict x1 engine runs...")
    formal = run_backtest(
        score,
        open_wide,
        close_wide,
        n_hold=N_HOLD,
        freq="W",
        cost_bps=COST_BPS,
        eligible_wide=eligible,
        buffer_mult=BUFFER,
    )
    strict = run_backtest(
        score,
        open_wide,
        close_wide,
        n_hold=N_HOLD,
        freq="W",
        cost_bps=COST_BPS,
        eligible_wide=eligible,
        buffer_mult=1.0,
    )

    print("[recent_attribution] complete weekly opportunity labels...")
    windows = complete_signal_windows(close_wide.index, freq="W")
    features = _panel_features(close_wide.index, close_wide.columns)
    rows = build_opportunity_rows(
        score,
        open_wide,
        close_wide,
        eligible,
        windows,
        features=features,
        n_hold=N_HOLD,
        buffer_mult=BUFFER,
    )
    names = _name_map()
    recent = rows[rows["signal_date"] >= RECENT_START]

    result = {
        "run_date": dt.date.today().isoformat(),
        "protocol": {
            "formal_strategy": "baseline_buffer",
            "n_hold": N_HOLD,
            "frequency": "W",
            "buffer_mult": BUFFER,
            "formal_cost_bps_one_way": COST_BPS,
            "primary_start": str(RECENT_START.date()),
            "context_start": str(CONTEXT_START.date()),
            "opportunity_label": "next execution open to following execution open",
            "interpretation": "post-hoc mechanism evidence, not fresh OOS",
        },
        "engine": {
            "formal_x2": _engine_slices(formal),
            "strict_x1": _engine_slices(strict),
        },
        "opportunity": {
            "from_2023": _window_pack(rows, CONTEXT_START),
            "from_2025": _window_pack(rows, RECENT_START),
        },
        "recent_top_missed_winners": top_occurrences(
            recent, "missed_winner", names=names, limit=15,
        ),
        "recent_top_held_losers": top_occurrences(
            recent, "held_loser", names=names, limit=15,
        ),
        "limitations": [
            "The formal engine result is net of the stated cost; opportunity cohorts are gross diagnostics.",
            "Current rating, current industry and incomplete historical corporate-action snapshots are excluded.",
            "The final incomplete weekly holding window is excluded rather than filled with zero.",
            "This period was selected after seeing recent weakness, so all findings are hypothesis-generating.",
        ],
    }
    _write_outputs(result, rows)
    return result


def _metric_cell(metrics: dict) -> str:
    return (
        f"{metrics.get('cagr_pct')}% / {metrics.get('max_drawdown_pct')}% / "
        f"{metrics.get('sharpe')} / {metrics.get('annual_turnover_pct')}%"
    )


def _fmt(value, digits: int = 2) -> str:
    if value is None or not np.isfinite(value):
        return "-"
    return f"{float(value):.{digits}f}"


def _report(result: dict) -> str:
    lines = [
        "# 双低主策略近期表现归因",
        "",
        f"> 运行日期：{result['run_date']}。这是事后机制诊断，不是新的样本外证明；"
        "正式引擎结果为含成本净值，逐周机会集为不含成本的事后标签，两者不能混为一条回测曲线。",
        "",
        "## 1. 正式引擎对照",
        "",
        "统一口径：N=20、周度、主策略资格池、信号日收盘、下一交易日开盘、单边10bp。"
        "严格前20只用于诊断2倍缓冲带，不做参数扫描。",
        "",
        "| 策略 | 全历史 CAGR/回撤/夏普/换手 | 2023+ | 2025+ |",
        "| --- | ---: | ---: | ---: |",
    ]
    for key, label in (("formal_x2", "正式2倍缓冲"), ("strict_x1", "严格前20")):
        slices = result["engine"][key]
        lines.append(
            f"| {label} | {_metric_cell(slices['full'])} | "
            f"{_metric_cell(slices['from_2023'])} | {_metric_cell(slices['from_2025'])} |"
        )

    for window_key, title in (("from_2025", "2025+主要诊断期"), ("from_2023", "2023+辅助背景期")):
        pack = result["opportunity"][window_key]
        coverage = pack["coverage"]
        lines.extend([
            "",
            f"## {title}",
            "",
            f"完整周数 {coverage['n_weeks']}，信号期 {coverage['signal_start']} 至 "
            f"{coverage['signal_end']}；候选标签完整率 {coverage['complete_label_pct']}%，"
            f"平均每周候选 {coverage['mean_candidates_per_week']} 只，"
            f"正式名单平均 {coverage['mean_selected_per_week']} 只。",
            "",
            "| 逐周毛收益诊断 | 周数 | 年化复合 | 周均 | 周频夏普 | 正收益周 |",
            "| --- | ---: | ---: | ---: | ---: | ---: |",
        ])
        sleeve_labels = (
            ("selected", "2倍缓冲名单"),
            ("strict_topn", "严格前20"),
            ("strict_core", "名单中的严格核心"),
            ("buffer_only", "仅因缓冲保留"),
            ("universe", "全部合格候选等权"),
            ("oracle_topn", "事后最好20只（不可交易上限）"),
        )
        for sleeve, label in sleeve_labels:
            row = pack["weekly_summaries"][sleeve]
            lines.append(
                f"| {label} | {row['n_weeks']} | {_fmt(row['annualized_return_pct'])}% | "
                f"{_fmt(row['weekly_mean_pct'], 4)}% | {_fmt(row['weekly_sharpe'], 3)} | "
                f"{_fmt(row['positive_week_pct'])}% |"
            )
        ic = pack["rank_ic"]
        lines.extend([
            "",
            f"双低分逐周 rank IC：均值 {_fmt(ic['mean'], 4)}，中位数 "
            f"{_fmt(ic['median'], 4)}，正IC周占 {_fmt(ic['positive_week_pct'])}%（{ic['n_weeks']}周）。"
            f"事后赢家捕获率均值为 {_fmt(coverage['mean_winner_capture_pct'])}%。",
            "",
            "### 缓冲与换仓队列",
            "",
            "| 队列 | 出现次数 | 周数 | 周均后续收益 |",
            "| --- | ---: | ---: | ---: |",
        ])
        for cohort, label in (
            ("strict_core", "严格核心且入选"),
            ("buffer_only", "仅因缓冲保留"),
            ("retained", "旧仓保留"),
            ("new_entry", "本周新进"),
            ("missed_winner", "漏买事后赢家"),
            ("held_loser", "持有事后输家"),
        ):
            row = pack["cohorts"][cohort]
            lines.append(
                f"| {label} | {row['occurrences']} | {row['n_weeks']} | "
                f"{_fmt(row['mean_weekly_return_pct'], 4)}% |"
            )
        lines.extend([
            "",
            "### 信号日特征五分位",
            "",
            "Q1是特征最低20%，Q5是最高20%；表中是逐周先等权、再跨周等权的毛收益。",
            "",
            "| 特征 | Q1低值 | Q5高值 | 低减高 | 表现较强一侧 |",
            "| --- | ---: | ---: | ---: | :---: |",
        ])
        for feature in FEATURES:
            row = pack["quintile_spreads"][feature]
            side = {"low": "低", "high": "高"}.get(row["stronger_side"], "-")
            lines.append(
                f"| {feature} | {_fmt(row['q1_low_pct'], 4)}% | "
                f"{_fmt(row['q5_high_pct'], 4)}% | "
                f"{_fmt(row['low_minus_high_pct'], 4)}% | {side} |"
            )

    lines.extend([
        "",
        "## 代表性个券（2025+）",
        "",
        "这些名单由事后收益标签定义，只用于排查机制，不能直接回填成选券规则。",
        "",
        "### 最常漏买的事后赢家",
        "",
        "| 代码 | 名称 | 次数 | 周均后续收益 |",
        "| --- | --- | ---: | ---: |",
    ])
    for row in result["recent_top_missed_winners"]:
        lines.append(
            f"| {row['bond_code']} | {row['bond_name']} | {row['occurrences']} | "
            f"{row['mean_forward_return_pct']}% |"
        )
    lines.extend([
        "",
        "### 最常持有的事后输家",
        "",
        "| 代码 | 名称 | 次数 | 周均后续收益 |",
        "| --- | --- | ---: | ---: |",
    ])
    for row in result["recent_top_held_losers"]:
        lines.append(
            f"| {row['bond_code']} | {row['bond_name']} | {row['occurrences']} | "
            f"{row['mean_forward_return_pct']}% |"
        )
    lines.extend([
        "",
        "## 诚实边界",
        "",
        "- 近期区间是在看见策略变弱后选定，任何显著特征都只是下一项假设的来源。",
        "- 当前评级、当前行业和不完整的历史强赎/回售/违约快照没有倒灌进历史解释。",
        "- 逐周机会集不含交易成本、份额漂移、整手、现金和未成交，不能代替正式净值。",
        "- 最后一个尚未走完整个持有期的周窗口被剔除，没有补零，也没有猜未来价格。",
        "",
    ])
    return "\n".join(lines)


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, (pd.Timestamp, dt.date, dt.datetime)):
        return value.isoformat()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    return value


def _write_outputs(result: dict, rows: pd.DataFrame) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = result["run_date"]
    markdown = REPORTS_DIR / f"recent_attribution_{stamp}.md"
    payload = REPORTS_DIR / f"recent_attribution_{stamp}.json"
    markdown.write_text(_report(result), encoding="utf-8")
    payload.write_text(
        json.dumps(_json_safe(result), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    rows.to_csv(REPORTS_DIR / f"recent_attribution_opportunities_{stamp}.csv", index=False)
    recent = rows[rows["signal_date"] >= RECENT_START]
    recent.loc[recent["missed_winner"]].to_csv(
        REPORTS_DIR / f"recent_attribution_missed_winners_{stamp}.csv", index=False,
    )
    recent.loc[recent["held_loser"]].to_csv(
        REPORTS_DIR / f"recent_attribution_held_losers_{stamp}.csv", index=False,
    )
    print(
        f"[recent_attribution] wrote {Path(markdown).name}, {Path(payload).name} "
        "and audit CSVs"
    )


if __name__ == "__main__":
    run()
