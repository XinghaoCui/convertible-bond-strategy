"""Evaluate the frozen hard-value residual proxy against the main strategy.

Run from the repository root::

    py -3.14 -B -m src.backtest.run_hard_value_residual

The experiment is retrospective and was motivated by the 2025+ attribution.
Its output is research evidence only; it never updates the dashboard or paper
strategy configuration.
"""
from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pandas as pd

from src.backtest.engine import BacktestResult, run_backtest
from src.backtest.loader import aligned_wides
from src.backtest.metrics import compute_metrics
from src.backtest.recent_attribution import (
    build_opportunity_rows,
    complete_signal_windows,
    factor_quintile_returns,
)
from src.config import DATA_DIR, REPORTS_DIR, ensure_dirs
from src.strategy.filters import main_strategy_eligible
from src.strategy.hard_value import FLOOR_HEALTH_RATIO, hard_value_residual_signal
from src.strategy.signals import deep_value_signal

N_HOLD = 20
BUFFER = 2.0
COSTS = (10.0, 20.0, 50.0)
START_2023 = pd.Timestamp("2023-01-01")
START_2025 = pd.Timestamp("2025-01-01")
END_2024 = pd.Timestamp("2024-12-31")


def _panel_wide(field: str, index: pd.Index, columns: pd.Index) -> pd.DataFrame:
    panel = pd.read_csv(
        DATA_DIR / "daily" / "double_low_panel.csv",
        dtype={"bond_code": str},
        parse_dates=["date"],
    )
    return (panel.pivot_table(index="date", columns="bond_code", values=field)
            .reindex(index=index, columns=columns))


def _slice_metrics(
    result: BacktestResult,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
) -> dict:
    full = result.nav
    inside = full.index
    if start is not None:
        inside = inside[inside >= start]
    if end is not None:
        inside = inside[inside <= end]
    if not len(inside):
        raise ValueError("Requested NAV slice is empty")
    base_date = None
    first = inside[0]
    if start is not None:
        prior = full.index[full.index < start]
        if len(prior):
            base_date = prior[-1]
            first = base_date
    nav = full[(full.index >= first) & ((full.index <= end) if end is not None else True)]
    turnover = result.turnover
    if start is not None:
        turnover = turnover[turnover.index >= start]
    if end is not None:
        turnover = turnover[turnover.index <= end]
    metrics = compute_metrics(nav, turnover=turnover)
    metrics["analysis_start"] = str(inside[0].date())
    metrics["analysis_end"] = str(inside[-1].date())
    metrics["base_date"] = str(base_date.date()) if base_date is not None else None
    lower_year = start.year if start is not None else int(inside[0].year)
    upper_year = end.year if end is not None else int(inside[-1].year)
    metrics["by_year_pct"] = {
        year: value for year, value in metrics["by_year_pct"].items()
        if lower_year <= int(year) <= upper_year
    }
    return metrics


def _segments(result: BacktestResult) -> dict[str, dict]:
    return {
        "full": _slice_metrics(result),
        "pre_2023": _slice_metrics(result, end=pd.Timestamp("2022-12-30")),
        "years_2023_2024": _slice_metrics(result, START_2023, END_2024),
        "from_2023": _slice_metrics(result, START_2023),
        "from_2025": _slice_metrics(result, START_2025),
    }


def _run(
    score: pd.DataFrame,
    open_wide: pd.DataFrame,
    close_wide: pd.DataFrame,
    eligible: pd.DataFrame,
    cost: float,
) -> BacktestResult:
    return run_backtest(
        score,
        open_wide,
        close_wide,
        n_hold=N_HOLD,
        freq="W",
        cost_bps=cost,
        eligible_wide=eligible,
        buffer_mult=BUFFER,
    )


def _weekly_returns(nav: pd.Series, start: pd.Timestamp) -> pd.Series:
    series = nav[nav.index >= start].resample("W-FRI").last().pct_change().dropna()
    return series


def _weekly_corr(left: pd.Series, right: pd.Series, start: pd.Timestamp) -> float | None:
    frame = pd.concat(
        [_weekly_returns(left, start), _weekly_returns(right, start)], axis=1,
    ).dropna()
    if len(frame) < 3:
        return None
    return round(float(frame.iloc[:, 0].corr(frame.iloc[:, 1])), 4)


def _selected_sets(
    score: pd.DataFrame,
    open_wide: pd.DataFrame,
    close_wide: pd.DataFrame,
    eligible: pd.DataFrame,
    windows: pd.DataFrame,
) -> dict[pd.Timestamp, set[str]]:
    rows = build_opportunity_rows(
        score,
        open_wide,
        close_wide,
        eligible,
        windows,
        n_hold=N_HOLD,
        buffer_mult=BUFFER,
    )
    selected = rows.loc[rows["selected"]]
    return {
        pd.Timestamp(day): set(group["bond_code"].astype(str))
        for day, group in selected.groupby("signal_date")
    }


def _mean_overlap(
    left: dict[pd.Timestamp, set[str]],
    right: dict[pd.Timestamp, set[str]],
    start: pd.Timestamp,
) -> dict:
    days = sorted(day for day in set(left) & set(right) if day >= start)
    values = [len(left[day] & right[day]) / N_HOLD for day in days]
    return {
        "n_weeks": int(len(values)),
        "mean_pct": round(float(np.mean(values)) * 100.0, 2) if values else None,
        "median_pct": round(float(np.median(values)) * 100.0, 2) if values else None,
    }


def _quintiles(
    base_score: pd.DataFrame,
    residual: pd.DataFrame,
    open_wide: pd.DataFrame,
    close_wide: pd.DataFrame,
    base_eligible: pd.DataFrame,
    windows: pd.DataFrame,
    start: pd.Timestamp,
) -> list[dict]:
    rows = build_opportunity_rows(
        base_score,
        open_wide,
        close_wide,
        base_eligible,
        windows,
        features={"hard_value_score": residual},
        n_hold=N_HOLD,
        buffer_mult=BUFFER,
    )
    rows = rows[rows["signal_date"] >= start]
    table = factor_quintile_returns(rows, ["hard_value_score"])
    return table.to_dict(orient="records")


def _active_year_concentration(
    alternative: BacktestResult,
    baseline: BacktestResult,
    start: pd.Timestamp,
) -> dict:
    active = (
        alternative.nav.pct_change().sub(baseline.nav.pct_change())
        .loc[lambda value: value.index >= start]
        .dropna()
    )
    by_year = active.groupby(active.index.year).sum() * 100.0
    positive = by_year[by_year > 0]
    if positive.empty:
        share = None
        largest_year = None
    else:
        largest_year = int(positive.idxmax())
        share = float(positive.max() / positive.sum()) * 100.0
    return {
        "arithmetic_active_return_by_year_pct": {
            int(year): round(float(value), 3) for year, value in by_year.items()
        },
        "largest_positive_year": largest_year,
        "largest_positive_year_share_pct": round(share, 2) if share is not None else None,
        "note": "Arithmetic daily active-return diagnostic; not an additive CAGR decomposition.",
    }


def _delta(alternative: dict, baseline: dict) -> dict:
    return {
        "cagr_pp": round(alternative["cagr_pct"] - baseline["cagr_pct"], 2),
        "sharpe": round(alternative["sharpe"] - baseline["sharpe"], 2),
        "max_drawdown_pp": round(
            alternative["max_drawdown_pct"] - baseline["max_drawdown_pct"], 2,
        ),
        "annual_turnover_ratio": round(
            alternative["annual_turnover_pct"] / baseline["annual_turnover_pct"], 3,
        ),
    }


def _evaluate_gate(
    baseline: dict[float, dict],
    alternative: dict[float, dict],
    concentration: dict,
    correlations: dict,
    overlaps: dict,
    floor_guard_violations: int,
) -> dict:
    delta20 = _delta(
        alternative[20.0]["from_2023"], baseline[20.0]["from_2023"],
    )
    delta50 = _delta(
        alternative[50.0]["from_2023"], baseline[50.0]["from_2023"],
    )
    recent_alt = alternative[20.0]["from_2025"]
    recent_base = baseline[20.0]["from_2025"]
    checks = {
        "cagr_20bp_2023_plus": delta20["cagr_pp"] >= 1.0,
        "sharpe_20bp_2023_plus": delta20["sharpe"] >= 0.10,
        "drawdown_20bp_2023_plus": delta20["max_drawdown_pp"] >= -1.0,
        "turnover_20bp_2023_plus": delta20["annual_turnover_ratio"] <= 1.10,
        "cagr_50bp_2023_plus": delta50["cagr_pp"] >= 0.0,
        "recent_cagr_and_sharpe": (
            recent_alt["cagr_pct"] > recent_base["cagr_pct"]
            and recent_alt["sharpe"] > recent_base["sharpe"]
        ),
        "single_year_concentration": (
            concentration["largest_positive_year_share_pct"] is not None
            and concentration["largest_positive_year_share_pct"] <= 60.0
        ),
        "floor_health_guard": floor_guard_violations == 0,
    }
    nonredundancy = {
        "weekly_corr_vs_main": (
            correlations["hard_value_vs_main_2023_plus"] is not None
            and correlations["hard_value_vs_main_2023_plus"] <= 0.80
        ),
        "weekly_corr_vs_deep_value": (
            correlations["hard_value_vs_deep_value_2023_plus"] is not None
            and correlations["hard_value_vs_deep_value_2023_plus"] <= 0.80
        ),
        "weekly_corr_vs_debt_floor": (
            correlations["hard_value_vs_debt_floor_2023_plus"] is not None
            and correlations["hard_value_vs_debt_floor_2023_plus"] <= 0.80
        ),
        "overlap_vs_main": overlaps["hard_value_vs_main_2023_plus"]["mean_pct"] <= 70.0,
        "overlap_vs_deep_value": (
            overlaps["hard_value_vs_deep_value_2023_plus"]["mean_pct"] <= 70.0
        ),
    }
    return {
        "economic_checks": checks,
        "economic_pass": all(checks.values()),
        "nonredundancy_checks": nonredundancy,
        "nonredundancy_pass": all(nonredundancy.values()),
        "overall_pass": all(checks.values()) and all(nonredundancy.values()),
        "delta_20bp_2023_plus": delta20,
        "delta_50bp_2023_plus": delta50,
    }


def run() -> dict:
    ensure_dirs()
    raw, open_wide, close_wide = aligned_wides()
    raw.columns = raw.columns.astype(str)
    open_wide.columns = open_wide.columns.astype(str)
    close_wide.columns = close_wide.columns.astype(str)
    base_eligible = main_strategy_eligible(raw)
    residual = hard_value_residual_signal(raw.index, raw.columns)
    residual_eligible = base_eligible & residual.notna()

    price = _panel_wide("bond_price", raw.index, raw.columns)
    floor = _panel_wide("bond_floor", raw.index, raw.columns).where(lambda value: value > 0)
    debt_floor = price / floor
    debt_floor_eligible = base_eligible & debt_floor.notna()
    deep_value = deep_value_signal(raw.index, raw.columns)
    deep_value_eligible = base_eligible & deep_value.notna()

    baseline_results: dict[float, BacktestResult] = {}
    residual_results: dict[float, BacktestResult] = {}
    print("[hard_value] formal main and residual engine runs at 10/20/50bp...")
    for cost in COSTS:
        baseline_results[cost] = _run(
            raw, open_wide, close_wide, base_eligible, cost,
        )
        residual_results[cost] = _run(
            residual, open_wide, close_wide, residual_eligible, cost,
        )

    print("[hard_value] redundancy controls at 20bp...")
    debt_floor_result = _run(
        debt_floor, open_wide, close_wide, debt_floor_eligible, 20.0,
    )
    deep_value_result = _run(
        deep_value, open_wide, close_wide, deep_value_eligible, 20.0,
    )
    windows = complete_signal_windows(close_wide.index, freq="W")
    main_sets = _selected_sets(raw, open_wide, close_wide, base_eligible, windows)
    residual_sets = _selected_sets(
        residual, open_wide, close_wide, residual_eligible, windows,
    )
    deep_sets = _selected_sets(
        deep_value, open_wide, close_wide, deep_value_eligible, windows,
    )

    baseline_segments = {
        cost: _segments(result) for cost, result in baseline_results.items()
    }
    residual_segments = {
        cost: _segments(result) for cost, result in residual_results.items()
    }
    correlations = {
        "hard_value_vs_main_2023_plus": _weekly_corr(
            residual_results[20.0].nav, baseline_results[20.0].nav, START_2023,
        ),
        "hard_value_vs_deep_value_2023_plus": _weekly_corr(
            residual_results[20.0].nav, deep_value_result.nav, START_2023,
        ),
        "hard_value_vs_debt_floor_2023_plus": _weekly_corr(
            residual_results[20.0].nav, debt_floor_result.nav, START_2023,
        ),
    }
    overlaps = {
        "hard_value_vs_main_2023_plus": _mean_overlap(
            residual_sets, main_sets, START_2023,
        ),
        "hard_value_vs_main_2025_plus": _mean_overlap(
            residual_sets, main_sets, START_2025,
        ),
        "hard_value_vs_deep_value_2023_plus": _mean_overlap(
            residual_sets, deep_sets, START_2023,
        ),
        "hard_value_vs_deep_value_2025_plus": _mean_overlap(
            residual_sets, deep_sets, START_2025,
        ),
    }

    selected_checks = build_opportunity_rows(
        residual,
        open_wide,
        close_wide,
        residual_eligible,
        windows,
        features={"price_to_floor": debt_floor},
        n_hold=N_HOLD,
        buffer_mult=BUFFER,
    )
    selected_checks = selected_checks.loc[selected_checks["selected"]]
    floor_guard_violations = int(
        selected_checks["price_to_floor"].lt(FLOOR_HEALTH_RATIO).sum()
    )
    concentration = _active_year_concentration(
        residual_results[20.0], baseline_results[20.0], START_2023,
    )
    gate = _evaluate_gate(
        baseline_segments,
        residual_segments,
        concentration,
        correlations,
        overlaps,
        floor_guard_violations,
    )
    result = {
        "run_date": dt.date.today().isoformat(),
        "formula": "(bond_price - max(bond_floor, conv_value_em)) / bond_price; lower is better",
        "floor_health_ratio": FLOOR_HEALTH_RATIO,
        "interpretation": "retrospective mechanism study, not fresh OOS",
        "baseline": baseline_segments,
        "hard_value": residual_segments,
        "controls_20bp": {
            "debt_floor": _segments(debt_floor_result),
            "deep_value": _segments(deep_value_result),
        },
        "quintiles": {
            "from_2023": _quintiles(
                raw, residual, open_wide, close_wide, base_eligible, windows, START_2023,
            ),
            "from_2025": _quintiles(
                raw, residual, open_wide, close_wide, base_eligible, windows, START_2025,
            ),
        },
        "correlations": correlations,
        "overlaps": overlaps,
        "floor_guard_violations": floor_guard_violations,
        "active_year_concentration": concentration,
        "gate": gate,
        "limitations": [
            "bond_floor is a supplier proxy, not an independently reconstructed credit-aware floor",
            "historical call, put, reset and default terms are incomplete",
            "2025+ motivated the formula and is not clean OOS",
            "no dashboard or paper strategy is changed by this experiment",
        ],
    }
    _write(result)
    return result


def _metric_cell(metrics: dict) -> str:
    return (
        f"{metrics['cagr_pct']}% / {metrics['max_drawdown_pct']}% / "
        f"{metrics['sharpe']} / {metrics['annual_turnover_pct']}%"
    )


def _fmt(value, digits: int = 2) -> str:
    if value is None or not np.isfinite(value):
        return "-"
    return f"{float(value):.{digits}f}"


def _quintile_values(records: list[dict]) -> list[float | None]:
    lookup = {int(row["quintile"]): row["mean_weekly_return"] for row in records}
    return [lookup.get(index) for index in range(1, 6)]


def _report(result: dict) -> str:
    status = "通过" if result["gate"]["overall_pass"] else "否决"
    lines = [
        "# 硬价值残差回测",
        "",
        f"> 运行日期：{result['run_date']}。历史研究闸门结论：**{status}**。"
        "本实验由近期归因启发，不能称为全新样本外验证，也没有改仪表盘或纸面盘。",
        "",
        "## 冻结定义",
        "",
        "```text",
        "score = (转债价格 - max(供应商债底, 转股价值)) / 转债价格",
        "越低越优；价格/债底 < 0.90 直接无资格。",
        "```",
        "",
        "N=20、周度、2倍缓冲、主策略过滤、信号日收盘、下一交易日开盘。没有权重扫描。",
        "",
        "## 正式引擎结果",
        "",
        "单元格依次为 CAGR / 最大回撤 / 夏普 / 年化换手。",
        "",
        "| 成本 | 策略 | 全历史 | 2023+ | 2025+ |",
        "| ---: | --- | ---: | ---: | ---: |",
    ]
    for cost in COSTS:
        for key, label in (("baseline", "双低主策略"), ("hard_value", "硬价值残差")):
            rows = result[key][cost]
            lines.append(
                f"| {int(cost)}bp | {label} | {_metric_cell(rows['full'])} | "
                f"{_metric_cell(rows['from_2023'])} | {_metric_cell(rows['from_2025'])} |"
            )

    gate = result["gate"]
    lines.extend([
        "",
        "## 预注册闸门",
        "",
        f"20bp、2023+ 相对主策略：CAGR {gate['delta_20bp_2023_plus']['cagr_pp']:+.2f}pp，"
        f"夏普 {gate['delta_20bp_2023_plus']['sharpe']:+.2f}，"
        f"回撤 {gate['delta_20bp_2023_plus']['max_drawdown_pp']:+.2f}pp，"
        f"换手倍数 {gate['delta_20bp_2023_plus']['annual_turnover_ratio']:.3f}。",
        f"50bp、2023+ CAGR 差：{gate['delta_50bp_2023_plus']['cagr_pp']:+.2f}pp。",
        "",
        "| 经济闸门 | 结果 |",
        "| --- | :---: |",
    ])
    check_labels = {
        "cagr_20bp_2023_plus": "20bp、2023+ CAGR至少+1pp",
        "sharpe_20bp_2023_plus": "20bp、2023+ 夏普至少+0.10",
        "drawdown_20bp_2023_plus": "回撤恶化不超过1pp",
        "turnover_20bp_2023_plus": "换手不超过主策略110%",
        "cagr_50bp_2023_plus": "50bp、2023+ CAGR差不为负",
        "recent_cagr_and_sharpe": "2025+ CAGR和夏普均更高",
        "single_year_concentration": "单一年份不超过正主动收益60%",
        "floor_health_guard": "入选券无P/F<0.90",
    }
    for key, label in check_labels.items():
        lines.append(
            f"| {label} | {'通过' if gate['economic_checks'][key] else '失败'} |"
        )

    lines.extend([
        "",
        "## 排序与非冗余",
        "",
        "五分位 Q1 是残差最低、理论上最优的一组；数值为逐周等权毛收益。",
        "",
        "| 区间 | Q1 | Q2 | Q3 | Q4 | Q5 | Q1-Q5 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for key, label in (("from_2023", "2023+"), ("from_2025", "2025+")):
        values = _quintile_values(result["quintiles"][key])
        spread = (
            values[0] - values[-1]
            if values[0] is not None and values[-1] is not None else None
        )
        cells = " | ".join(f"{_fmt(value * 100, 4)}%" if value is not None else "-"
                           for value in values)
        lines.append(f"| {label} | {cells} | {_fmt(spread * 100 if spread is not None else None, 4)}% |")

    lines.extend([
        "",
        "| 非冗余检查（2023+） | 数值 | 门槛 |",
        "| --- | ---: | ---: |",
        f"| 与主策略周收益相关 | {_fmt(result['correlations']['hard_value_vs_main_2023_plus'], 4)} | ≤0.80 |",
        f"| 与deep_value周收益相关 | {_fmt(result['correlations']['hard_value_vs_deep_value_2023_plus'], 4)} | ≤0.80 |",
        f"| 与纯债底腿周收益相关 | {_fmt(result['correlations']['hard_value_vs_debt_floor_2023_plus'], 4)} | ≤0.80 |",
        f"| 与主策略平均持仓重叠 | {_fmt(result['overlaps']['hard_value_vs_main_2023_plus']['mean_pct'])}% | ≤70% |",
        f"| 与deep_value平均持仓重叠 | {_fmt(result['overlaps']['hard_value_vs_deep_value_2023_plus']['mean_pct'])}% | ≤70% |",
        "",
        "## 年份集中度",
        "",
    ])
    concentration = result["active_year_concentration"]
    for year, value in concentration["arithmetic_active_return_by_year_pct"].items():
        lines.append(f"- {year}：相对主策略日主动收益算术和 {value:+.3f}%")
    lines.append(
        f"- 最大正贡献年份：{concentration['largest_positive_year']}，占全部正贡献 "
        f"{_fmt(concentration['largest_positive_year_share_pct'])}%。这不是可加总的CAGR归因。"
    )

    failed = [label for key, label in check_labels.items()
              if not gate["economic_checks"][key]]
    nonredundant_failed = [key for key, passed in gate["nonredundancy_checks"].items()
                           if not passed]
    lines.extend([
        "",
        "## 结论",
        "",
    ])
    if gate["overall_pass"]:
        lines.append(
            "- 历史研究闸门通过，但由于公式由近期结果启发，只进入私人影子观察，不进入仪表盘或正式纸面策略。"
        )
    else:
        lines.append(
            "- **本原型被否决，不接入主策略、仪表盘或纸面盘。**失败经济项："
            + "、".join(failed or ["无"]) + "。"
        )
        if nonredundant_failed:
            lines.append("- 非冗余失败项：" + "、".join(nonredundant_failed) + "。")
        lines.append("- 按预注册纪律停止，不追加权重、波动率或阈值扫描来挽救曲线。")
    lines.extend([
        "- 债底来自供应商历史序列，不是独立信用定价；正式强赎、回售、下修和违约条款仍未完整进入本信号。",
        "- 2025+ 已在提出公式前被看过，真正检验只能来自冻结后的新数据。",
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


def _write(result: dict) -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = result["run_date"]
    (REPORTS_DIR / f"hard_value_residual_{stamp}.md").write_text(
        _report(result), encoding="utf-8",
    )
    (REPORTS_DIR / f"hard_value_residual_{stamp}.json").write_text(
        json.dumps(_json_safe(result), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    print(f"[hard_value] wrote hard_value_residual_{stamp}.md/json")


if __name__ == "__main__":
    run()
