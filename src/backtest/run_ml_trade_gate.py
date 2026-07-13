"""Historically calibrated dynamic trade gate for the ML double-low reranker.

This is a retrospective sequential simulation proposed after the original
2023+ result was observed.  It is time-causal but not a fresh independent OOS
test.  It never changes the production strategy, paper account, or dashboard.

Run:
    py -3.14 -B -m src.backtest.run_ml_trade_gate
"""
from __future__ import annotations

import json
from datetime import date

import numpy as np
import pandas as pd

from src.backtest.metrics import compute_metrics
from src.backtest.run_ml_reranker import (
    COSTS_BPS,
    ML_WEIGHT,
    N_HOLD,
    OOS_START_YEAR,
    _builtin,
    _predict,
    load_dataset,
    validation_results,
    walk_forward_predict,
)
from src.backtest.runner import run_cb_backtest
from src.config import REPORTS_DIR
from src.strategy.ml_reranker import scores_from_predictions, signal_scores_to_weights
from src.strategy.ml_trade_gate import (
    gated_target_weights,
    prediction_wide,
    swap_edge_statistics,
)


LOCKED_MODEL = "ridge"
THRESHOLD_GRID = (0.00, 0.05, 0.10, 0.15, 0.20, 0.25, 0.30)
CALIBRATION_ROUND_TRIP_BPS = 40.0
MIN_CALIBRATION_WEEKS = 26
MIN_CALIBRATION_SWAPS = 40
FALLBACK_BUFFER_MULT = 2.0


def _passes(stats: dict) -> bool:
    return bool(
        stats["n_weeks"] >= MIN_CALIBRATION_WEEKS
        and stats["n_swaps"] >= MIN_CALIBRATION_SWAPS
        and stats["mean_net_edge_bp"] is not None
        and stats["mean_net_edge_bp"] > 0
        and stats["lower_90_bp"] is not None
        and stats["lower_90_bp"] >= 0
    )


def select_conservative_threshold(rows: list[dict]) -> float | None:
    """Apply a one-standard-error rule and prefer the higher, quieter gate."""
    viable = [row for row in rows if row["passes"]]
    if not viable:
        return None
    best = max(viable, key=lambda row: row["mean_net_edge_bp"])
    tolerance = best["standard_error_bp"] or 0.0
    near_best = [
        row for row in viable
        if row["mean_net_edge_bp"] >= best["mean_net_edge_bp"] - tolerance
    ]
    return float(max(near_best, key=lambda row: row["threshold"])["threshold"])


def calibrate_thresholds(
    prediction_rows: pd.DataFrame,
    mixed_scores: pd.DataFrame,
    prediction_scores: pd.DataFrame,
    prediction_years: list[int],
) -> tuple[dict[int, float | None], dict[str, list[dict]]]:
    """Choose each year's gate using only labels completed before that year."""
    selected: dict[int, float | None] = {}
    audit: dict[str, list[dict]] = {}
    for year in prediction_years:
        cutoff = pd.Timestamp(f"{year}-01-01")
        cal_dates = mixed_scores.index[mixed_scores.index < cutoff]
        year_rows = []
        for threshold in THRESHOLD_GRID:
            _, events = gated_target_weights(
                mixed_scores.loc[cal_dates],
                prediction_scores.loc[cal_dates],
                cal_dates,
                threshold,
                n_hold=N_HOLD,
                fallback_buffer_mult=FALLBACK_BUFFER_MULT,
            )
            stats = swap_edge_statistics(
                events,
                prediction_rows,
                cutoff=cutoff,
                round_trip_cost_bps=CALIBRATION_ROUND_TRIP_BPS,
            )
            row = {"threshold": threshold, **stats}
            row["passes"] = _passes(row)
            year_rows.append(row)
        selected[year] = select_conservative_threshold(year_rows)
        audit[str(year)] = year_rows
    return selected, audit


def _backtest(
    raw,
    open_w,
    close_w,
    eligible,
    weights,
    cost,
):
    return run_cb_backtest(
        raw,
        open_w,
        close_w,
        n_hold=N_HOLD,
        freq="W",
        cost_bps=cost,
        start=f"{OOS_START_YEAR}-01-01",
        eligible_wide=eligible,
        target_weight_wide=weights,
    )


def _paper_gate(metrics: dict, dynamic_events: pd.DataFrame) -> dict:
    base20 = metrics["20bp"]["matched_double_low_x2"]
    dyn20 = metrics["20bp"]["dynamic_gate"]
    base50 = metrics["50bp"]["matched_double_low_x2"]
    dyn50 = metrics["50bp"]["dynamic_gate"]
    active_years = {
        year: round(
            float(dyn20["by_year_pct"].get(year, 0.0)
                  - base20["by_year_pct"].get(year, 0.0)), 2,
        )
        for year in ("2023", "2024", "2025")
    }
    voluntary = dynamic_events[dynamic_events["event"].eq("VOLUNTARY_SWAP")]
    gates = {
        "20bp_cagr_active_positive": dyn20["cagr_pct"] > base20["cagr_pct"],
        "20bp_sharpe_improves_0_10": dyn20["sharpe"] - base20["sharpe"] >= 0.10,
        "20bp_drawdown_not_worse_1pp": (
            dyn20["max_drawdown_pct"] - base20["max_drawdown_pct"] >= -1.0
        ),
        "20bp_turnover_not_higher": (
            dyn20["annual_turnover_pct"] <= base20["annual_turnover_pct"]
        ),
        "50bp_cagr_active_nonnegative": dyn50["cagr_pct"] >= base50["cagr_pct"],
        "two_complete_years_active_positive": sum(v > 0 for v in active_years.values()) >= 2,
        "at_least_50_voluntary_swaps": len(voluntary) >= 50,
    }
    return {
        "decision": ("PRIVATE_SHADOW_CANDIDATE" if all(gates.values())
                     else "REJECT_KEEP_RESEARCH"),
        "gates": gates,
        "active_by_complete_year_pp": active_years,
        "n_voluntary_swaps": int(len(voluntary)),
    }


def _render(payload: dict) -> str:
    lines = [
        "# ML 双低动态换仓闸门研究",
        "",
        f"生成日期：{payload['generated_on']}。本实验是回溯式顺序模拟：每个预测年只用此前已完成标签，"
        "时序上无泄漏，但研究方向是在看过原始2023+结果后提出，因此不是新的独立样本外。",
        "",
        "## 规则",
        "",
        "- 混合分数决定严格前20挑战者，ML当周预测分位差决定是否接受一买一卖。",
        "- 主资格池/双低前60之外的旧仓强制退出，不受闸门阻止。",
        "- 每年年初用此前样本外预测形成的真实换仓差，扣40bp往返成本后校准阈值。",
        "- 需要至少26个有效换仓周、40笔换仓、均值为正且单侧90%下界不小于0。",
        "- 多档接近时按一标准误规则选择阈值更高、换手更少的一档；无人通过则全年退回ML x2缓冲。",
        "",
        "## 年度阈值",
        "",
        "| 预测年 | 选中阈值 | 处理 |",
        "| --- | ---: | --- |",
    ]
    for year, threshold in payload["selected_thresholds"].items():
        label = "x2静态回退" if threshold is None else f"预测分位差 >= {threshold:.2f}"
        shown = "NA" if threshold is None else f"{threshold:.2f}"
        lines.append(f"| {year} | {shown} | {label} |")
    lines += ["", "## 统一研究回测", ""]
    for cost in ("10bp", "20bp", "50bp"):
        lines += [
            f"### {cost}", "",
            "| 组合 | CAGR | 最大回撤 | 夏普 | 年化换手 |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        for key, label in (
            ("matched_double_low_x2", "2023+同构双低x2"),
            ("canonical_main_2023plus", "2023+原生主策略参考"),
            ("ml_no_buffer", "ML无缓冲"),
            ("ml_x2", "ML x2"),
            ("dynamic_gate", "ML动态闸门"),
        ):
            metric = payload["backtest"][cost][key]
            lines.append(
                f"| {label} | {metric['cagr_pct']}% | {metric['max_drawdown_pct']}% | "
                f"{metric['sharpe']} | {metric['annual_turnover_pct']}% |"
            )
        lines.append("")
    verdict = payload["paper_gate"]
    lines += [
        "## 判定",
        "",
        f"结论：**{verdict['decision']}**。",
        "",
    ]
    for name, passed in verdict["gates"].items():
        lines.append(f"- {'通过' if passed else '未通过'}：`{name}`")
    lines += [
        "",
        "即使全部门槛通过，也只能建立私人影子前瞻观察，不能进入老板仪表盘或替换主策略。"
        "只有冻结代码后新产生的周度数据才是新的独立证据。",
        "",
        "## 可复现入口",
        "",
        "```text",
        "py -3.14 -B -m src.backtest.run_ml_trade_gate",
        "```",
    ]
    return "\n".join(lines) + "\n"


def run() -> dict:
    dataset, raw, open_w, close_w, eligible = load_dataset()
    _, validation_selected, fitted = validation_results(dataset)
    if validation_selected != LOCKED_MODEL:
        raise RuntimeError(
            f"locked model drift: expected {LOCKED_MODEL}, got {validation_selected}"
        )

    signal_year = pd.to_datetime(dataset["signal_date"]).dt.year
    rows_2022 = _predict(fitted[LOCKED_MODEL], dataset[signal_year.eq(2022)].copy())
    rows_oos, walk_audit = walk_forward_predict(dataset, LOCKED_MODEL)
    all_rows = pd.concat([rows_2022, rows_oos], ignore_index=True)
    base_all, mixed_all = scores_from_predictions(
        all_rows, raw.columns, ml_weight=ML_WEIGHT,
    )
    pred_all = prediction_wide(all_rows, raw.columns)

    years = sorted(
        int(y) for y in pd.to_datetime(rows_oos["signal_date"]).dt.year.unique()
    )
    thresholds, calibration_audit = calibrate_thresholds(
        all_rows, mixed_all, pred_all, years,
    )

    oos_dates = mixed_all.index[mixed_all.index.year >= OOS_START_YEAR]
    mixed_oos = mixed_all.loc[oos_dates]
    pred_oos = pred_all.loc[oos_dates]
    dynamic_weights, dynamic_events = gated_target_weights(
        mixed_oos,
        pred_oos,
        raw.index,
        thresholds,
        n_hold=N_HOLD,
        fallback_buffer_mult=FALLBACK_BUFFER_MULT,
    )
    base_x2 = signal_scores_to_weights(
        base_all.loc[oos_dates], raw.index, n_hold=N_HOLD, buffer_mult=2.0,
    )
    ml_x1 = signal_scores_to_weights(
        mixed_oos, raw.index, n_hold=N_HOLD, buffer_mult=1.0,
    )
    ml_x2 = signal_scores_to_weights(
        mixed_oos, raw.index, n_hold=N_HOLD, buffer_mult=2.0,
    )

    metrics = {}
    for cost in COSTS_BPS:
        key = f"{int(cost)}bp"
        results = {
            "matched_double_low_x2": _backtest(
                raw, open_w, close_w, eligible, base_x2, cost,
            ),
            "canonical_main_2023plus": run_cb_backtest(
                raw,
                open_w,
                close_w,
                n_hold=N_HOLD,
                freq="W",
                cost_bps=cost,
                start=f"{OOS_START_YEAR}-01-01",
                eligible_wide=eligible,
                buffer_mult=2.0,
            ),
            "ml_no_buffer": _backtest(raw, open_w, close_w, eligible, ml_x1, cost),
            "ml_x2": _backtest(raw, open_w, close_w, eligible, ml_x2, cost),
            "dynamic_gate": _backtest(raw, open_w, close_w, eligible, dynamic_weights, cost),
        }
        metrics[key] = {
            name: compute_metrics(result.nav, result.turnover)
            for name, result in results.items()
        }

    payload = {
        "generated_on": str(date.today()),
        "research_status": "POST_HOC_SEQUENTIAL_SIMULATION",
        "config": {
            "locked_model": LOCKED_MODEL,
            "threshold_grid": list(THRESHOLD_GRID),
            "calibration_round_trip_bps": CALIBRATION_ROUND_TRIP_BPS,
            "min_calibration_weeks": MIN_CALIBRATION_WEEKS,
            "min_calibration_swaps": MIN_CALIBRATION_SWAPS,
            "fallback_buffer_mult": FALLBACK_BUFFER_MULT,
            "costs_bps": list(COSTS_BPS),
        },
        "selected_thresholds": {str(k): v for k, v in thresholds.items()},
        "calibration_audit": calibration_audit,
        "walk_forward_audit": walk_audit,
        "dynamic_event_counts": (
            dynamic_events["event"].value_counts().to_dict()
            if not dynamic_events.empty else {}
        ),
        "backtest": metrics,
    }
    payload["paper_gate"] = _paper_gate(metrics, dynamic_events)
    payload = _builtin(payload)

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = str(date.today())
    json_path = REPORTS_DIR / f"ml_trade_gate_{stamp}.json"
    md_path = REPORTS_DIR / f"ml_trade_gate_{stamp}.md"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(_render(payload), encoding="utf-8")
    print(f"[ml_gate] thresholds={payload['selected_thresholds']}")
    print(f"[ml_gate] decision={payload['paper_gate']['decision']}")
    print(f"[ml_gate] report={md_path}")
    return payload


if __name__ == "__main__":
    run()
