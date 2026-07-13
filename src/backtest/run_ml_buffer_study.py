"""ML 双低重排序的事后缓冲机制研究。

本脚本在首轮 2023+ 结果已经可见后才提出，因此所有结果都属于机制诊断，
不能重新标记为干净样本外。它不修改主策略、纸面盘或仪表盘。

运行：
    py -3.14 -B -m src.backtest.run_ml_buffer_study
"""
from __future__ import annotations

import json
from datetime import date

import pandas as pd

from src.backtest.metrics import compute_metrics
from src.backtest.run_ml_reranker import (
    CANDIDATE_POOL,
    COSTS_BPS,
    ML_WEIGHT,
    N_HOLD,
    OOS_START_YEAR,
    _builtin,
    _prediction_diagnostics,
    load_dataset,
    validation_results,
    walk_forward_predict,
)
from src.backtest.runner import run_cb_backtest
from src.config import REPORTS_DIR
from src.strategy.ml_reranker import scores_from_predictions, signal_scores_to_weights


BUFFER_GRID = (1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0)
LOCKED_MODEL = "ridge"


def _key(buffer_mult: float) -> str:
    return f"x{buffer_mult:g}"


def _run_target(
    raw: pd.DataFrame,
    open_w: pd.DataFrame,
    close_w: pd.DataFrame,
    eligible: pd.DataFrame,
    weights: pd.DataFrame,
    cost_bps: float,
):
    return run_cb_backtest(
        raw,
        open_w,
        close_w,
        n_hold=N_HOLD,
        freq="W",
        cost_bps=cost_bps,
        start=f"{OOS_START_YEAR}-01-01",
        eligible_wide=eligible,
        target_weight_wide=weights,
    )


def _render(payload: dict) -> str:
    lines = [
        "# ML 双低重排序：固定缓冲带机制补测",
        "",
        f"生成日期：{payload['generated_on']}。这是看到首轮 2023+ 结果后的事后机制研究，"
        "不是新的干净样本外检验，也不改变首轮否决结论。",
        "",
        "## 固定口径",
        "",
        "- 沿用首轮锁定的 Ridge、双低前60、70%双低+30%ML、持有20只和逐年 walk-forward 预测。",
        "- 只改变缓冲带：x1（无缓冲）到 x3（旧仓在前60均可保留）。",
        "- 每一档 ML 都与同一档纯双低目标权重比较；成本统一为10/20/50bp。",
        "- 没有根据本表结果重调模型、特征或30%混合比例。",
        "",
        "## 统一研究回测结果",
        "",
    ]
    for cost in ("10bp", "20bp", "50bp"):
        lines += [
            f"### {cost}",
            "",
            "| 缓冲 | 同构双低CAGR | MLCAGR | 差值 | 同构双低夏普 | ML夏普 | 差值 | ML回撤 | 双低换手 | ML换手 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for buffer in payload["config"]["buffer_grid"]:
            row = payload["sweep"][_key(buffer)][cost]
            base = row["double_low"]
            ml = row["ml"]
            lines.append(
                f"| {_key(buffer)} | {base['cagr_pct']}% | {ml['cagr_pct']}% | "
                f"{ml['cagr_pct'] - base['cagr_pct']:+.2f}pp | {base['sharpe']} | "
                f"{ml['sharpe']} | {ml['sharpe'] - base['sharpe']:+.2f} | "
                f"{ml['max_drawdown_pct']}% | {base['annual_turnover_pct']}% | "
                f"{ml['annual_turnover_pct']}% |"
            )
        lines.append("")

    lines += [
        "## 与原生主策略路径的口径区别",
        "",
        "本表中的同构双低是为公平比较而预生成目标权重，并且只评价2023+；它不是仪表盘"
        "2018年至今的全历史主策略数字。相同2023+窗口、原生持仓路径的参考为：",
        "",
        "| 成本 | 原生双低x2 CAGR | 最大回撤 | 夏普 | 年化换手 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for cost in ("10bp", "20bp", "50bp"):
        native = payload["sweep"]["x2"][cost]["native_double_low_reference"]
        lines.append(
            f"| {cost} | {native['cagr_pct']}% | {native['max_drawdown_pct']}% | "
            f"{native['sharpe']} | {native['annual_turnover_pct']}% |"
        )
    lines += ["", "这些2023+原生参考也不能替代仪表盘全历史数字。", ""]

    lines += [
        "## 标签层与真实引擎的区别",
        "",
        "| 缓冲 | 有效周/目标周 | ML相对双低标签收益 | 单期胜率 | 名单重叠 | ML标签覆盖 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for buffer in payload["config"]["buffer_grid"]:
        diag = payload["sweep"][_key(buffer)]["label_diagnostic"]
        lines.append(
            f"| {_key(buffer)} | {diag['n_dates']}/{diag['n_target_dates']} | "
            f"{diag['blend_minus_base_bp']:+.2f}bp/期 | "
            f"{diag['positive_spread_rate_pct']}% | {diag['mean_membership_overlap_pct']}% | "
            f"{diag['ml_label_coverage_pct']}% |"
        )
    lines += [
        "",
        "## 读法",
        "",
        "只有统一研究回测结果可以用于机制判断：标签层没有模拟逐日价格漂移和比例成本。"
        "研究引擎按下一交易日开盘并处理缺价，但不包含整手、成交量容量、涨跌停排队、"
        "余单重试或券商真实成交。七档均不可视为独立验证，也不能挑一条最好看的曲线上线。",
        "",
        "## 可复现入口",
        "",
        "```text",
        "py -3.14 -B -m src.backtest.run_ml_buffer_study",
        "```",
    ]
    return "\n".join(lines) + "\n"


def run() -> dict:
    dataset, raw, open_w, close_w, eligible = load_dataset()
    _, validation_selected, _ = validation_results(dataset)
    if validation_selected != LOCKED_MODEL:
        raise RuntimeError(
            f"locked model drift: expected {LOCKED_MODEL}, validation now selects "
            f"{validation_selected}"
        )
    selected_rows, walk_audit = walk_forward_predict(dataset, LOCKED_MODEL)
    if selected_rows.empty:
        raise RuntimeError("ML buffer study has no 2023+ predictions")

    base_scores, ml_scores = scores_from_predictions(
        selected_rows, raw.columns, ml_weight=ML_WEIGHT,
    )
    sweep = {}
    for buffer_mult in BUFFER_GRID:
        base_weights = signal_scores_to_weights(
            base_scores, raw.index, n_hold=N_HOLD, buffer_mult=buffer_mult,
        )
        ml_weights = signal_scores_to_weights(
            ml_scores, raw.index, n_hold=N_HOLD, buffer_mult=buffer_mult,
        )
        rows = {}
        for cost in COSTS_BPS:
            base = _run_target(raw, open_w, close_w, eligible, base_weights, cost)
            ml = _run_target(raw, open_w, close_w, eligible, ml_weights, cost)
            native = run_cb_backtest(
                raw,
                open_w,
                close_w,
                n_hold=N_HOLD,
                freq="W",
                cost_bps=cost,
                start=f"{OOS_START_YEAR}-01-01",
                eligible_wide=eligible,
                buffer_mult=buffer_mult,
            )
            rows[f"{int(cost)}bp"] = {
                "double_low": compute_metrics(base.nav, base.turnover),
                "ml": compute_metrics(ml.nav, ml.turnover),
                "native_double_low_reference": compute_metrics(
                    native.nav, native.turnover,
                ),
            }
        rows["label_diagnostic"] = _prediction_diagnostics(
            selected_rows, base_weights, ml_weights,
        )["gross_one_cycle_buffered_targets"]
        sweep[_key(buffer_mult)] = rows

    payload = _builtin({
        "generated_on": str(date.today()),
        "research_status": "POST_HOC_MECHANISM_STUDY",
        "selected_model": LOCKED_MODEL,
        "config": {
            "candidate_pool": CANDIDATE_POOL,
            "oos_start_year": OOS_START_YEAR,
            "n_hold": N_HOLD,
            "ml_weight": ML_WEIGHT,
            "buffer_grid": list(BUFFER_GRID),
            "costs_bps": list(COSTS_BPS),
        },
        "data": {
            "start": str(pd.to_datetime(dataset["signal_date"]).min().date()),
            "end": str(pd.to_datetime(dataset["signal_date"]).max().date()),
            "n_signal_dates": int(dataset["signal_date"].nunique()),
        },
        "walk_forward_audit": walk_audit,
        "sweep": sweep,
    })

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = str(date.today())
    json_path = REPORTS_DIR / f"ml_buffer_study_{stamp}.json"
    md_path = REPORTS_DIR / f"ml_buffer_study_{stamp}.md"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(_render(payload), encoding="utf-8")
    print(f"[ml_buffer] report={md_path}")
    print(f"[ml_buffer] json={json_path}")
    return payload


if __name__ == "__main__":
    run()
