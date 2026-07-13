"""Compare baseline research curve with point-in-time corporate-action exits.

This script is an audit preview.  It does not replace the official dashboard
main curve until the historical event table and PDF body parsing have been
reviewed.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

from src.backtest.benchmark import load_cbond_index
from src.backtest.loader import aligned_wides
from src.backtest.metrics import compute_metrics
from src.backtest.runner import run_cb_backtest
from src.config import REPORTS_DIR, ensure_dirs
from src.data.corporate_actions import apply_permanent_blocks, coverage_summary, load_history
from src.strategy.filters import main_strategy_eligible
from src.strategy.signals import make_score


def _metrics_dict(metrics: dict) -> dict:
    keep = ["cagr_pct", "max_drawdown_pct", "sharpe", "calmar", "annual_turnover_pct"]
    return {key: metrics.get(key) for key in keep}


def _fig_html(baseline: pd.Series, event_nav: pd.Series, benchmark: pd.Series | None) -> str:
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=baseline.index, y=(baseline / baseline.iloc[0]).values,
        name="baseline_buffer 研究口径", mode="lines",
    ))
    fig.add_trace(go.Scatter(
        x=event_nav.index, y=(event_nav / event_nav.iloc[0]).values,
        name="事件感知预览（强赎/到期标题级退出）", mode="lines",
    ))
    if benchmark is not None and len(benchmark):
        bench = benchmark.reindex(baseline.index).ffill().dropna()
        fig.add_trace(go.Scatter(
            x=bench.index, y=(bench / bench.iloc[0]).values,
            name="中证转债指数", mode="lines",
        ))
    fig.update_layout(title="历史公司行为事件预览（未替换正式主曲线）",
                      xaxis_title="日期", yaxis_title="净值（起点=1）",
                      hovermode="x unified")
    return pio.to_html(fig, include_plotlyjs=True, full_html=False)


def run() -> dict:
    ensure_dirs()
    score, open_wide, close_wide = aligned_wides()
    raw = make_score("raw").reindex(index=score.index, columns=score.columns)
    eligible = main_strategy_eligible(raw)
    benchmark = load_cbond_index()
    events = load_history(
        require_complete=True,
        start=close_wide.index.min(),
        through=close_wide.index.max(),
    )
    event_eligible = apply_permanent_blocks(eligible, events)

    baseline = run_cb_backtest(
        raw, open_wide, close_wide, n_hold=20, freq="W", cost_bps=10.0,
        eligible_wide=eligible, buffer_mult=2.0,
    )
    event_aware = run_cb_backtest(
        raw, open_wide, close_wide, n_hold=20, freq="W", cost_bps=10.0,
        eligible_wide=event_eligible, buffer_mult=2.0,
        corporate_actions=events,
    )
    bm = benchmark.reindex(baseline.nav.index).ffill().dropna() if benchmark is not None else None
    baseline_metrics = compute_metrics(baseline.nav, baseline.turnover, bm)
    event_metrics = compute_metrics(event_aware.nav, event_aware.turnover, bm)
    today = dt.date.today().isoformat()
    summary = {
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "coverage": coverage_summary(events),
        "baseline": _metrics_dict(baseline_metrics),
        "event_aware": _metrics_dict(event_metrics),
        "event_risk_events": len(event_aware.risk_log),
        "event_trade_count": len(event_aware.trades),
        "note": "预览只使用标题级正式赎回/到期退出，不猜现金回收，不替换正式 dashboard 主曲线。",
    }
    json_path = REPORTS_DIR / f"corporate_action_audit_{today}.json"
    md_path = REPORTS_DIR / f"corporate_action_audit_{today}.md"
    html_path = Path.cwd().parent / "00_私人学习" / f"corporate_action_audit_{today}.html"
    json_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(
        "# 历史公司行为事件预览\n\n"
        f"- 覆盖：{summary['coverage']}\n"
        f"- baseline：{summary['baseline']}\n"
        f"- event_aware：{summary['event_aware']}\n"
        f"- 说明：{summary['note']}\n",
        encoding="utf-8",
    )
    html_path.parent.mkdir(parents=True, exist_ok=True)
    html_path.write_text(
        "<!doctype html><meta charset='utf-8'><title>历史公司行为事件预览</title>"
        "<body style='font-family:Microsoft YaHei,Arial,sans-serif;margin:24px'>"
        "<h1>历史公司行为事件预览</h1>"
        "<p>这是私人学习预览，不替换正式仪表盘主曲线。标题级正式赎回/到期只触发退出，"
        "未从标题猜现金回收。</p>"
        f"<pre>{json.dumps(summary, ensure_ascii=False, indent=2)}</pre>"
        + _fig_html(baseline.nav, event_aware.nav, bm)
        + "</body>",
        encoding="utf-8",
    )
    print({"json": str(json_path), "md": str(md_path), "private_html": str(html_path)})
    return summary


if __name__ == "__main__":
    run()
