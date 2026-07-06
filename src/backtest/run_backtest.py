"""阶段 2 入口：跑双低轮动基线回测 + 参数扫描 + 基准对比，出净值图与报告。

用法（仓库根）：
    python -m src.backtest.run_backtest

输出：
    reports/backtest_<日期>.md     绩效报告（基线 + 参数扫描表）
    reports/backtest_nav_<日期>.png 基线净值 vs 中证转债指数
    reports/backtest_<日期>.json   结构化结果
"""
from __future__ import annotations

import datetime as dt
import json

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.backtest.benchmark import load_cbond_index  # noqa: E402
from src.backtest.engine import run_backtest  # noqa: E402
from src.backtest.loader import aligned_wides, coverage_summary  # noqa: E402
from src.backtest.metrics import compute_metrics  # noqa: E402
from src.config import REPORTS_DIR, ensure_dirs  # noqa: E402

BASELINE = {"n_hold": 20, "freq": "W", "cost_bps": 10.0}
SWEEP_N = [10, 20, 30, 50]
SWEEP_FREQ = ["W", "M"]
SWEEP_COST = [5.0, 10.0, 20.0]


def run() -> dict:
    ensure_dirs()
    print("[backtest] 载入面板...")
    score, open_w, close_w = aligned_wides()
    print(f"    日历 {score.index.min().date()} ~ {score.index.max().date()}，券 {score.shape[1]} 只")
    coverage = coverage_summary(score)
    bench = load_cbond_index()
    print(f"    基准中证转债指数：{'已载入' if bench is not None else '未取到（不影响回测）'}")

    today = dt.date.today().isoformat()

    # --- 基线 ---
    print(f"[backtest] 基线 {BASELINE} ...")
    base = run_backtest(score, open_w, close_w, **BASELINE)
    base_metrics = compute_metrics(base.nav, base.turnover, bench)
    base_metrics["params"] = base.params

    # --- 参数扫描 ---
    print("[backtest] 参数扫描 N × 频率 × 成本 ...")
    sweep = []
    for n in SWEEP_N:
        for fq in SWEEP_FREQ:
            for c in SWEEP_COST:
                r = run_backtest(score, open_w, close_w, n_hold=n, freq=fq, cost_bps=c)
                m = compute_metrics(r.nav, r.turnover)
                sweep.append({"n_hold": n, "freq": fq, "cost_bps": c,
                              "cagr_pct": m["cagr_pct"], "mdd_pct": m["max_drawdown_pct"],
                              "sharpe": m["sharpe"], "calmar": m["calmar"],
                              "annual_turnover_pct": m.get("annual_turnover_pct")})
                print(f"    N={n} {fq} {c}bp -> CAGR {m['cagr_pct']}% MDD {m['max_drawdown_pct']}% Sharpe {m['sharpe']}")

    _plot(base.nav, bench, today)
    res = {"baseline": base_metrics, "sweep": sweep, "coverage": coverage}
    _write_report(res, today)
    print(f"\n[backtest] 报告：{REPORTS_DIR / f'backtest_{today}.md'}")
    return res


def _plot(nav, bench, today):
    fig, ax = plt.subplots(figsize=(11, 5))
    (nav / nav.iloc[0]).plot(ax=ax, label="双低轮动基线", lw=1.6)
    if bench is not None:
        b = bench.reindex(nav.index).ffill().dropna()
        if len(b):
            (b / b.iloc[0]).plot(ax=ax, label="中证转债指数", lw=1.2, alpha=0.8)
    ax.set_title("Double-Low CB Rotation ， Baseline NAV")
    ax.set_ylabel("Net Value (start=1.0)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / f"backtest_nav_{today}.png", dpi=120)
    plt.close(fig)


def _write_report(res, today):
    m = res["baseline"]
    L = ["# 双低可转债轮动 ， 基线回测报告\n"]
    L.append(f"区间 {m['start']} ~ {m['end']}（{m['years']} 年），基线参数 {m['params']}\n")
    cov = res.get("coverage") or {}
    if cov:
        L.append("## 数据覆盖口径")
        L.append(f"- 历史双低面板：{cov.get('panel_bonds')} 只，区间 {cov.get('panel_start')} ~ {cov.get('panel_end')}")
        if cov.get("latest_universe_bonds") is not None:
            L.append(f"- 最新全域快照：{cov.get('latest_universe_bonds')} 只；当前可交易：{cov.get('latest_active_bonds')} 只")
            L.append(f"- 面板覆盖最新全域 {cov.get('panel_vs_latest_universe_pct')}%，覆盖当前可交易口径 {cov.get('panel_vs_latest_active_pct')}%")
        L.append(f"- 口径提醒：{cov.get('note')}\n")
    L.append("## 基线绩效")
    L.append(f"- 累计收益：**{m['total_return_pct']}%**，年化（CAGR）：**{m['cagr_pct']}%**")
    L.append(f"- 最大回撤：**{m['max_drawdown_pct']}%**，年化波动：{m['vol_pct']}%")
    L.append(f"- 夏普：**{m['sharpe']}**，Calmar：{m['calmar']}")
    L.append(f"- 月度胜率：{m['monthly_win_rate_pct']}%，年化换手：{m.get('annual_turnover_pct')}%")
    if m.get("excess"):
        e = m["excess"]
        L.append(f"- 中证转债指数同期年化：{e.get('benchmark_cagr_pct')}%，超额年化：**{e.get('excess_cagr_pct')}%**")
    L.append("\n### 分年份收益")
    for y, v in m["by_year_pct"].items():
        L.append(f"- {y}：{v}%")
    L.append("\n## 参数扫描（稳定性）")
    L.append("| N | 频率 | 成本bp | CAGR% | 最大回撤% | 夏普 | Calmar | 年换手% |")
    L.append("| --- | --- | --- | --- | --- | --- | --- | --- |")
    for s in res["sweep"]:
        L.append(f"| {s['n_hold']} | {s['freq']} | {s['cost_bps']} | {s['cagr_pct']} | "
                 f"{s['mdd_pct']} | {s['sharpe']} | {s['calmar']} | {s['annual_turnover_pct']} |")
    L.append("\n> 无泄漏：t 日收盘按双低分排序，t+1 开盘成交，每日收盘盯市。"
             "本基线未加风控过滤（评级/强赎/流动性留到阶段 3），含退市/违约券，"
             "故回撤偏大属预期，正是下一步过滤要解决的问题。")
    report = "\n".join(L)
    (REPORTS_DIR / f"backtest_{today}.md").write_text(report, encoding="utf-8")
    (REPORTS_DIR / f"backtest_{today}.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("\n" + report)


if __name__ == "__main__":
    run()
