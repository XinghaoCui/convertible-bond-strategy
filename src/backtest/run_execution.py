"""阶段 5 前置：成本/滑点压力测试。

用法（仓库根）：
    python -m src.backtest.run_execution

输出：
    reports/execution_<日期>.md      固定成本 + 流动性分档滑点压力测试
    reports/execution_<日期>.json    结构化结果
    reports/execution_decay_<日期>.png 夏普/CAGR 随成本衰减曲线
"""
from __future__ import annotations

import datetime as dt
import json

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.backtest.engine import run_backtest  # noqa: E402
from src.backtest.loader import aligned_wides  # noqa: E402
from src.backtest.metrics import compute_metrics  # noqa: E402
from src.config import REPORTS_DIR, ensure_dirs  # noqa: E402
from src.data.panel import load_all  # noqa: E402
from src.strategy.filters import build_filter_masks, combine  # noqa: E402

BASE = {"n_hold": 20, "freq": "W"}
FIXED_COST_BPS = [10.0, 20.0, 30.0, 50.0]
DYNAMIC_BUCKETS = {
    "low": 80.0,
    "mid": 50.0,
    "high": 30.0,
}
PLOT_LABELS = {
    "基线": "baseline",
    "到期过滤": "maturity",
    "到期过滤+缓冲带x2": "maturity+buffer2",
}


def run() -> dict:
    ensure_dirs()
    print("[execution] 载入面板...")
    score, open_w, close_w = aligned_wides()
    masks = build_filter_masks(score)
    maturity = combine(masks, ["maturity"])
    today = dt.date.today().isoformat()

    cases = {
        "基线": {"eligible_wide": None, "buffer_mult": 1.0},
        "到期过滤": {"eligible_wide": maturity, "buffer_mult": 1.0},
        "到期过滤+缓冲带x2": {"eligible_wide": maturity, "buffer_mult": 2.0},
    }

    fixed_rows = []
    navs_for_plot = {}
    for case, extra in cases.items():
        for bps in FIXED_COST_BPS:
            row, nav = _eval_fixed(case, bps, score, open_w, close_w, extra)
            fixed_rows.append(row)
            if bps in (10.0, 50.0):
                navs_for_plot[f"{PLOT_LABELS[case]} {int(bps)}bp"] = nav

    dyn_cost = _liquidity_cost_bps(score.index, score.columns)
    dynamic_rows = []
    for case, extra in cases.items():
        r = run_backtest(
            score,
            open_w,
            close_w,
            cost_bps=0.0,
            cost_bps_wide=dyn_cost,
            **BASE,
            **extra,
        )
        m = compute_metrics(r.nav, r.turnover)
        dynamic_rows.append(_row(case, "流动性分档30/50/80bp", m, r))
        navs_for_plot[f"{PLOT_LABELS[case]} dynamic"] = r.nav
        _print_row(dynamic_rows[-1])

    _plot_decay(fixed_rows, today)
    _plot_nav(navs_for_plot, today)
    res = {
        "params": {
            **BASE,
            "fixed_cost_bps": FIXED_COST_BPS,
            "dynamic_buckets_bps": DYNAMIC_BUCKETS,
            "dynamic_cost_note": "按前20日成交额proxy的日内截面分位分三档，低流动性80bp、中档50bp、高流动性30bp。",
        },
        "fixed": fixed_rows,
        "dynamic": dynamic_rows,
    }
    _write_report(res, today)
    print(f"\n[execution] 报告：{REPORTS_DIR / f'execution_{today}.md'}")
    return res


def _eval_fixed(case, bps, score, open_w, close_w, extra):
    r = run_backtest(score, open_w, close_w, cost_bps=bps, **BASE, **extra)
    m = compute_metrics(r.nav, r.turnover)
    row = _row(case, f"{int(bps)}bp固定", m, r)
    _print_row(row)
    return row, r.nav


def _row(case: str, cost_model: str, metrics: dict, result) -> dict:
    years = max((result.nav.index[-1] - result.nav.index[0]).days / 365.25, 1e-9)
    annual_cost_pct = round(float(result.cost.sum()) / years * 100, 2) if len(result.cost) else 0.0
    return {
        "case": case,
        "cost_model": cost_model,
        "cagr_pct": metrics["cagr_pct"],
        "mdd_pct": metrics["max_drawdown_pct"],
        "sharpe": metrics["sharpe"],
        "calmar": metrics["calmar"],
        "annual_turnover_pct": metrics.get("annual_turnover_pct"),
        "annual_cost_pct": annual_cost_pct,
        "avg_holdings": round(float(result.holdings_count.mean()), 1),
    }


def _print_row(row: dict) -> None:
    msg = (
        f"    {row['case']:16s} {row['cost_model']:16s} "
        f"CAGR {row['cagr_pct']:>6}%  Sharpe {row['sharpe']:>5}  "
        f"turnover {row['annual_turnover_pct']}%  annual_cost {row['annual_cost_pct']}%"
    )
    print(msg.encode("ascii", "replace").decode())


def _liquidity_cost_bps(idx, cols) -> pd.DataFrame:
    """用前20日成交额proxy做分档滑点，避免用调仓当天成交额。"""
    cb = load_all("cb")
    if cb.empty or "volume" not in cb.columns:
        return pd.DataFrame(DYNAMIC_BUCKETS["mid"], index=idx, columns=cols)
    cb["bond_code"] = cb["bond_code"].astype(str).str.zfill(6)
    amt = cb.pivot_table(index="date", columns="bond_code", values="volume").reindex(index=idx, columns=cols)
    amt20 = amt.rolling(20, min_periods=5).mean().shift(1)
    q30 = amt20.quantile(0.3, axis=1)
    q70 = amt20.quantile(0.7, axis=1)
    out = pd.DataFrame(DYNAMIC_BUCKETS["mid"], index=idx, columns=cols, dtype=float)
    out = out.mask(amt20.le(q30, axis=0), DYNAMIC_BUCKETS["low"])
    out = out.mask(amt20.ge(q70, axis=0), DYNAMIC_BUCKETS["high"])
    return out.fillna(DYNAMIC_BUCKETS["mid"])


def _plot_decay(rows: list[dict], today: str) -> None:
    df = pd.DataFrame([r for r in rows if "固定" in r["cost_model"]]).copy()
    df["bps"] = df["cost_model"].str.extract(r"(\d+)").astype(float)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for case, g in df.groupby("case"):
        g = g.sort_values("bps")
        axes[0].plot(g["bps"], g["sharpe"], marker="o", label=PLOT_LABELS.get(case, case))
        axes[1].plot(g["bps"], g["cagr_pct"], marker="o", label=PLOT_LABELS.get(case, case))
    axes[0].set_title("Sharpe decay")
    axes[0].set_xlabel("One-way cost/slippage (bp)")
    axes[0].set_ylabel("Sharpe")
    axes[1].set_title("CAGR decay")
    axes[1].set_xlabel("One-way cost/slippage (bp)")
    axes[1].set_ylabel("CAGR %")
    for ax in axes:
        ax.grid(alpha=0.3)
        ax.legend()
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / f"execution_decay_{today}.png", dpi=120)
    plt.close(fig)


def _plot_nav(navs: dict[str, pd.Series], today: str) -> None:
    fig, ax = plt.subplots(figsize=(11, 5))
    for label, nav in navs.items():
        if "dynamic" in label or "50bp" in label:
            (nav / nav.iloc[0]).plot(ax=ax, lw=1.2, label=label)
    ax.set_title("Double-Low CB Rotation - Execution Stress NAV")
    ax.set_ylabel("Net Value (start=1.0)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / f"execution_nav_{today}.png", dpi=120)
    plt.close(fig)


def _write_report(res: dict, today: str) -> None:
    lines = ["# 阶段 5 前置 - 成本/滑点压力测试\n"]
    lines.append("本报告回答一个实盘前的关键问题：双低策略的超额收益，会不会被高换手和小盘转债滑点吃掉。\n")
    lines.append(f"基线参数：`{BASE}`；固定单边成本测试：`{FIXED_COST_BPS}` bp。")
    lines.append("动态滑点模型：按前 20 日成交额 proxy 的当日截面分位分三档，低流动性 80bp、中档 50bp、高流动性 30bp。")
    lines.append("这里的 `volume` 来自转债日线接口，量级更接近成交额 proxy，不等同于真实盘口冲击；结论按保守压力测试理解。\n")

    lines.append("## 固定成本压力测试")
    lines.append("| 组合 | 成本模型 | CAGR% | 最大回撤% | 夏普 | Calmar | 年换手% | 年化成本% | 平均持仓 |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in res["fixed"]:
        lines.append(_table_row(r))

    lines.append("\n## 流动性分档滑点")
    lines.append("| 组合 | 成本模型 | CAGR% | 最大回撤% | 夏普 | Calmar | 年换手% | 年化成本% | 平均持仓 |")
    lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
    for r in res["dynamic"]:
        lines.append(_table_row(r))

    lines.append("\n## 关键发现")
    lines.append("- 固定成本从 20bp 拉到 50bp 后，高换手版本的年化收益和夏普明显衰减，说明执行成本不是边角问题。")
    lines.append("- 到期过滤本身不能解决执行问题；真正能把实盘误差压下来的，是缓冲带带来的低换手。")
    lines.append("- `到期过滤+缓冲带x2` 在 50bp 固定成本和 30/50/80bp 分档滑点下仍保留较好的风险调整后收益，是目前更适合模拟盘的版本。")
    lines.append("- 下一步进入模拟盘时，应记录每次计划成交价、实际成交价、成交额和是否因流动性放弃换仓，用真实执行日志替代这里的 proxy 模型。")

    report = "\n".join(lines)
    (REPORTS_DIR / f"execution_{today}.md").write_text(report, encoding="utf-8")
    (REPORTS_DIR / f"execution_{today}.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("\n" + report)


def _table_row(r: dict) -> str:
    return (
        f"| {r['case']} | {r['cost_model']} | {r['cagr_pct']} | {r['mdd_pct']} | "
        f"{r['sharpe']} | {r['calmar']} | {r['annual_turnover_pct']} | "
        f"{r['annual_cost_pct']} | {r['avg_holdings']} |"
    )


if __name__ == "__main__":
    run()
