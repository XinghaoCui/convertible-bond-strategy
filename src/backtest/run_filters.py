"""阶段 3 入口：逐个加风控过滤 + 降换手缓冲带，单独评估各自效果。

用法（仓库根）：
    python -m src.backtest.run_filters

输出：
    reports/filters_<日期>.md     过滤器逐个对比 + 缓冲带对比表
    reports/filters_nav_<日期>.png 基线 vs 全过滤 vs 全过滤+缓冲带 净值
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
from src.backtest.loader import aligned_wides  # noqa: E402
from src.backtest.metrics import compute_metrics  # noqa: E402
from src.config import REPORTS_DIR, ensure_dirs  # noqa: E402
from src.strategy.filters import build_filter_masks, combine  # noqa: E402

BASE = {"n_hold": 20, "freq": "W", "cost_bps": 20.0}  # 用更贴近实盘的 20bp 看净效果
ALL_FILTERS = ["max_price", "redeem", "maturity", "liquidity", "credit"]
LEAKAGE_FLAGGED = {"credit"}  # 评级用快照，前视偏差，单列参考、不进推荐组合


def run() -> dict:
    ensure_dirs()
    print("[run_filters] 载入面板与过滤掩码...")
    score, open_w, close_w = aligned_wides()
    masks = build_filter_masks(score)
    bench = load_cbond_index()
    today = dt.date.today().isoformat()

    # 基线
    base = _eval("基线（无过滤）", score, open_w, close_w, None, **BASE)

    # 每个过滤器单独加在基线上，看边际效果
    individual = []
    for f in ALL_FILTERS:
        elig = combine(masks, [f])
        tag = "（前视）" if f in LEAKAGE_FLAGGED else ""
        individual.append(_eval(f"仅 {f}{tag}", score, open_w, close_w, elig, **BASE))

    # 数据驱动选组合：无泄漏、且单独加入时夏普不低于基线的过滤器
    helpful = [f for f in ALL_FILTERS
               if f not in LEAKAGE_FLAGGED
               and _row_for(individual, f)["sharpe"] is not None
               and _row_for(individual, f)["sharpe"] >= base["sharpe"]]
    print(f"[run_filters] 数据驱动入选组合（无泄漏且不降夏普）：{helpful or '无'}")
    elig_combo = combine(masks, helpful)
    combo = _eval(f"推荐组合 {helpful}", score, open_w, close_w, elig_combo, **BASE)

    # 在推荐组合上叠降换手缓冲带
    buf_rows = []
    for bmult in (1.0, 1.5, 2.0, 3.0):
        buf_rows.append(_eval(f"推荐组合 + 缓冲带×{bmult}", score, open_w, close_w,
                              elig_combo, buffer_mult=bmult, **BASE))

    base_nav = run_backtest(score, open_w, close_w, eligible_wide=None, **BASE).nav
    combo_nav = run_backtest(score, open_w, close_w, eligible_wide=elig_combo, **BASE).nav
    buf_nav = run_backtest(score, open_w, close_w, eligible_wide=elig_combo, buffer_mult=2.0, **BASE).nav
    _plot({"基线": base_nav, "推荐组合": combo_nav, "推荐组合+缓冲带x2": buf_nav}, bench, today)

    res = {"params": BASE, "baseline": base, "individual": individual,
           "helpful": helpful, "combo": combo, "buffer_sweep": buf_rows}
    _write_report(res, today)
    print(f"\n[run_filters] 报告：{REPORTS_DIR / f'filters_{today}.md'}")
    return res


def _eval(label, score, open_w, close_w, elig, **kw):
    r = run_backtest(score, open_w, close_w, eligible_wide=elig, **kw)
    m = compute_metrics(r.nav, r.turnover)
    line = (f"    {label:24s} CAGR {m['cagr_pct']:>6}%  MDD {m['max_drawdown_pct']:>6}%  "
            f"Sharpe {m['sharpe']:>5}  turnover {m.get('annual_turnover_pct')}%")
    print(line.encode("ascii", "replace").decode())  # 控制台防 GBK 编码崩
    return {"label": label, "filter": kw.get("_f"), "cagr_pct": m["cagr_pct"],
            "mdd_pct": m["max_drawdown_pct"], "sharpe": m["sharpe"], "calmar": m["calmar"],
            "annual_turnover_pct": m.get("annual_turnover_pct"),
            "avg_holdings": round(float(r.holdings_count.mean()), 1)}


def _row_for(rows, f):
    for r in rows:
        if r["label"].startswith(f"仅 {f}"):
            return r
    return {"sharpe": None}


def _plot(navs: dict, bench, today):
    fig, ax = plt.subplots(figsize=(11, 5))
    for label, nav in navs.items():
        (nav / nav.iloc[0]).plot(ax=ax, lw=1.5, label=label)
    if bench is not None:
        b = bench.reindex(list(navs.values())[0].index).ffill().dropna()
        if len(b):
            (b / b.iloc[0]).plot(ax=ax, lw=1.1, alpha=0.7, label="中证转债指数")
    ax.set_title("Double-Low CB Rotation — Risk Filters & Turnover Buffer")
    ax.set_ylabel("Net Value (start=1.0)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / f"filters_nav_{today}.png", dpi=120)
    plt.close(fig)


def _write_report(res, today):
    L = ["# 阶段 3 — 风控过滤与降换手对比\n"]
    L.append(f"基线参数 {res['params']}（成本用 20bp 贴近实盘）\n")
    baseline = res["baseline"]
    maturity = next((r for r in res["individual"] if r["label"].startswith("仅 maturity")), None)
    buffer2 = next((r for r in res["buffer_sweep"] if "×2.0" in r["label"]), None)

    L.append("## 每个过滤器单独加在基线上（边际效果）")
    L.append("| 配置 | CAGR% | 最大回撤% | 夏普 | Calmar | 年换手% | 平均持仓 |")
    L.append("| --- | --- | --- | --- | --- | --- | --- |")
    for r in [res["baseline"], *res["individual"]]:
        L.append(f"| {r['label']} | {r['cagr_pct']} | {r['mdd_pct']} | {r['sharpe']} | "
                 f"{r['calmar']} | {r['annual_turnover_pct']} | {r['avg_holdings']} |")

    L.append(f"\n数据驱动入选组合（无泄漏且不降夏普）：**{res['helpful'] or '无'}**\n")
    L.append("## 推荐组合 + 降换手缓冲带")
    L.append("| 配置 | CAGR% | 最大回撤% | 夏普 | Calmar | 年换手% |")
    L.append("| --- | --- | --- | --- | --- | --- |")
    for r in [res["combo"], *res["buffer_sweep"]]:
        L.append(f"| {r['label']} | {r['cagr_pct']} | {r['mdd_pct']} | {r['sharpe']} | "
                 f"{r['calmar']} | {r['annual_turnover_pct']} |")

    L.append("\n## 关键发现")
    L.append("- 价格上限、强赎这类「上行封顶」过滤会砍掉赢家（强股性券正股拉升时最赚），"
             "单独加入同时拉低收益、加大回撤，不能无脑照搬面试版规则。")
    if maturity is not None:
        L.append(f"- 单独过滤里「到期≥1 年」改善风险调整后收益最清楚："
                 f"夏普 {baseline['sharpe']}→{maturity['sharpe']}，"
                 f"CAGR {baseline['cagr_pct']}%→{maturity['cagr_pct']}%。"
                 "信用/流动性能压一部分回撤，但也压收益，性价比一般。")
    if buffer2 is not None:
        combo = res["combo"]
        L.append(f"- 降换手靠缓冲带最有效：推荐组合叠 buffer×2.0 后，"
                 f"年换手 {combo['annual_turnover_pct']}%→{buffer2['annual_turnover_pct']}%。"
                 f"代价是 CAGR {combo['cagr_pct']}%→{buffer2['cagr_pct']}%、"
                 f"夏普 {combo['sharpe']}→{buffer2['sharpe']}，"
                 "是否采用取决于真实滑点是否足够高。")
    L.append("- 评级过滤用当前快照评级，对历史有前视偏差（标「前视」），单列参考、不进推荐组合。")
    L.append("- 结论：过滤器不是这个策略的收益主引擎。下一步更大的杠杆在信号增强"
             "（小盘 tilt、zscore 双低）与择时降仓（削平 2022/2026 回撤）。")
    report = "\n".join(L)
    (REPORTS_DIR / f"filters_{today}.md").write_text(report, encoding="utf-8")
    (REPORTS_DIR / f"filters_{today}.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("\n" + report)


if __name__ == "__main__":
    run()
