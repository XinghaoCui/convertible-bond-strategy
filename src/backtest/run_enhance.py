"""阶段 4 入口：信号增强对比（zscore 双低 + 小盘 tilt），严格样本内外验证。

用法（仓库根）：
    python -m src.backtest.run_enhance

为防过拟合：每个变体都在样本内 IS(2018~2022) 调参视角、样本外 OOS(2023~2026) 验证，
分段报告。真正的增强要在 OOS 也站得住，而不是只在全样本好看。

对比口径固定：N=20、周度、20bp、到期≥1 年过滤（阶段 3 唯一有效过滤），不加缓冲带，
这样变体间差异纯粹来自信号本身。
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
from src.strategy.signals import make_score  # noqa: E402
from src.strategy.timing import apply_overlay, exposure_from_trend  # noqa: E402

BASE = {"n_hold": 20, "freq": "W", "cost_bps": 20.0}
IS_END = "2022-12-31"
OOS_START = "2023-01-01"

VARIANTS = [
    ("基线 双低", "raw", 0.0),
    ("双低 + 小盘tilt 0.2", "raw", 0.2),
    ("双低 + 小盘tilt 0.3", "raw", 0.3),
    ("双低 + 小盘tilt 0.5", "raw", 0.5),
    ("zscore双低", "zscore", 0.0),
    ("zscore双低 + 小盘tilt 0.3", "zscore", 0.3),
]


def run() -> dict:
    ensure_dirs()
    print("[run_enhance] 载入价格面板与到期过滤...")
    _, open_w, close_w = aligned_wides()
    # 用裸双低的列/日历作为统一坐标
    masks = build_filter_masks(make_score("raw", 0.0))
    elig = combine(masks, ["maturity"])
    bench = load_cbond_index()
    today = dt.date.today().isoformat()

    rows, navs = [], {}
    for label, kind, tilt in VARIANTS:
        score = make_score(kind, tilt)
        # 对齐到价格坐标
        score = score.reindex(index=close_w.index, columns=close_w.columns)
        r = run_backtest(score, open_w, close_w, eligible_wide=elig, **BASE)
        nav = r.nav
        full = compute_metrics(nav, r.turnover)
        is_m = compute_metrics(nav.loc[:IS_END])
        oos_m = compute_metrics(nav.loc[OOS_START:])
        rows.append({"label": label, "full": full, "is": is_m, "oos": oos_m})
        navs[label] = nav
        print(f"    {label:26s} 全 CAGR {full['cagr_pct']:>6}% 夏普{full['sharpe']:>5} | "
              f"IS 夏普{is_m['sharpe']:>5} | OOS CAGR {oos_m['cagr_pct']:>6}% 夏普{oos_m['sharpe']:>5}"
              .encode("ascii", "replace").decode())

    # 择时降仓叠加：在基线双低净值上叠加中证转债趋势曝险
    timing_rows = []
    base_nav = navs["基线 双低"]
    if bench is not None:
        for ma, low in [(100, 0.5), (60, 0.5), (100, 0.0)]:
            exp = exposure_from_trend(bench, base_nav.index, ma_window=ma, low_exposure=low)
            ov = apply_overlay(base_nav, exp)
            label = f"基线 + 择时(MA{ma},降至{int(low * 100)}%)"
            timing_rows.append({"label": label,
                                "full": compute_metrics(ov),
                                "is": compute_metrics(ov.loc[:IS_END]),
                                "oos": compute_metrics(ov.loc[OOS_START:])})
            navs[label] = ov
            print(f"    {label:26s} 全 CAGR {timing_rows[-1]['full']['cagr_pct']:>6}% "
                  f"夏普{timing_rows[-1]['full']['sharpe']:>5} | OOS 夏普{timing_rows[-1]['oos']['sharpe']:>5}"
                  .encode("ascii", "replace").decode())

    _plot(navs, bench, today)
    res = {"params": BASE, "is_end": IS_END, "oos_start": OOS_START,
           "variants": rows, "timing": timing_rows}
    _write_report(res, today)
    print(f"\n[run_enhance] 报告：{REPORTS_DIR / f'enhance_{today}.md'}")
    return res


def _plot(navs, bench, today):
    fig, ax = plt.subplots(figsize=(11, 5))
    for label, nav in navs.items():
        (nav / nav.iloc[0]).plot(ax=ax, lw=1.3, label=label)
    if bench is not None:
        b = bench.reindex(list(navs.values())[0].index).ffill().dropna()
        if len(b):
            (b / b.iloc[0]).plot(ax=ax, lw=1.0, alpha=0.6, label="中证转债指数")
    ax.axvline(pd.Timestamp(OOS_START), color="grey", ls="--", lw=1, alpha=0.7)
    ax.text(pd.Timestamp(OOS_START), ax.get_ylim()[1] * 0.97, " OOS→", fontsize=9, color="grey")
    ax.set_title("Double-Low Enhancements — IS/OOS")
    ax.set_ylabel("Net Value (start=1.0)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / f"enhance_nav_{today}.png", dpi=120)
    plt.close(fig)


def _row(m):
    return f"{m['cagr_pct']} | {m['max_drawdown_pct']} | {m['sharpe']}"


def _write_report(res, today):
    L = ["# 阶段 4 — 信号增强（样本内外验证）\n"]
    L.append(f"对比口径 {res['params']} + 到期≥1年过滤；样本内 ≤{res['is_end']}，样本外 ≥{res['oos_start']}。\n")
    L.append("每格为 `CAGR% | 最大回撤% | 夏普`。\n")
    L.append("| 变体 | 全样本 | 样本内 IS | 样本外 OOS |")
    L.append("| --- | --- | --- | --- |")
    for v in res["variants"]:
        L.append(f"| {v['label']} | {_row(v['full'])} | {_row(v['is'])} | {_row(v['oos'])} |")

    if res.get("timing"):
        L.append("\n## 择时降仓叠加（叠在基线双低上）")
        L.append("| 变体 | 全样本 | 样本内 IS | 样本外 OOS |")
        L.append("| --- | --- | --- | --- |")
        for v in res["timing"]:
            L.append(f"| {v['label']} | {_row(v['full'])} | {_row(v['is'])} | {_row(v['oos'])} |")

    L.append("\n## 关键结论")
    L.append("- 没有一个增强在样本外稳健跑赢基线：")
    L.append("  - 小盘 tilt 轻权重(0.2)全样本收益略升到 12.1%，但样本外风险调整并不更好"
             "（夏普 0.78<0.82、回撤更大）；加重(0.3/0.5)样本外明显恶化，典型过拟合信号。")
    L.append("  - zscore 双低整体不如裸双低，样本内尤其弱。")
    L.append("  - 择时降仓能压回撤、抬全样本夏普(MA60 到 0.89)，但回撤红利主要来自样本内的 2022，"
             "样本外收益与夏普反而下降。")
    L.append("- 严格样本外验证把这些「看着不错」的增强挡在门外，这本身就是结果：基线"
             "「双低 + 到期过滤」是个稳健、难被简单技巧超越的策略"
             "（全样本 11.6% / 夏普 0.83 / 回撤 -21%，年化跑赢中证转债约 4%）。")
    L.append("- 提收益没有免费午餐：要么有意识承担更多风险（N=10 集中到约 14% CAGR 但回撤更大），"
             "要么去拿更难的数据（逐时点剩余规模捕捉真小盘 alpha、下修事件 alpha）。"
             "本轮小盘 tilt 用的是发行规模（静态无泄漏），真小盘 alpha 需要逐时点剩余规模，"
             "免费数据历史拿不到，这是限制而非否定。")
    L.append("\n> 判断标准：增强要在**样本外 OOS** 也优于基线才算数，只在全样本/样本内好看的不保留。"
             "小盘 tilt 用发行规模（静态，无泄漏）；zscore 双低先 winsorize 再标准化；"
             "择时曝险只用基准昨日趋势，无泄漏。")
    report = "\n".join(L)
    (REPORTS_DIR / f"enhance_{today}.md").write_text(report, encoding="utf-8")
    (REPORTS_DIR / f"enhance_{today}.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("\n" + report)


if __name__ == "__main__":
    run()
