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
from src.backtest.portfolio import topn_weights  # noqa: E402
from src.config import REPORTS_DIR, ensure_dirs  # noqa: E402
from src.strategy.filters import build_filter_masks, combine  # noqa: E402
from src.strategy.signals import make_score  # noqa: E402
from src.strategy.timing import exposure_from_trend, exposure_to_target_weight  # noqa: E402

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

    # 择时降仓：把中证转债趋势曝险转成逐日目标权重，经【统一引擎】执行，
    # 降仓/回补作为真实交易计入成本，而不是对净值做无成本的事后缩放。
    timing_rows = []
    base_nav = navs["基线 双低"]
    base_score = make_score("raw").reindex(index=close_w.index, columns=close_w.columns)
    base_w = topn_weights(
        base_score, elig, n=BASE["n_hold"], rebalance_freq=BASE["freq"],
        execution_open_wide=open_w,
    )
    if bench is not None:
        for ma, low in [(100, 0.5), (60, 0.5), (100, 0.0)]:
            exp = exposure_from_trend(bench, base_nav.index, ma_window=ma, low_exposure=low)
            w_timed = exposure_to_target_weight(base_w, exp)
            r_ov = run_backtest(base_score, open_w, close_w, target_weight_wide=w_timed,
                                n_hold=BASE["n_hold"], freq=BASE["freq"], cost_bps=BASE["cost_bps"])
            ov = r_ov.nav
            label = f"基线 + 择时(MA{ma},降至{int(low * 100)}%)"
            timing_rows.append({"label": label,
                                "full": compute_metrics(ov, r_ov.turnover),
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
    ax.set_title("Double-Low Enhancements ， IS/OOS")
    ax.set_ylabel("Net Value (start=1.0)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / f"enhance_nav_{today}.png", dpi=120)
    plt.close(fig)


def _row(m):
    return f"{m['cagr_pct']} | {m['max_drawdown_pct']} | {m['sharpe']}"


def _write_report(res, today):
    L = ["# 阶段 4 ， 信号增强（样本内外验证）\n"]
    L.append(f"对比口径 {res['params']} + 到期≥1年过滤；样本内 ≤{res['is_end']}，样本外 ≥{res['oos_start']}。\n")
    L.append("每格为 `CAGR% | 最大回撤% | 夏普`。\n")
    base = res["variants"][0]
    tilt02 = next((v for v in res["variants"] if "tilt 0.2" in v["label"]), None)
    tilt03 = next((v for v in res["variants"] if "tilt 0.3" in v["label"] and "zscore" not in v["label"]), None)
    tilt05 = next((v for v in res["variants"] if "tilt 0.5" in v["label"]), None)
    zscore = next((v for v in res["variants"] if v["label"] == "zscore双低"), None)
    ma60 = next((v for v in res.get("timing", []) if "MA60" in v["label"]), None)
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
    if tilt02 is not None:
        L.append(f"  - 小盘 tilt 0.2 全样本 CAGR {tilt02['full']['cagr_pct']}%，"
                 f"略高于基线 {base['full']['cagr_pct']}%，但样本外夏普 "
                 f"{tilt02['oos']['sharpe']} 与基线 {base['oos']['sharpe']} 基本持平，"
                 "没有给出清晰增量。")
    if tilt03 is not None and tilt05 is not None:
        L.append(f"  - 小盘 tilt 加重到 0.3/0.5 后，样本外夏普降到 "
                 f"{tilt03['oos']['sharpe']}/{tilt05['oos']['sharpe']}，"
                 "说明更像过拟合而不是稳定小盘 alpha。")
    if zscore is not None:
        L.append(f"  - zscore 双低全样本 CAGR {zscore['full']['cagr_pct']}%、"
                 f"夏普 {zscore['full']['sharpe']}，弱于裸双低。")
    if ma60 is not None:
        L.append(f"  - 择时降仓能把全样本回撤压到 {ma60['full']['max_drawdown_pct']}%，"
                 f"但样本外 CAGR/夏普只有 {ma60['oos']['cagr_pct']}%/{ma60['oos']['sharpe']}，"
                 "收益和风险调整后表现都低于基线。")
    L.append("- 严格样本外验证把这些「看着不错」的增强挡在门外，这本身就是结果：基线"
             "「双低 + 到期过滤」是个稳健、难被简单技巧超越的策略"
             f"（全样本 {base['full']['cagr_pct']}% / 夏普 {base['full']['sharpe']} / "
             f"回撤 {base['full']['max_drawdown_pct']}%）。")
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
