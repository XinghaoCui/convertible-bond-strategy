"""阶段 4B 入口：下修博弈，事件研究 + 预判策略 + 样本外验证。

事件研究结论：下修的超额收益几乎全在公告前（生效日前 30 日均值约 +4%、胜率约 84%），
公告后无 drift。所以可交易版本必须是「预判型」：提前持有下修候选券。

候选信号：转股价值越低（越深度低于转股价、越可能下修、越偏债）越靠前；
用债底健康度过滤剔除信用暴雷券（价格需 ≥ 债底×ratio，说明债市未在定价违约）。

用法（仓库根）：
    python -m src.backtest.run_downward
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
from src.backtest.portfolio import combine_weights, topn_weights  # noqa: E402
from src.config import DATA_DIR, REPORTS_DIR, ensure_dirs  # noqa: E402
from src.strategy.downward import candidate_signal, event_study, load_events  # noqa: E402
from src.strategy.filters import build_filter_masks, combine  # noqa: E402
from src.strategy.signals import make_score  # noqa: E402

BASE = {"n_hold": 20, "freq": "W", "cost_bps": 20.0}
IS_END, OOS_START = "2022-12-31", "2023-01-01"
FLOOR_RATIO = 0.90  # 价格须 ≥ 债底×该比例，剔除疑似违约券


def _panel_wide(value):
    p = pd.read_csv(DATA_DIR / "daily" / "double_low_panel.csv",
                    dtype={"bond_code": str}, parse_dates=["date"])
    return p.pivot_table(index="date", columns="bond_code", values=value)


def _floor_health_mask(idx, cols):
    price = _panel_wide("bond_price").reindex(index=idx, columns=cols)
    floor = _panel_wide("bond_floor").reindex(index=idx, columns=cols)
    return price >= floor * FLOOR_RATIO


def _metrics3(nav, turn=None):
    return {"full": compute_metrics(nav, turn),
            "is": compute_metrics(nav.loc[:IS_END]),
            "oos": compute_metrics(nav.loc[OOS_START:])}


def run() -> dict:
    ensure_dirs()
    bench = load_cbond_index()
    today = dt.date.today().isoformat()

    # 1) 事件研究
    es = {a: event_study(anchor=a, bench=bench) for a in ("eff_date", "meeting_date")}
    ev = load_events()

    # 2) 数据坐标
    dl_score, open_w, close_w = aligned_wides()
    idx, cols = close_w.index, close_w.columns
    masks = build_filter_masks(dl_score)
    maturity = combine(masks, ["maturity"])
    floor_health = _floor_health_mask(idx, cols)
    elig_dw = maturity & floor_health

    # 3) 下修预判策略（候选信号 = 低转股价值）
    cand = candidate_signal().reindex(index=idx, columns=cols)
    r_dw = run_backtest(cand, open_w, close_w, eligible_wide=elig_dw, **BASE)
    nav_dw = r_dw.nav

    # 4) 基线双低（到期过滤）作对照
    dl_signal = make_score("raw").reindex(index=idx, columns=cols)
    r_dl = run_backtest(dl_signal, open_w, close_w, eligible_wide=maturity, **BASE)
    nav_dl = r_dl.nav

    # 5) 双 sleeve 等权混合：先把两腿合成一张逐日目标权重表，再走【同一回测引擎】执行一次，
    #    而不是把两条净值的日收益事后混合（那会绕过引擎的成交/费用/现金口径）。
    w_dl = topn_weights(
        dl_signal, maturity, n=BASE["n_hold"], rebalance_freq=BASE["freq"],
        execution_open_wide=open_w,
    )
    w_dw = topn_weights(
        cand, elig_dw, n=BASE["n_hold"], rebalance_freq=BASE["freq"],
        execution_open_wide=open_w,
    )
    w_blend = combine_weights([w_dl, w_dw], [0.5, 0.5])
    r_blend = run_backtest(dl_signal, open_w, close_w, target_weight_wide=w_blend,
                           freq=BASE["freq"], cost_bps=BASE["cost_bps"], n_hold=BASE["n_hold"])
    nav_blend = r_blend.nav

    rows = [
        {"label": "基线 双低", **_metrics3(nav_dl, r_dl.turnover)},
        {"label": "下修预判（低转股价值+债底健康）", **_metrics3(nav_dw, r_dw.turnover)},
        {"label": "双低 + 下修 等权混合", **_metrics3(nav_blend, r_blend.turnover)},
    ]
    for r in rows:
        print(f"    {r['label']:30s} 全CAGR {r['full']['cagr_pct']:>6}% 夏普{r['full']['sharpe']:>5} | "
              f"OOS CAGR {r['oos']['cagr_pct']:>6}% 夏普{r['oos']['sharpe']:>5}"
              .encode("ascii", "replace").decode())

    _plot({"基线双低": nav_dl, "下修预判": nav_dw, "等权混合": nav_blend}, bench, today)
    res = {"event_study": es, "n_events": int(len(ev)),
           "n_bonds_revised": int(ev["bond_code"].nunique()) if len(ev) else 0,
           "strategies": rows, "params": BASE, "floor_ratio": FLOOR_RATIO}
    _write_report(res, today)
    print(f"\n[run_downward] 报告：{REPORTS_DIR / f'downward_{today}.md'}")
    return res


def _plot(navs, bench, today):
    fig, ax = plt.subplots(figsize=(11, 5))
    for label, nav in navs.items():
        (nav / nav.iloc[0]).plot(ax=ax, lw=1.4, label=label)
    if bench is not None:
        b = bench.reindex(list(navs.values())[0].index).ffill().dropna()
        if len(b):
            (b / b.iloc[0]).plot(ax=ax, lw=1.0, alpha=0.6, label="中证转债指数")
    ax.axvline(pd.Timestamp(OOS_START), color="grey", ls="--", lw=1, alpha=0.7)
    ax.set_title("Downward-Revision Game vs Double-Low")
    ax.set_ylabel("Net Value (start=1.0)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / f"downward_nav_{today}.png", dpi=120)
    plt.close(fig)


def _r(m):
    return f"{m['cagr_pct']} | {m['max_drawdown_pct']} | {m['sharpe']}"


def _write_report(res, today):
    L = ["# 阶段 4B ， 下修博弈：事件研究 + 预判策略\n"]
    L.append(f"下修事件 {res['n_events']} 个，涉及 {res['n_bonds_revised']} 只券。\n")
    L.append("## 事件研究（转债相对中证转债的异常累计收益）")
    for anchor, es in res["event_study"].items():
        if "windows" not in es:
            continue
        L.append(f"\n锚点 **{anchor}**（用上 {es['n_used']} 个事件）：")
        L.append("| 窗口(交易日) | 均值% | 中位% | 胜率% |")
        L.append("| --- | --- | --- | --- |")
        for w, m in es["windows"].items():
            L.append(f"| {w} | {m['mean_pct']} | {m['median_pct']} | {m['hit_rate_pct']} |")
    L.append("\n**结论：异常收益几乎全在公告前**（生效日前 30 日均值约 +4%、胜率约 84%），"
             "公告后无 drift。所以只能做预判，不能事后追。\n")

    L.append("## 预判策略（样本内外验证，每格 `CAGR% | 回撤% | 夏普`）")
    L.append("| 策略 | 全样本 | 样本内 IS | 样本外 OOS |")
    L.append("| --- | --- | --- | --- |")
    for r in res["strategies"]:
        L.append(f"| {r['label']} | {_r(r['full'])} | {_r(r['is'])} | {_r(r['oos'])} |")
    base = res["strategies"][0]
    pred = res["strategies"][1]
    mix = res["strategies"][2]
    L.append("\n## 诚实结论")
    L.append("- 下修事件 alpha 是真的：事件研究干净（生效日前 30 日异常收益约 +4%、胜率约 84%）。")
    L.append(f"- 但作为持续持有候选篮子的「预判策略」并不稳健："
             f"样本内夏普 {pred['is']['sharpe']}、样本外夏普 {pred['oos']['sharpe']}，"
             "这是 regime 依赖（2023-2026 下修密集），不是验证过的稳定边际。训练期差、测试期好，"
             "更可能是运气而非 alpha，不能据此重仓。")
    L.append(f"- 等权混合全样本夏普 {mix['full']['sharpe']}，"
             f"低于基线 {base['full']['sharpe']}；样本外改善不能抵消全样本和样本内拖累。")
    L.append("- 要真正吃到这个 alpha，需要更精准的下修概率模型（接近回售触发、距回售时间、"
             "公司下修历史与现金压力），是更大的工程，且未必能稳健交易。")
    L.append(f"\n> 候选信号 = 转股价值最低的 N 只（深度低于转股价、下修概率高、偏债）；"
             f"债底健康度过滤价格 ≥ 债底×{res['floor_ratio']}，剔除疑似违约券；到期≥1 年。"
             f"混合是双低与下修两腿先合成同一张逐日目标权重表，再走统一引擎执行一次，"
             f"不做净值事后混合。")
    report = "\n".join(L)
    (REPORTS_DIR / f"downward_{today}.md").write_text(report, encoding="utf-8")
    (REPORTS_DIR / f"downward_{today}.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print("\n" + report)


if __name__ == "__main__":
    run()
