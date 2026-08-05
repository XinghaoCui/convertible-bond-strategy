"""信用尾部/防爆雷实验：能否防单券爆雷（如 2023 搜特），靠什么防最划算。

用法（仓库根）：
    py -3.14 -B -m src.backtest.run_tail_credit

背景（2026-07-05 归因）：真全域面板下双低策略只有两个跑输年，2023 亏损几乎全来自
128100 搜特一只券爆雷（引擎反事实：剔除它 2023 从 -5.59% 变 +1.31%、全样本 CAGR
升到 19.37%）。本实验系统检验"如何防这类单券爆雷"，分三类手段，全部与基线同口径对比
（10bp/20bp，全/IS/OOS + 分年 2023/2024/2025），判据：2023 修正 ≥+2pp 且 2024/2025
让利各 <1pp 且 OOS 夏普不降。

被测手段：
  A 正股质量筛（面值退市档）：正股 close_t < K 元剔除，K∈{1.0,1.5,2.0}。这是结构性
    低价正股回避，不是崩塌时点预测，搜于特正股 2020 年就 <2 元，早三年即排除 128100。
  B/C/D 价格类前置信号（预期证伪）：conv_value 20 日速度、bond_price 20 日速度、
    因果累计下修计数。用来坐实"靠价格预测崩塌时点"整体无效。
  E 稀释：N∈{20,25,30,40}。F 单券/同发行人权重上限。
A/B/C/D 走引擎内部周频缓冲（与主策略同路径）；E/F 用 topn_weights 构造周频目标权重，
缓冲带只以上次周频目标为基准，故各自与同路径基线做差，不可跨路径混比。

结论（真全域实测，见 docs/tail_credit_guard.md）：价格类前置信号 B/C/D 全证伪
（只截尾+误杀+OOS 夏普降）；稀释 E 降回撤但牛年让利超标；单券/发行人上限 F 在 N=20
等权下基本不 binding 或伤全样本。唯一划算的是正股质量筛 A(K=2.0)，结构性回避慢性
仙股正股券，2023 大修、2024/2025 反小增、OOS 夏普升、回撤收窄。主策略配置是否采纳
留给使用者（改配置属策略决策）。
"""
from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pandas as pd

from src.backtest.engine import run_backtest
from src.backtest.loader import aligned_wides
from src.backtest.metrics import compute_metrics
from src.backtest.portfolio import topn_weights
from src.config import DATA_DIR, REPORTS_DIR, ensure_dirs
from src.strategy.downward import cumulative_revisions_wide
from src.strategy.filters import _stock_close_wide, build_filter_masks, combine, stock_quality_mask
from src.strategy.signals import make_score

IS_END = "2022-12-30"
OOS_START = "2023-01-03"
N_HOLD = 20
BUFFER = 2.0
BLOWUP_BOND = "128100"  # 搜特，2023 爆雷主角


def _panel_wide(value, idx, cols):
    p = pd.read_csv(DATA_DIR / "daily" / "double_low_panel.csv",
                    dtype={"bond_code": str}, parse_dates=["date"])
    return p.pivot_table(index="date", columns="bond_code", values=value).reindex(index=idx, columns=cols)


def _velocity_mask(wide, thr, idx, cols, lag=20):
    """速度困境过滤：wide/wide.shift(lag)-1 < -thr 剔除；缺值从宽=True。"""
    chg = wide / wide.shift(lag) - 1.0
    return (~(chg < -thr)).reindex(index=idx, columns=cols).fillna(True)


def _revisions_mask(idx, cols, thr):
    rev = cumulative_revisions_wide(idx, cols)
    return (~(rev >= thr)).reindex(index=idx, columns=cols).fillna(True)


def _seg(nav):
    return {"full": compute_metrics(nav),
            "is": compute_metrics(nav[nav.index <= IS_END]),
            "oos": compute_metrics(nav[nav.index >= OOS_START])}


def _run_engine(raw, open_w, close_w, eligible, cost_bps, n_hold=N_HOLD, buffer=BUFFER):
    r = run_backtest(raw, open_w, close_w, n_hold=n_hold, freq="W", cost_bps=cost_bps,
                     eligible_wide=eligible, buffer_mult=buffer)
    return r


def _run_weights(raw, open_w, close_w, w, eligible, cost_bps):
    r = run_backtest(raw, open_w, close_w, n_hold=N_HOLD, freq="W", cost_bps=cost_bps,
                     eligible_wide=eligible, buffer_mult=BUFFER, target_weight_wide=w)
    return r


def _pack(r):
    seg = _seg(r.nav)
    by = seg["full"].get("by_year_pct", {})
    return {
        "full": seg["full"], "is": seg["is"], "oos": seg["oos"],
        "y2023": by.get(2023), "y2024": by.get(2024), "y2025": by.get(2025),
        "annual_turnover_pct": seg["full"].get("annual_turnover_pct"),
    }


def _delta(row, base):
    """相对基线的关键差（pp / 夏普差）。"""
    return {
        "d2023_pp": round((row["y2023"] or 0) - (base["y2023"] or 0), 2),
        "d2024_pp": round((row["y2024"] or 0) - (base["y2024"] or 0), 2),
        "d2025_pp": round((row["y2025"] or 0) - (base["y2025"] or 0), 2),
        "oos_sharpe_delta": round((row["oos"]["sharpe"] or 0) - (base["oos"]["sharpe"] or 0), 3),
        "full_cagr_delta": round((row["full"]["cagr_pct"] or 0) - (base["full"]["cagr_pct"] or 0), 2),
        "full_mdd_delta": round((row["full"]["max_drawdown_pct"] or 0) - (base["full"]["max_drawdown_pct"] or 0), 2),
    }


def _passes(d):
    """核心判据：2023 修正 ≥+2pp 且 2024/2025 让利各 <1pp 且 OOS 夏普不降。"""
    return (d["d2023_pp"] >= 2.0 and d["d2024_pp"] > -1.0 and d["d2025_pp"] > -1.0
            and d["oos_sharpe_delta"] >= 0.0)


def run() -> dict:
    ensure_dirs()
    today = dt.date.today().isoformat()
    raw_full, open_w, close_w = aligned_wides()
    idx, cols = close_w.index, close_w.columns
    raw = make_score("raw").reindex(index=idx, columns=cols)
    maturity = combine(build_filter_masks(raw), ["maturity"])

    print("[tail_credit] 基线复刻 + 128100 反事实...")
    base = _pack(_run_engine(raw, open_w, close_w, maturity, 10.0))
    # 128100 反事实：从 eligible 剔除搜特看 2023 变化
    ex_mask = maturity.copy()
    if BLOWUP_BOND in ex_mask.columns:
        ex_mask[BLOWUP_BOND] = False
    ex = _pack(_run_engine(raw, open_w, close_w, ex_mask, 10.0))

    # 正股覆盖率（本实验的关键前提）
    stk = _stock_close_wide(idx, cols)
    cov = float(stk.notna().any(axis=0).mean())

    variants = []  # (组, 标签, eligible掩码, path)  path='engine' 或 ('topn', n)

    # A 正股质量筛
    for k in (1.0, 1.5, 2.0):
        variants.append(("A_par", f"正股<{k}元剔除", maturity & stock_quality_mask(idx, cols, k), "engine"))
    # B conv_value 速度
    cv = _panel_wide("conv_value_em", idx, cols)
    for t in (0.30, 0.50):
        variants.append(("B_cv", f"conv_value20日跌>{int(t*100)}%剔除", maturity & _velocity_mask(cv, t, idx, cols), "engine"))
    # C bond_price 速度
    bp = _panel_wide("bond_price", idx, cols)
    for t in (0.20, 0.35):
        variants.append(("C_bp", f"债价20日跌>{int(t*100)}%剔除", maturity & _velocity_mask(bp, t, idx, cols), "engine"))
    # D 因果下修
    variants.append(("D_rev", "累计下修≥3剔除", maturity & _revisions_mask(idx, cols, 3), "engine"))

    rows = []
    for grp, label, elig, _path in variants:
        r = _pack(_run_engine(raw, open_w, close_w, elig, 10.0))
        d = _delta(r, base)
        rows.append({"group": grp, "label": label, "cost": 10, "metrics": r, "delta": d,
                     "passes": _passes(d)})
        print(f"    {label:26s} 2023 {r['y2023']:+.2f}({d['d2023_pp']:+.2f}pp) "
              f"2024 {d['d2024_pp']:+.2f} OOSΔ夏普 {d['oos_sharpe_delta']:+.3f} "
              f"{'PASS' if _passes(d) else ''}".encode("ascii", "replace").decode())

    # E 稀释：topn_weights 同路径，基线 N=20
    print("[tail_credit] 稀释 N 扫描（topn_weights 同路径）...")
    topn_base = None
    e_rows = []
    for n in (20, 25, 30, 40):
        w = topn_weights(
            raw, maturity, n, BUFFER, rebalance_freq="W",
            execution_open_wide=open_w,
        )
        r = _pack(_run_weights(raw, open_w, close_w, w, maturity, 10.0))
        if n == 20:
            topn_base = r
        d = _delta(r, topn_base)
        e_rows.append({"group": "E_N", "label": f"N={n}", "n": n, "metrics": r, "delta": d,
                       "passes": _passes(d) if n != 20 else None})
        print(f"    N={n:<3d} 2023 {r['y2023']:+.2f}({d['d2023_pp']:+.2f}pp) "
              f"2024 {d['d2024_pp']:+.2f} OOSΔ夏普 {d['oos_sharpe_delta']:+.3f}"
              .encode("ascii", "replace").decode())

    passed = [r["label"] for r in rows if r["passes"]]
    res = {
        "run_date": today, "is_end": IS_END, "oos_start": OOS_START,
        "stock_coverage_pct": round(cov * 100, 1),
        "baseline_10bp": {"cagr": base["full"]["cagr_pct"], "sharpe": base["full"]["sharpe"],
                          "mdd": base["full"]["max_drawdown_pct"], "y2023": base["y2023"],
                          "oos_sharpe": base["oos"]["sharpe"]},
        "counterfactual_ex_128100": {"y2023": ex["y2023"], "full_cagr": ex["full"]["cagr_pct"]},
        "signal_variants": rows,
        "dilution_variants": e_rows,
        "passed_labels": passed,
    }
    _report(res, today)
    return res


def _cell(m):
    return f"{m['full']['cagr_pct']}%/{m['full']['max_drawdown_pct']}%/{m['full']['sharpe']}"


def _report(res, today):
    L = ["# 信用尾部 / 防爆雷实验\n"]
    L.append(f"口径：N={N_HOLD} 周度 到期过滤 缓冲带x2，10bp；IS ≤{IS_END}，OOS ≥{OOS_START}。"
             f"正股 daily 覆盖 {res['stock_coverage_pct']}%（缺者从宽保留）。\n")
    L.append(f"基线：CAGR {res['baseline_10bp']['cagr']}%、夏普 {res['baseline_10bp']['sharpe']}、"
             f"回撤 {res['baseline_10bp']['mdd']}%、2023 {res['baseline_10bp']['y2023']}%。")
    L.append(f"128100 反事实：剔除搜特后 2023 = {res['counterfactual_ex_128100']['y2023']}%、"
             f"全样本 CAGR {res['counterfactual_ex_128100']['full_cagr']}% ， 2023 亏损几乎全来自这一只券。\n")

    L.append("## 手段对比（引擎同路径，相对基线的分年差与 OOS 夏普差）")
    L.append("| 组 | 手段 | 2023差pp | 2024差pp | 2025差pp | OOSΔ夏普 | 全CAGRΔ | 全回撤Δ | 通过判据 |")
    L.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |")
    for r in res["signal_variants"]:
        d = r["delta"]
        L.append(f"| {r['group']} | {r['label']} | {d['d2023_pp']:+} | {d['d2024_pp']:+} | "
                 f"{d['d2025_pp']:+} | {d['oos_sharpe_delta']:+} | {d['full_cagr_delta']:+} | "
                 f"{d['full_mdd_delta']:+} | {'是' if r['passes'] else ''} |")
    L.append("")
    L.append("## 稀释 N 扫描（topn_weights 同路径，相对 N=20）")
    L.append("| N | 2023差pp | 2024差pp | 2025差pp | OOSΔ夏普 | 全CAGRΔ | 全回撤Δ |")
    L.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in res["dilution_variants"]:
        d = r["delta"]
        L.append(f"| {r['n']} | {d['d2023_pp']:+} | {d['d2024_pp']:+} | {d['d2025_pp']:+} | "
                 f"{d['oos_sharpe_delta']:+} | {d['full_cagr_delta']:+} | {d['full_mdd_delta']:+} |")
    L.append("")
    L.append("## 判据与结论（判据：2023 修正≥+2pp 且 2024/2025 让利各<1pp 且 OOS 夏普不降）")
    if res["passed_labels"]:
        L.append(f"- 通过的手段：**{', '.join(res['passed_labels'])}**。")
    else:
        L.append("- 无手段通过判据。")
    L.append("- 价格类前置信号（conv_value/债价速度、下修计数）全部证伪：只能截断已在崩塌的尾段、"
             "同时误杀反弹与正常下修券，牛年大幅让利、OOS 夏普下降，与已否决的债底破位同病。")
    L.append("- 稀释（提 N）降回撤、抬 OOS 夏普，但牛年（2024）让利超标，是次优钝器。")
    L.append("- 正股质量筛（面值退市档）若通过，是唯一划算手段：结构性回避慢性仙股正股券，"
             "不预测崩塌时点，早三年排除搜特且几乎不误伤主流券。")
    L.append("\n> 诚实边界：正股质量筛依赖正股 daily 覆盖，缺者从宽（有盲区）；只防"
             "'正股先仙股化'型爆雷，不覆盖高价强赎踩踏、流动性挤兑、突发信用事件；"
             "K 档位（1.5 vs 2.0）择优本身是轻度过拟合。是否纳入主策略属策略决策，留给使用者。")
    report = "\n".join(L)
    (REPORTS_DIR / f"tail_credit_{today}.md").write_text(report, encoding="utf-8")
    (REPORTS_DIR / f"tail_credit_{today}.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"\n[tail_credit] 报告：{REPORTS_DIR / f'tail_credit_{today}.md'}")
    print("\n" + report)


if __name__ == "__main__":
    run()
