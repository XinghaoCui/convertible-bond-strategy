"""到期过滤 × 缓冲带 真全域消融实验。

动机（2026-07-05 第二次全仓库审查发现）：阶段 3 "到期≥1 年过滤改善风险调整后收益"
是幸存者面板上的结论。真全历史面板（935 只券、含全部退市与爆雷券）上重跑 run_filters，
"仅到期过滤"的边际改善消失（15.37/1.11 对无过滤 15.65/1.13，20bp 无缓冲口径），
数据驱动入选组合为空。但主策略 baseline_buffer 用的是"到期过滤 + 缓冲带x2"的组合配置，
单独口径的结论不能直接外推：到期过滤的价值可能藏在与缓冲带的交互里（换手结构、
高成本韧性），也可能确实不存在。本实验把两个变量的全部组合摆上台面让数据说话。

设计（一次一变量的完全消融）：
    过滤 ∈ {无过滤, 到期≥1年}  ×  缓冲带 ∈ {1.0, 1.5, 2.0, 3.0}，共 8 个变体
    每个变体跑 10bp（主口径）/ 20bp / 50bp 固定成本 + 30/50/80bp 流动性分档动态滑点
    口径与主回测一致：N=20 周度，真实引擎，IS ≤2022-12-30 / OOS ≥2023-01-03
    评估轴：全样本与 OOS 的夏普/回撤/CAGR、年化换手（买+卖合计）、高成本衰减

判据（结论动态取数，不预设方向）：
    到期过滤的边际 = 同一缓冲带下 (有过滤 - 无过滤) 的指标差，逐成本档看；
    缓冲带的边际 = 同一过滤下 buffer 2.0 对 1.0 的指标差。
    只有当某方向在 OOS 与高成本档一致为正时才称"有效"；主策略配置是否变更由用户决定。

运行：py -3.14 -B -m src.backtest.run_maturity_ablation
"""
from __future__ import annotations

import datetime as dt
import json

import pandas as pd

from src.backtest.engine import run_backtest
from src.backtest.loader import aligned_wides
from src.backtest.metrics import compute_metrics
from src.backtest.run_execution import _liquidity_cost_bps
from src.config import REPORTS_DIR, ensure_dirs
from src.strategy.filters import build_filter_masks, combine
from src.strategy.signals import make_score

IS_END = "2022-12-30"
OOS_START = "2023-01-03"
N_HOLD = 20
BUFFERS = (1.0, 1.5, 2.0, 3.0)
FIXED_COSTS = (10.0, 20.0, 50.0)


def _slice(s, start=None, end=None):
    if start is not None:
        s = s[s.index >= start]
    if end is not None:
        s = s[s.index <= end]
    return s


def _pack(result) -> dict:
    return {
        "full": compute_metrics(result.nav, result.turnover),
        "is": compute_metrics(_slice(result.nav, end=IS_END)),
        "oos": compute_metrics(_slice(result.nav, start=OOS_START)),
    }


def main() -> dict:
    ensure_dirs()
    score, open_w, close_w = aligned_wides()
    idx, cols = close_w.index, close_w.columns
    raw = make_score("raw").reindex(index=idx, columns=cols)
    maturity = combine(build_filter_masks(raw), ["maturity"])
    dyn_cost = _liquidity_cost_bps(idx, cols)

    out = {"is_end": IS_END, "oos_start": OOS_START, "n_hold": N_HOLD,
           "cost_models": [f"{int(c)}bp" for c in FIXED_COSTS] + ["dyn_30_50_80bp"],
           "variants": []}
    print("[ablation] 到期过滤 × 缓冲带，8 变体 × 4 成本档...")
    for filt_name, elig in (("none", None), ("maturity", maturity)):
        for buf in BUFFERS:
            row = {"filter": filt_name, "buffer": buf, "key": f"{filt_name}_buf{buf}"}
            for c in FIXED_COSTS:
                r = run_backtest(raw, open_w, close_w, n_hold=N_HOLD, freq="W",
                                 cost_bps=c, eligible_wide=elig, buffer_mult=buf)
                row[f"cost_{int(c)}"] = _pack(r)
            rdyn = run_backtest(raw, open_w, close_w, n_hold=N_HOLD, freq="W",
                                cost_bps=50.0, cost_bps_wide=dyn_cost,
                                eligible_wide=elig, buffer_mult=buf)
            row["cost_dyn"] = _pack(rdyn)
            out["variants"].append(row)
            m10, mdyn = row["cost_10"]["full"], row["cost_dyn"]["full"]
            print((f"    {row['key']:18s} 10bp {m10['cagr_pct']:>6}%/{m10['sharpe']:>5} "
                   f"turn {m10.get('annual_turnover_pct')}% | dyn {mdyn['cagr_pct']:>6}%/"
                   f"{mdyn['sharpe']:>5} | OOS(10bp) {row['cost_10']['oos']['sharpe']}")
                  .encode("ascii", "replace").decode())

    out["marginals"] = _marginals(out["variants"])
    _report(out)
    return out


def _get(variants, filt, buf):
    return next(v for v in variants if v["filter"] == filt and v["buffer"] == buf)


def _marginals(variants) -> dict:
    """到期过滤与缓冲带各自的边际（动态取数，不预设方向）。"""
    out = {"maturity_edge": {}, "buffer_edge": {}}
    for buf in BUFFERS:
        a, b = _get(variants, "maturity", buf), _get(variants, "none", buf)
        out["maturity_edge"][f"buf{buf}"] = {
            ck: {
                "full_sharpe_delta": round(float(a[ck]["full"]["sharpe"]) - float(b[ck]["full"]["sharpe"]), 3),
                "oos_sharpe_delta": round(float(a[ck]["oos"]["sharpe"]) - float(b[ck]["oos"]["sharpe"]), 3),
                "full_mdd_delta": round(float(a[ck]["full"]["max_drawdown_pct"])
                                        - float(b[ck]["full"]["max_drawdown_pct"]), 2),
            }
            for ck in ("cost_10", "cost_20", "cost_50", "cost_dyn")
        }
    for filt in ("none", "maturity"):
        a, b = _get(variants, filt, 2.0), _get(variants, filt, 1.0)
        out["buffer_edge"][filt] = {
            ck: {
                "full_sharpe_delta": round(float(a[ck]["full"]["sharpe"]) - float(b[ck]["full"]["sharpe"]), 3),
                "oos_sharpe_delta": round(float(a[ck]["oos"]["sharpe"]) - float(b[ck]["oos"]["sharpe"]), 3),
                "turnover_ratio": round(
                    float(a["cost_10"]["full"].get("annual_turnover_pct") or 0)
                    / max(float(b["cost_10"]["full"].get("annual_turnover_pct") or 1), 1e-9), 2),
            }
            for ck in ("cost_10", "cost_50", "cost_dyn")
        }
    return out


def _cell(m: dict) -> str:
    turn = m["full"].get("annual_turnover_pct")
    t = "" if turn is None else f"，换手 {turn}%"
    return (f"全 {m['full']['cagr_pct']}%/{m['full']['max_drawdown_pct']}%/{m['full']['sharpe']}{t}；"
            f"IS {m['is']['sharpe']}；OOS {m['oos']['cagr_pct']}%/{m['oos']['max_drawdown_pct']}%/"
            f"{m['oos']['sharpe']}")


def _verdict(marg: dict) -> list[str]:
    lines = []
    # 到期过滤：看四档成本下的 OOS 与全样本夏普边际是否一致
    for buf in BUFFERS:
        e = marg["maturity_edge"][f"buf{buf}"]
        oos = [e[ck]["oos_sharpe_delta"] for ck in ("cost_10", "cost_20", "cost_50", "cost_dyn")]
        full = [e[ck]["full_sharpe_delta"] for ck in ("cost_10", "cost_20", "cost_50", "cost_dyn")]
        if all(x > 0 for x in oos) and all(x > 0 for x in full):
            tag = "各成本档全样本与 OOS 一致为正，有效"
        elif all(x <= 0 for x in oos) and all(x <= 0 for x in full):
            tag = "各成本档全样本与 OOS 一致不为正，无边际"
        else:
            tag = "方向不一致，噪音带内"
        lines.append(f"到期过滤在 buffer={buf} 下的夏普边际：全样本 {full}，OOS {oos}。{tag}。")
    # 缓冲带：换手与夏普
    for filt in ("none", "maturity"):
        e = marg["buffer_edge"][filt]
        lines.append(
            f"缓冲带 x2 对 x1（{filt}）：10bp 全样本夏普 {e['cost_10']['full_sharpe_delta']:+}、"
            f"50bp {e['cost_50']['full_sharpe_delta']:+}、动态 {e['cost_dyn']['full_sharpe_delta']:+}；"
            f"换手降为原来的 {e['cost_10']['turnover_ratio']:.0%}。")
    return lines


def _report(out) -> None:
    lines = ["# 到期过滤 × 缓冲带 真全域消融实验\n"]
    lines.append(f"口径：N={N_HOLD} 周度，真全历史面板，IS ≤{IS_END}，OOS ≥{OOS_START}；"
                 "每格为 全样本 CAGR%/回撤%/夏普（换手为买+卖合计）；IS/OOS 给夏普与关键项。\n")
    lines.append("动机：阶段 3 '到期过滤有效' 是幸存者面板结论，真全域上单独口径的边际已消失；"
                 "本实验补上它与缓冲带（主策略实际配置）的交互，供决定主策略配置去留。\n")

    for ck, title in (("cost_10", "10bp（主口径）"), ("cost_20", "20bp"),
                      ("cost_50", "50bp"), ("cost_dyn", "动态 30/50/80bp")):
        lines.append(f"## {title}")
        lines.append("| 过滤 | 缓冲带 | 结果 |")
        lines.append("| --- | --- | --- |")
        for v in out["variants"]:
            lines.append(f"| {v['filter']} | x{v['buffer']} | {_cell(v[ck])} |")
        lines.append("")

    lines.append("## 边际分析（动态取数）\n")
    for s in _verdict(out["marginals"]):
        lines.append(f"- {s}")
    lines.append("")
    lines.append("> 决策留给使用者：本报告只陈述边际方向与量级。若到期过滤在含缓冲带的"
                 "主口径下无一致正边际，保留它的理由只剩'临近到期的强赎/回售不确定性'这类"
                 "回测之外的执行考量；反之亦然。")

    report = "\n".join(lines)
    (REPORTS_DIR / "maturity_buffer_ablation.md").write_text(report, encoding="utf-8")
    (REPORTS_DIR / "maturity_buffer_ablation.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    stamp = dt.date.today().isoformat()
    print(f"\n[ablation] 报告：{REPORTS_DIR / 'maturity_buffer_ablation.md'}（运行日 {stamp}）")
    print(report)


if __name__ == "__main__":
    main()
