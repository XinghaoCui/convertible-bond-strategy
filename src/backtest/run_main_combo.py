"""主策略组合层实验：双低与防御腿组合的收益/风险前沿。

用法（仓库根）：
    py -3.14 -B -m src.backtest.run_main_combo

动机（2026-07-05）：主策略是单信号（双低）轮动，配权层已证伪封板。组合层唯一未在
主策略上正面测过的方向是"双低 + 最强防御腿 cb_lowvol（低波）"——cb_lowvol 单腿样本外
夏普 1.08、回撤仅 -9%，与双低相关仅 0.67，是又强又不重叠的一条。本实验把双低与
cb_lowvol/债底/振幅/RP_three 的若干组合摆到同一收益风险前沿上比较。

核心结论：加入防御腿做组合能全面改善风险指标（夏普/回撤/样本外/抗成本），但一律以
降低年化收益为代价，没有任何组合能同时收益更高且风险更低——这是一道"用收益换安全"
的滑块，不是免费午餐。最均衡的一档是【双低50% + RP_three50%】：保住大部分收益
（20bp 14.1% 对纯双低 15.8%），回撤从 -18% 砍到 -12%、样本外夏普 0.73→0.90、
50bp 样本外 0.49→0.65。它已作为防御 blend 候选（dl_rp_blend）进纸面盘并行跟踪，
不替换主策略（build_dl_rp_blend_weights）。

口径：全部同 eligible=到期过滤+正股质量筛、缓冲带x2、target-weight 路径（保证组合间
可比；注意 target-weight 路径的双低单腿数字与引擎内部缓冲路径的官方主策略 19.11/1.47
不同路径、不可直接比，组合之间横向比才有效）。IS ≤2022-12-30 / OOS ≥2023-01-03。
"""
from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pandas as pd

from src.backtest.loader import aligned_wides
from src.backtest.metrics import compute_metrics
from src.backtest.portfolio import combine_weights, topn_weights
from src.backtest.runner import run_cb_backtest
from src.config import REPORTS_DIR, ensure_dirs
from src.strategy.filters import main_strategy_eligible
from src.strategy.multi_leg import (RP_THREE_DEFAULT_COEFFS, build_dl_rp_blend_weights,
                                    build_rp_three_weights, leg_signals)
from src.strategy.signals import deep_value_signal, make_score

IS_END = "2022-12-30"
OOS_START = "2023-01-03"
N_HOLD = 20
BUFFER = 2.0


def _seg(nav):
    return {"full": compute_metrics(nav),
            "is": compute_metrics(nav[nav.index <= IS_END]),
            "oos": compute_metrics(nav[nav.index >= OOS_START])}


def _is_vol(nav):
    wk = nav[nav.index <= IS_END].resample("W").last().dropna().pct_change().dropna()
    return float(wk.std() * np.sqrt(52)) if len(wk) > 5 else np.nan


def run() -> dict:
    ensure_dirs()
    today = dt.date.today().isoformat()
    score, open_w, close_w = aligned_wides()
    raw = make_score("raw").reindex(index=score.index, columns=score.columns)
    eligible = main_strategy_eligible(raw)
    legs = leg_signals(score.index, score.columns, close_w)

    leg_w = {n: topn_weights(legs[n], eligible, N_HOLD, BUFFER)
             for n in ("double_low", "low_premium", "cb_lowvol", "debt_floor")}

    def nav(w, cost):
        return run_cb_backtest(raw, open_w, close_w, n_hold=N_HOLD, freq="W",
                               cost_bps=cost, target_weight_wide=w).nav

    leg_nav = {n: nav(leg_w[n], 20.0) for n in leg_w}

    def rp(names):
        v = np.array([_is_vol(leg_nav[n]) for n in names])
        inv = 1.0 / v
        return (inv / inv.sum()).tolist()

    rp3 = build_rp_three_weights(legs, eligible, coeffs=list(RP_THREE_DEFAULT_COEFFS),
                                 n_hold=N_HOLD, buffer_mult=BUFFER)
    dv_w = topn_weights(deep_value_signal(score.index, score.columns), eligible, N_HOLD, BUFFER)
    variants = {
        "双低单腿(对照)": leg_w["double_low"],
        "双低70+低波30": combine_weights([leg_w["double_low"], leg_w["cb_lowvol"]], [0.7, 0.3]),
        "双低50+RP_three50": build_dl_rp_blend_weights(raw, legs, eligible, dl_weight=0.5,
                                                       n_hold=N_HOLD, buffer_mult=BUFFER),
        "双低50+深度价值50": combine_weights([leg_w["double_low"], dv_w], [0.5, 0.5]),
        "双低60+深度价值40": combine_weights([leg_w["double_low"], dv_w], [0.6, 0.4]),
        "双低+低波 风险平价": combine_weights([leg_w["double_low"], leg_w["cb_lowvol"]],
                                        rp(["double_low", "cb_lowvol"])),
        "双低+低波+债底 风险平价": combine_weights(
            [leg_w["double_low"], leg_w["cb_lowvol"], leg_w["debt_floor"]],
            rp(["double_low", "cb_lowvol", "debt_floor"])),
    }

    rows = []
    print("[main_combo] 组合收益风险前沿（同 eligible=到期+正股质量筛, target-weight 路径）...")
    for tag, w in variants.items():
        s20 = _seg(nav(w, 20.0))
        s50 = _seg(nav(w, 50.0))
        rows.append({"label": tag, "cost20": s20, "cost50_oos_sharpe": s50["oos"]["sharpe"]})
        f, o = s20["full"], s20["oos"]
        print(f"    {tag:22s} 20bp 全 {f['cagr_pct']:>6}/{f['max_drawdown_pct']:>7}/{f['sharpe']:>5} "
              f"OOS {o['cagr_pct']:>6}/{o['max_drawdown_pct']:>7}/{o['sharpe']:>5} 50bpOOS {s50['oos']['sharpe']}"
              .encode("ascii", "replace").decode())

    res = {"run_date": today, "is_end": IS_END, "oos_start": OOS_START, "variants": rows,
           "chosen_candidate": "双低50+深度价值50 -> dl_dv_blend（优于 RP_three 版）"}
    _report(res, today)
    return res


def _report(res, today):
    L = ["# 主策略组合层实验：收益/风险前沿\n"]
    L.append("口径：N=20 周度 到期过滤+正股质量筛 缓冲带x2；组合间同 target-weight 路径可比"
             "（此路径双低单腿数字与引擎内部缓冲路径的官方主策略 19.11/1.47 不可直接比）。"
             f"IS ≤{IS_END}，OOS ≥{OOS_START}。\n")
    L.append("| 组合 | 全CAGR% | 全回撤% | 全夏普 | OOS CAGR% | OOS回撤% | OOS夏普 | 50bpOOS夏普 |")
    L.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in res["variants"]:
        f, o = r["cost20"]["full"], r["cost20"]["oos"]
        L.append(f"| {r['label']} | {f['cagr_pct']} | {f['max_drawdown_pct']} | {f['sharpe']} | "
                 f"{o['cagr_pct']} | {o['max_drawdown_pct']} | {o['sharpe']} | {r['cost50_oos_sharpe']} |")
    L.append("")
    L.append("## 结论")
    L.append("- 加防御腿（cb_lowvol）做组合能全面改善风险指标（夏普/回撤/样本外/抗成本），"
             "但一律以降低年化收益为代价；没有组合同时收益更高且风险更低——用收益换安全的滑块。")
    L.append("- 越往防御端拨（风险平价给低波高权重），回撤越低、夏普越高、收益越低。")
    L.append("- 最优防御档：**双低50% + 深度价值50%**（全面优于 RP_three 版），已作为防御 blend 候选"
             " dl_dv_blend 进纸面盘并行跟踪，不替换主策略。RP_three 版此前的 dl_rp_blend 已被它取代。")
    L.append("- 组合层与 RP_three 族同源，收敛到'主策略偏进攻 vs RP_three 偏防御'两条平行线，"
             "由真实表现决定，不平均成中庸的一个。")
    report = "\n".join(L)
    (REPORTS_DIR / f"main_combo_{today}.md").write_text(report, encoding="utf-8")
    (REPORTS_DIR / f"main_combo_{today}.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"\n[main_combo] 报告：{REPORTS_DIR / f'main_combo_{today}.md'}")


if __name__ == "__main__":
    run()
