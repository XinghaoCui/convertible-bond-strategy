"""主策略组合层重验：双低与既有防御腿的收益/风险前沿。

用法（仓库根）：
    py -3.14 -B -m src.backtest.run_main_combo

动机（2026-07-05）：主策略是单信号（双低）轮动，配权层已证伪封板。组合层唯一未在
主策略上正面测过的方向是"双低 + 最强防御腿 cb_lowvol（低波）"，cb_lowvol 单腿样本外
夏普 1.08、回撤仅 -9%，与双低相关仅 0.67，是又强又不重叠的一条。本实验把双低与
cb_lowvol/债底/振幅/RP_three 的若干组合摆到同一收益风险前沿上比较。

2026-07-27 审查发现，旧 target-weight 组合的缓冲带在非调仓日也更新 prev，周频结果
受周中从未成交的假想名单污染。本脚本现在只在真实周频信号日更新缓冲带，并重新报告
2023-2024、2025+ 两段；本文档顶部的旧历史数字不得继续引用。

口径：全部同 eligible=到期过滤+正股质量筛、缓冲带x2、target-weight 路径。历史公司行为
现金时间线不完整，所以横向研究显式采用过去信息可得、但不可执行的 stale_mark_to_cash
敏感性代理；不能把这里的数字与旧仪表盘 19.11/1.47 直接比较。IS ≤2022-12-30 /
OOS ≥2023-01-03。
"""
from __future__ import annotations

import datetime as dt
import json

import numpy as np
import pandas as pd

from src.backtest.loader import aligned_wides
from src.backtest.metrics import anchored_nav_slice, compute_metrics
from src.backtest.portfolio import combine_target_builders, topn_target_builder
from src.backtest.runner import run_cb_backtest
from src.config import REPORTS_DIR, ensure_dirs
from src.strategy.filters import main_strategy_eligible
from src.strategy.multi_leg import (
    build_dl_rp_blend_target_builder,
    build_rp_three_target_builder,
    leg_signals,
)
from src.strategy.signals import deep_value_signal, make_score

IS_END = "2022-12-30"
OOS_START = "2023-01-03"
N_HOLD = 20
BUFFER = 2.0


def _seg(nav):
    return {"full": compute_metrics(nav),
            "is": compute_metrics(
                anchored_nav_slice(nav, end=IS_END),
            ),
            "oos": compute_metrics(
                anchored_nav_slice(nav, start=OOS_START),
            ),
            "years_2023_2024": compute_metrics(
                anchored_nav_slice(
                    nav, start=OOS_START, end="2024-12-31",
                ),
            ),
            "from_2025": compute_metrics(
                anchored_nav_slice(nav, start="2025-01-01"),
            )}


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

    leg_builders = {
        n: topn_target_builder(legs[n], eligible, N_HOLD, BUFFER)
        for n in ("double_low", "low_premium", "cb_lowvol", "debt_floor")
    }

    def nav(builder, cost):
        return run_cb_backtest(raw, open_w, close_w, n_hold=N_HOLD, freq="W",
                               cost_bps=cost, target_weight_builder=builder,
                               terminal_value_policy="stale_mark_to_cash").nav

    leg_nav = {n: nav(builder, 20.0) for n, builder in leg_builders.items()}

    def rp(names):
        v = np.array([_is_vol(leg_nav[n]) for n in names])
        inv = 1.0 / v
        return (inv / inv.sum()).tolist()

    rp3_coeffs = rp(["low_premium", "cb_lowvol", "debt_floor"])
    rp3 = build_rp_three_target_builder(
        legs, eligible, coeffs=rp3_coeffs,
        n_hold=N_HOLD, buffer_mult=BUFFER,
    )
    dv_builder = topn_target_builder(
        deep_value_signal(score.index, score.columns), eligible, N_HOLD, BUFFER,
    )
    variants = {
        "双低单腿(对照)": leg_builders["double_low"],
        "双低70+低波30": combine_target_builders(
            [leg_builders["double_low"], leg_builders["cb_lowvol"]], [0.7, 0.3],
        ),
        "RP_three单独": rp3,
        "双低50+RP_three50": build_dl_rp_blend_target_builder(
            raw, legs, eligible, dl_weight=0.5, n_hold=N_HOLD,
            buffer_mult=BUFFER, coeffs=rp3_coeffs,
        ),
        "双低50+深度价值50": combine_target_builders(
            [leg_builders["double_low"], dv_builder], [0.5, 0.5],
        ),
        "双低60+深度价值40": combine_target_builders(
            [leg_builders["double_low"], dv_builder], [0.6, 0.4],
        ),
        "双低+低波 固定逆波动率": combine_target_builders(
            [leg_builders["double_low"], leg_builders["cb_lowvol"]],
            rp(["double_low", "cb_lowvol"]),
        ),
        "双低+低波+债底 固定逆波动率": combine_target_builders(
            [leg_builders["double_low"], leg_builders["cb_lowvol"],
             leg_builders["debt_floor"]],
            rp(["double_low", "cb_lowvol", "debt_floor"])),
    }

    rows = []
    print("[main_combo] 组合收益风险前沿（同 eligible=到期+正股质量筛, target-weight 路径）...")
    for tag, builder in variants.items():
        s20 = _seg(nav(builder, 20.0))
        s50 = _seg(nav(builder, 50.0))
        rows.append({"label": tag, "cost20": s20, "cost50_oos_sharpe": s50["oos"]["sharpe"]})
        f, o = s20["full"], s20["oos"]
        print(f"    {tag:22s} 20bp 全 {f['cagr_pct']:>6}/{f['max_drawdown_pct']:>7}/{f['sharpe']:>5} "
              f"OOS {o['cagr_pct']:>6}/{o['max_drawdown_pct']:>7}/{o['sharpe']:>5} 50bpOOS {s50['oos']['sharpe']}"
              .encode("ascii", "replace").decode())

    res = {
        "run_date": today,
        "is_end": IS_END,
        "oos_start": OOS_START,
        "buffer_semantics": "prev updates on weekly signal dates only",
        "terminal_value_semantics": (
            "stale_mark_to_cash is a non-executable, past-only research "
            "sensitivity proxy; default executable semantics freeze stale positions"
        ),
        "rp_three_inverse_vol_coeffs": dict(
            zip(("low_premium", "cb_lowvol", "debt_floor"), rp3_coeffs),
        ),
        "variants": rows,
    }
    _report(res, today)
    return res


def _report(res, today):
    L = ["# 主策略既有组合重验：周频缓冲修复后\n"]
    L.append("口径：N=20 周度、主策略过滤、缓冲x2、下一交易日开盘；"
             "target-weight 的 prev 只在周频信号日更新。20bp 为主结果，50bp 为压力测试。"
             f"系数只用 IS ≤{IS_END} 的周收益波动倒数估计；2023+ 是系数样本外，但因项目"
             "过去已经反复查看该阶段，不能再称为发现层面的纯样本外。长期缺价显式采用"
             "`stale_mark_to_cash` 研究敏感性代理：只用当时已知旧收盘，但并非现实可成交价；"
             "正式可执行语义仍冻结持仓。\n")
    coeff = res["rp_three_inverse_vol_coeffs"]
    L.append("RP_three 固定逆波动率配比："
             + " / ".join(f"{k}={v:.4f}" for k, v in coeff.items()) + "。\n")
    L.append("| 组合 | 全CAGR | 全回撤 | 全夏普 | 2023-24夏普 | 2025+夏普 | 2023+夏普 | 50bp 2023+夏普 |")
    L.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for r in res["variants"]:
        f, o = r["cost20"]["full"], r["cost20"]["oos"]
        early = r["cost20"]["years_2023_2024"]
        recent = r["cost20"]["from_2025"]
        L.append(
            f"| {r['label']} | {f['cagr_pct']}% | {f['max_drawdown_pct']}% | {f['sharpe']} | "
            f"{early['sharpe']} | {recent['sharpe']} | {o['sharpe']} | "
            f"{r['cost50_oos_sharpe']} |"
        )
    L.append("")
    L.append("## 结论")
    baseline = next(r for r in res["variants"] if r["label"] == "双低单腿(对照)")
    base_oos = baseline["cost20"]["oos"]
    base_recent = baseline["cost20"]["from_2025"]
    ranked = sorted(
        res["variants"],
        key=lambda row: row["cost20"]["oos"].get("sharpe") or -999,
        reverse=True,
    )
    best = ranked[0]
    L.append(
        f"- 历史 2023+ 夏普最高的是 **{best['label']}**："
        f"{best['cost20']['oos']['sharpe']}，双低对照为 {base_oos['sharpe']}。"
    )
    L.append(
        f"- 双低对照 2025+ 夏普为 {base_recent['sharpe']}；任何候选若只靠 2023-2024 "
        "抬高总段结果、到 2025+ 反转，都不能晋级。"
    )
    L.append("- 这是既有候选的修错重验，不新增权重搜索，也不据本表改主策略或纸面盘；"
             "是否保留只能结合两段稳定性、50bp 压力和未来纸面证据。")
    report = "\n".join(L)
    (REPORTS_DIR / f"main_combo_{today}.md").write_text(report, encoding="utf-8")
    (REPORTS_DIR / f"main_combo_{today}.json").write_text(
        json.dumps(res, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"\n[main_combo] 报告：{REPORTS_DIR / f'main_combo_{today}.md'}")


if __name__ == "__main__":
    run()
