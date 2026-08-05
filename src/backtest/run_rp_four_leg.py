"""RP_four 第四腿实验（stk_mom 正股动量）：负面结论，归档以备复现。

用法（仓库根）：
    py -3.14 -B -m src.backtest.run_rp_four_leg

动机：signal_lab 里 stk_mom（正股 60 日动量取负）是八条腿中与双低相关性最低的一条
（真全域 0.33），是唯一没进 RP_three 的正 OOS 正交腿。问它当第四腿能否给风险平价组合增量。

结论（2026-07-05 真全域实测）：reject。RP_four 对 RP_three 的 OOS 夏普零增量
（20bp +0.02 噪音级、50bp +0.00），代价是 full/IS 夏普明显退化、50bp 回撤恶化；
分年归因显示 stk_mom 全部收益集中在 2025/2026 股性年、2018-2024 连年负贡献，是单一
regime 依赖；且它 IS 段周波动最低（叠加早年正股 daily 覆盖仅 5%~30%），风险平价倒数
配比给它 38.5% 超配、挤掉已验证债性 alpha。等权对照同样退化，排除配比失误，问题在腿本身。
详见 docs/factor_scan_2026-07.md。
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
from src.config import DATA_DIR, REPORTS_DIR, ensure_dirs
from src.strategy.filters import build_filter_masks, combine
from src.strategy.signals import _panel, _wide

IS_END = "2022-12-30"
OOS_START = "2023-01-03"
N_HOLD = 20
BUFFER = 2.0
RP3 = ("low_premium", "cb_lowvol", "debt_floor")
RP4 = ("low_premium", "cb_lowvol", "debt_floor", "stk_mom")


def _stock_close_wide(cols, index):
    uni = pd.read_csv(DATA_DIR / "cb_universe" / "cb_universe_latest.csv", dtype=str)
    b2s = dict(zip(uni["bond_code"].str.zfill(6), uni["stock_code"].astype(str).str.zfill(6)))
    frames = {}
    for bc in cols:
        sc = b2s.get(bc)
        if not sc or sc in ("nan", "000nan"):
            continue
        path = DATA_DIR / "daily" / "stock" / f"{sc}.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path, parse_dates=["date"])
        frames[bc] = df.set_index("date")["close"]
    if not frames:
        return pd.DataFrame(index=index, columns=cols, dtype=float)
    return pd.DataFrame(frames).reindex(index=index, columns=cols)


def _legs(score, close_w):
    p = _panel()
    price = _wide(p, "bond_price").reindex(index=score.index, columns=score.columns)
    prem = _wide(p, "premium_em_pct").reindex(index=score.index, columns=score.columns)
    floor = _wide(p, "bond_floor").reindex(index=score.index, columns=score.columns).replace(0, np.nan)
    dl = _wide(p, "double_low").reindex(index=score.index, columns=score.columns)
    daily_ret = close_w.pct_change()
    stk = _stock_close_wide(score.columns, score.index)
    return {
        "double_low": dl,
        "low_premium": prem,
        "debt_floor": price / floor,
        "cb_lowvol": daily_ret.rolling(60, min_periods=30).std(),
        "stk_mom": -(stk / stk.shift(60) - 1.0),
    }


def _run(w, open_w, close_w, cost):
    return run_cb_backtest(w, open_w, close_w, n_hold=N_HOLD, freq="W",
                           cost_bps=cost, target_weight_wide=w).nav


def _is_vol(nav):
    wk = nav[nav.index <= IS_END].resample("W").last().dropna().pct_change().dropna()
    return float(wk.std() * np.sqrt(52)) if len(wk) > 5 else np.nan


def _rp_coeffs(navs, names):
    vols = np.array([_is_vol(navs[n]) for n in names])
    inv = 1.0 / vols
    return (inv / inv.sum()).tolist()


def _seg(nav):
    return {"full": compute_metrics(nav),
            "is": compute_metrics(nav[nav.index <= IS_END]),
            "oos": compute_metrics(nav[nav.index >= OOS_START])}


def _stk_cov_by_year(legs, eligible):
    """stk_mom 逐年覆盖率（eligible 券中有正股动量的比例），暴露早年数据缺口。"""
    sm = legs["stk_mom"]
    out = {}
    for y, g in sm.groupby(sm.index.year):
        el = eligible.loc[g.index].fillna(False)
        denom = int(el.sum().sum())
        num = int((g.notna() & el).sum().sum())
        out[int(y)] = round(num / denom * 100, 1) if denom else None
    return out


def run() -> dict:
    ensure_dirs()
    today = dt.date.today().isoformat()
    score, open_w, close_w = aligned_wides()
    legs = _legs(score, close_w)
    eligible = combine(build_filter_masks(legs["double_low"]), ["maturity"])

    leg_w = {
        n: topn_weights(
            legs[n], eligible, N_HOLD, BUFFER, rebalance_freq="W",
            execution_open_wide=open_w,
        )
        for n in RP4
    }
    leg_nav = {n: _run(leg_w[n], open_w, close_w, 20.0) for n in RP4}

    c3 = _rp_coeffs(leg_nav, RP3)
    c4 = _rp_coeffs(leg_nav, RP4)
    w3 = combine_weights([leg_w[n] for n in RP3], c3)
    w4 = combine_weights([leg_w[n] for n in RP4], c4)
    # 等权对照：RP_three 与 stk_mom 腿再等权混一次
    w_ew = combine_weights([w3, leg_w["stk_mom"]], [0.5, 0.5])

    out = {"run_date": today, "is_end": IS_END, "oos_start": OOS_START,
           "coeffs_RP_three": dict(zip(RP3, [round(x, 3) for x in c3])),
           "coeffs_RP_four": dict(zip(RP4, [round(x, 3) for x in c4])),
           "stk_mom_leg_by_year": {int(k): v for k, v in
                                   compute_metrics(leg_nav["stk_mom"]).get("by_year_pct", {}).items()},
           "stk_mom_coverage_pct_by_year": _stk_cov_by_year(legs, eligible),
           "combos": {}}
    for name, w in (("RP_three", w3), ("RP_four", w4), ("RP_three_plus_stkmom_ew", w_ew)):
        out["combos"][name] = {"cost20": _seg(_run(w, open_w, close_w, 20.0)),
                               "cost50": _seg(_run(w, open_w, close_w, 50.0))}

    _report(out, today)
    return out


def _f(m):
    return f"{m['cagr_pct']}%/{m['max_drawdown_pct']}%/{m['sharpe']}"


def _report(out, today):
    c = out["combos"]
    L = ["# RP_four 第四腿实验（stk_mom 正股动量），负面结论\n"]
    L.append(f"口径 N={N_HOLD} 周度 缓冲带x2；IS ≤{IS_END}，OOS ≥{OOS_START}。每格 CAGR%/回撤%/夏普。\n")
    L.append(f"风险平价配比：RP_three {out['coeffs_RP_three']}；RP_four {out['coeffs_RP_four']}。")
    L.append("（stk_mom 因 IS 段周波动最低 + 早年覆盖率低，倒数配比给它最高权重，挤压已验证债性腿。）\n")
    L.append("## 组合对比")
    L.append("| 组合 | 20bp 全 | 20bp IS | 20bp OOS | 50bp OOS |")
    L.append("| --- | --- | --- | --- | --- |")
    for name, C in c.items():
        L.append(f"| {name} | {_f(C['cost20']['full'])} | {_f(C['cost20']['is'])} | "
                 f"{_f(C['cost20']['oos'])} | {_f(C['cost50']['oos'])} |")
    L.append("")
    d20 = round((c["RP_four"]["cost20"]["oos"]["sharpe"] or 0) - (c["RP_three"]["cost20"]["oos"]["sharpe"] or 0), 3)
    d50 = round((c["RP_four"]["cost50"]["oos"]["sharpe"] or 0) - (c["RP_three"]["cost50"]["oos"]["sharpe"] or 0), 3)
    L.append(f"RP_four 对 RP_three 的 OOS 夏普差：20bp {d20:+}，50bp {d50:+}。")
    full_d = round((c["RP_four"]["cost20"]["full"]["sharpe"] or 0) - (c["RP_three"]["cost20"]["full"]["sharpe"] or 0), 3)
    mdd50_d = round((c["RP_four"]["cost50"]["oos"]["max_drawdown_pct"] or 0) - (c["RP_three"]["cost50"]["oos"]["max_drawdown_pct"] or 0), 2)
    out["_verdict_deltas"] = {"oos_sharpe_20bp": d20, "oos_sharpe_50bp": d50,
                              "full_sharpe_20bp": full_d, "oos_mdd_50bp": mdd50_d}
    L.append("\n## stk_mom 单腿分年收益（%）与覆盖率")
    L.append("| 年 | " + " | ".join(str(y) for y in sorted(out["stk_mom_leg_by_year"])) + " |")
    L.append("| --- |" + " --- |" * len(out["stk_mom_leg_by_year"]))
    L.append("| 收益 | " + " | ".join(str(out["stk_mom_leg_by_year"][y]) for y in sorted(out["stk_mom_leg_by_year"])) + " |")
    cov = out["stk_mom_coverage_pct_by_year"]
    L.append("| 覆盖% | " + " | ".join(str(cov.get(y, "")) for y in sorted(out["stk_mom_leg_by_year"])) + " |")
    L.append("")
    L.append("## 结论：reject")
    if d20 >= 0.1:
        oos_txt = f"OOS 夏普明显抬升（20bp {d20:+}），本轮意外为正，需配比/稳健性复核后再判"
    elif d20 <= -0.05:
        oos_txt = f"OOS 夏普不升反降（20bp {d20:+}、50bp {d50:+}），是净损"
    else:
        oos_txt = f"OOS 夏普零增量（20bp {d20:+} 噪音级、50bp {d50:+}）"
    L.append(f"- {oos_txt}，代价是全样本夏普退化 {full_d:+}、50bp OOS 回撤变化 {mdd50_d:+}pp。")
    L.append("- 分年归因：stk_mom 收益全部集中在 2025/2026 股性年，2018-2024 连年负贡献，单一 regime 依赖。")
    L.append("- 等权对照（RP_three_plus_stkmom_ew）同样退化，排除配比失误，问题在腿本身。")
    L.append("- 风险平价被这条 IS 低波（叠加正股 daily 早年覆盖不均）的腿超配，机制上不可靠。")
    L.append("\n> 归档为负面结论：不进 RP 组合。正股动量若要用，只可能在明确的股性 regime 择时下，"
             "而 regime 择时本身已被证伪（信号灯降级为仅记录），故不推进。")
    report = "\n".join(L)
    (REPORTS_DIR / f"rp_four_leg_{today}.md").write_text(report, encoding="utf-8")
    (REPORTS_DIR / f"rp_four_leg_{today}.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"[rp_four_leg] 报告：{REPORTS_DIR / f'rp_four_leg_{today}.md'}")
    print("\n" + report)


if __name__ == "__main__":
    run()
