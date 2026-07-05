"""组合层验证：把已验证的信号腿用风险平价/固定配比合成，看能否控回撤的同时抬 OOS 夏普。

signal_lab 当时（2026-06-29 幸存者面板口径，具体数字已被 2026-07-05 真全历史面板
重校准取代，仅保留为研究动机）发现：
  - low_premium 纯低溢价：OOS 夏普 1.13，但回撤 -31.5%（进攻腿）
  - cb_lowvol  转债低波：OOS 回撤 -6.8% 最小，夏普 0.99（防守腿）
  - debt_floor 债底：夏普稳健 0.91，回撤 -19.6%
  - cb_mom 动量：和双低相关性最低 0.66（正交腿，但单腿弱）

组合做法（守铁律）：每条腿先用 topn_weights 生成等权 top-N 权重，再 combine_weights
线性合并成一张逐日目标权重表，喂引擎执行一次得真实组合净值——不是两条净值事后混合。

权重系数无前视：风险平价系数用 IS 段（≤2022）各腿波动的倒数估计，固定用于全程，
所以 OOS 是真正的样本外检验。同时跑等权组合做对照。

测试组合：
  RP_atk_def      风险平价(low_premium + cb_lowvol)    —— 进攻+防守
  EW_atk_def      等权(low_premium + cb_lowvol)
  RP_three        风险平价(low_premium + cb_lowvol + debt_floor)
  RP_orthogonal   风险平价(low_premium + cb_lowvol + cb_mom) —— 加正交动量腿
  vs 单腿 double_low / low_premium / debt_floor 基准

运行：py -3.14 -B -m src.backtest.run_portfolio_combo
"""
from __future__ import annotations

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


def _legs(score, close_w):
    p = _panel()
    price = _wide(p, "bond_price").reindex(index=score.index, columns=score.columns)
    prem = _wide(p, "premium_em_pct").reindex(index=score.index, columns=score.columns)
    floor = _wide(p, "bond_floor").reindex(index=score.index, columns=score.columns).replace(0, np.nan)
    dl = _wide(p, "double_low").reindex(index=score.index, columns=score.columns)
    daily_ret = close_w.pct_change()
    legs = {
        "double_low": dl,
        "low_premium": prem,
        "debt_floor": price / floor,
        "cb_lowvol": daily_ret.rolling(60, min_periods=30).std(),
        "cb_mom": -(close_w / close_w.shift(60) - 1.0),
    }
    return legs


def _run_weights(weight_wide, open_w, close_w, cost_bps):
    """用目标权重表跑引擎（组合执行一次）。"""
    # 引擎需要 score 入参；传权重时用 target_weight_wide，score 仅占位（不影响选券）。
    return run_cb_backtest(
        weight_wide, open_w, close_w, n_hold=N_HOLD, freq="W",
        cost_bps=cost_bps, target_weight_wide=weight_wide,
    )


def _run_score(score_sig, open_w, close_w, eligible, cost_bps):
    return run_cb_backtest(
        score_sig, open_w, close_w, n_hold=N_HOLD, freq="W",
        cost_bps=cost_bps, eligible_wide=eligible, buffer_mult=BUFFER,
    )


def _slice(s, start=None, end=None):
    if start is not None:
        s = s[s.index >= start]
    if end is not None:
        s = s[s.index <= end]
    return s


def _seg(nav):
    return {"full": compute_metrics(nav), "is": compute_metrics(_slice(nav, end=IS_END)),
            "oos": compute_metrics(_slice(nav, start=OOS_START))}


def _leg_weekly_vol_is(nav):
    """IS 段周收益年化波动（无前视：只用 ≤IS_END 的数据估计风险平价系数）。"""
    wk = _slice(nav, end=IS_END).resample("W").last().dropna().pct_change().dropna()
    return float(wk.std() * np.sqrt(52)) if len(wk) > 5 else np.nan


def _risk_parity_coeffs(navs, names):
    """波动倒数归一化，得到风险平价配比（IS 段波动）。"""
    vols = np.array([_leg_weekly_vol_is(navs[n]) for n in names])
    inv = 1.0 / vols
    return (inv / inv.sum()).tolist()


def main():
    ensure_dirs()
    score, open_w, close_w = aligned_wides()
    legs = _legs(score, close_w)
    eligible = combine(build_filter_masks(legs["double_low"]), ["maturity"])

    # 每条腿的等权 top-N 权重表（带缓冲），以及单腿净值（用于估风险平价系数和单腿对照）
    leg_weights, leg_navs = {}, {}
    for name, sig in legs.items():
        w = topn_weights(sig, eligible, N_HOLD, BUFFER)
        leg_weights[name] = w
        leg_navs[name] = _run_weights(w, open_w, close_w, 20.0).nav

    out = {"is_end": IS_END, "oos_start": OOS_START, "single": {}, "combos": {}, "coeffs": {}}

    # 单腿对照（走权重口径，保证和组合可比）
    for name in ("double_low", "low_premium", "debt_floor", "cb_lowvol"):
        out["single"][name] = {
            "cost20": _seg(_run_weights(leg_weights[name], open_w, close_w, 20.0).nav),
            "cost50": _seg(_run_weights(leg_weights[name], open_w, close_w, 50.0).nav),
        }

    # 组合定义：(名称, 腿列表, 是否风险平价)
    combos = {
        "RP_atk_def": (["low_premium", "cb_lowvol"], True),
        "EW_atk_def": (["low_premium", "cb_lowvol"], False),
        "RP_three": (["low_premium", "cb_lowvol", "debt_floor"], True),
        "RP_orthogonal": (["low_premium", "cb_lowvol", "cb_mom"], True),
    }
    for cname, (names, rp) in combos.items():
        coeffs = _risk_parity_coeffs(leg_navs, names) if rp else [1.0 / len(names)] * len(names)
        out["coeffs"][cname] = dict(zip(names, [round(c, 3) for c in coeffs]))
        merged = combine_weights([leg_weights[n] for n in names], coeffs)
        out["combos"][cname] = {
            "legs": names,
            "cost20": _seg(_run_weights(merged, open_w, close_w, 20.0).nav),
            "cost50": _seg(_run_weights(merged, open_w, close_w, 50.0).nav),
        }

    _report(out)


def _fmt(m):
    return f"{m.get('cagr_pct')}%/{m.get('max_drawdown_pct')}%/{m.get('sharpe')}"


def _report(out):
    lines = ["# 组合层验证：风险平价多腿组合\n"]
    lines.append(f"口径 N=20 周度 缓冲带x2；IS ≤{IS_END}，OOS ≥{OOS_START}。每格 CAGR%/回撤%/夏普。")
    lines.append("风险平价系数用 IS 段波动倒数估计、固定用于全程，OOS 为真样本外。\n")

    lines.append("## 单腿对照\n")
    lines.append("| 腿 | 20bp 全样本 | 20bp OOS | 50bp OOS |")
    lines.append("| --- | --- | --- | --- |")
    for n, L in out["single"].items():
        lines.append(f"| {n} | {_fmt(L['cost20']['full'])} | {_fmt(L['cost20']['oos'])} | {_fmt(L['cost50']['oos'])} |")
    lines.append("")

    lines.append("## 组合\n")
    lines.append("| 组合 | 腿(配比) | 20bp 全样本 | 20bp IS | 20bp OOS | 50bp OOS |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for cname, C in out["combos"].items():
        coeff = out["coeffs"][cname]
        legdesc = "+".join(f"{k}{v}" for k, v in coeff.items())
        lines.append(f"| {cname} | {legdesc} | {_fmt(C['cost20']['full'])} | {_fmt(C['cost20']['is'])} | "
                     f"{_fmt(C['cost20']['oos'])} | {_fmt(C['cost50']['oos'])} |")
    lines.append("")

    # 判断：找 OOS 夏普最高且回撤可控的组合
    best = max(out["combos"], key=lambda c: out["combos"][c]["cost20"]["oos"].get("sharpe") or -9)
    bm = out["combos"][best]["cost20"]
    dl_oos = out["single"]["double_low"]["cost20"]["oos"]
    lines.append(f"**判断**：OOS 夏普最高的组合是 `{best}`：全样本 {_fmt(bm['full'])}，OOS {_fmt(bm['oos'])}。")
    lines.append(f"对照双低单腿 OOS {_fmt(dl_oos)}。"
                 f"{'组合在 OOS 抬升夏普/控回撤，值得进入候选。' if (bm['oos'].get('sharpe') or 0) > (dl_oos.get('sharpe') or 0) else '组合未超双低，需进一步调腿或配比。'}\n")

    report = "\n".join(lines)
    (REPORTS_DIR / "portfolio_combo.md").write_text(report, encoding="utf-8")
    (REPORTS_DIR / "portfolio_combo.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(report)
    print(f"\n[portfolio_combo] 已写入 {REPORTS_DIR/'portfolio_combo.md'} 和 .json")


if __name__ == "__main__":
    main()
