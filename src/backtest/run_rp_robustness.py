"""RP_three 稳健性检验：坐实"进攻+防守+债底风险平价组合"的 OOS 优势是否稳健。

portfolio_combo 当时（2026-06-29 幸存者面板口径）发现 RP_three OOS 夏普 1.21、回撤 -12.6%、
50bp 韧性也好，全面优于双低，但 IS 仅 0.58。注意：2026-07-05 真全历史面板重校准后这些
具体数字作废（新口径 IS 1.79 / OOS 0.96，优势缩小但方向仍在），当前有效数字以
reports/ 下最新一轮 JSON 与 multi_leg.py 头注为准；本段仅保留为研究动机的历史记录。
上线候选前必须验证：OOS 优势不是单一参数/单一年份碰巧。

四个维度（全部走真实引擎、真实成交口径）：
  1. 参数敏感性：N ∈ {15,20,25,30}，buffer ∈ {1.0,1.5,2.0,2.5}
  2. 配比鲁棒性：风险平价 vs 等权 vs ±30% 随机扰动配比（看夏普分布带宽）
  3. 分年归因：组合逐年收益，看 OOS 是否依赖单一年份
  4. 滚动子区间：3 年滚动窗口的夏普序列，看稳定性

运行：py -3.14 -B -m src.backtest.run_rp_robustness
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.backtest.loader import aligned_wides
from src.backtest.metrics import _by_year, compute_metrics
from src.backtest.portfolio import combine_weights, topn_weights
from src.backtest.runner import run_cb_backtest
from src.config import REPORTS_DIR, ensure_dirs
from src.strategy.filters import build_filter_masks, combine
from src.strategy.signals import _panel, _wide

IS_END = "2022-12-30"
OOS_START = "2023-01-03"
LEGS = ["low_premium", "cb_lowvol", "debt_floor"]


def _build_leg_signals(score, close_w):
    p = _panel()
    price = _wide(p, "bond_price").reindex(index=score.index, columns=score.columns)
    prem = _wide(p, "premium_em_pct").reindex(index=score.index, columns=score.columns)
    floor = _wide(p, "bond_floor").reindex(index=score.index, columns=score.columns).replace(0, np.nan)
    dl = _wide(p, "double_low").reindex(index=score.index, columns=score.columns)
    daily_ret = close_w.pct_change()
    return {
        "double_low": dl,
        "low_premium": prem,
        "debt_floor": price / floor,
        "cb_lowvol": daily_ret.rolling(60, min_periods=30).std(),
    }


def _run_weights(weight_wide, open_w, close_w, cost_bps, freq="W"):
    return run_cb_backtest(weight_wide, open_w, close_w, n_hold=20, freq=freq,
                           cost_bps=cost_bps, target_weight_wide=weight_wide)


def _slice(s, start=None, end=None):
    if start is not None:
        s = s[s.index >= start]
    if end is not None:
        s = s[s.index <= end]
    return s


def _is_vol(nav):
    wk = _slice(nav, end=IS_END).resample("W").last().dropna().pct_change().dropna()
    return float(wk.std() * np.sqrt(52)) if len(wk) > 5 else np.nan


def _rp_coeffs(navs, names):
    vols = np.array([_is_vol(navs[n]) for n in names])
    inv = 1.0 / vols
    return (inv / inv.sum()).tolist()


def _combo_nav(legs_sig, eligible, open_w, close_w, n, buffer, coeffs, cost=20.0):
    """构造 RP_three 组合（指定 N/buffer/配比），返回组合净值。"""
    weights = [
        topn_weights(
            legs_sig[name], eligible, n, buffer, rebalance_freq="W",
            execution_open_wide=open_w,
        )
        for name in LEGS
    ]
    merged = combine_weights(weights, coeffs)
    return _run_weights(merged, open_w, close_w, cost).nav


def _sharpe(nav, start=None, end=None):
    m = compute_metrics(_slice(nav, start, end))
    return m.get("sharpe")


def main():
    ensure_dirs()
    score, open_w, close_w = aligned_wides()
    legs_sig = _build_leg_signals(score, close_w)
    eligible = combine(build_filter_masks(legs_sig["double_low"]), ["maturity"])

    # 基准配比：默认 N=20 buffer=2.0 下各腿 IS 波动倒数
    base_weights = {
        name: topn_weights(
            legs_sig[name], eligible, 20, 2.0, rebalance_freq="W",
            execution_open_wide=open_w,
        )
        for name in LEGS
    }
    base_navs = {name: _run_weights(base_weights[name], open_w, close_w, 20.0).nav for name in LEGS}
    base_coeffs = _rp_coeffs(base_navs, LEGS)

    out = {"is_end": IS_END, "oos_start": OOS_START, "base_coeffs": dict(zip(LEGS, [round(c, 3) for c in base_coeffs]))}

    # --- 1. 参数敏感性 N × buffer ---
    grid = {}
    for n in (15, 20, 25, 30):
        for buf in (1.0, 1.5, 2.0, 2.5):
            nav = _combo_nav(legs_sig, eligible, open_w, close_w, n, buf, base_coeffs)
            grid[f"N{n}_buf{buf}"] = {
                "full": compute_metrics(nav).get("sharpe"),
                "oos": _sharpe(nav, start=OOS_START),
                "oos_mdd": compute_metrics(_slice(nav, start=OOS_START)).get("max_drawdown_pct"),
            }
    out["param_grid"] = grid

    # --- 2. 配比鲁棒性：RP vs 等权 vs ±30% 扰动（固定 N=20 buf=2.0）---
    coeff_tests = {"risk_parity": base_coeffs, "equal_weight": [1/3, 1/3, 1/3]}
    rng = np.random.RandomState(42)
    perturbed_sharpes = []
    for i in range(20):
        factor = 1.0 + rng.uniform(-0.3, 0.3, size=3)
        c = np.array(base_coeffs) * factor
        c = (c / c.sum()).tolist()
        nav = _combo_nav(legs_sig, eligible, open_w, close_w, 20, 2.0, c)
        perturbed_sharpes.append(_sharpe(nav, start=OOS_START))
    out["coeff_robustness"] = {}
    for cname, c in coeff_tests.items():
        nav = _combo_nav(legs_sig, eligible, open_w, close_w, 20, 2.0, c)
        out["coeff_robustness"][cname] = {
            "full": compute_metrics(nav).get("sharpe"), "oos": _sharpe(nav, start=OOS_START)}
    ps = np.array([s for s in perturbed_sharpes if s is not None])
    out["coeff_robustness"]["perturbed_oos_sharpe"] = {
        "mean": round(float(ps.mean()), 3), "min": round(float(ps.min()), 3),
        "max": round(float(ps.max()), 3), "std": round(float(ps.std()), 3), "n": len(ps)}

    # --- 3. 分年归因（基准组合）---
    base_nav = _combo_nav(legs_sig, eligible, open_w, close_w, 20, 2.0, base_coeffs)
    dl_nav = _run_weights(
        base_weights_for_dl(legs_sig, eligible, open_w),
        open_w,
        close_w,
        20.0,
    ).nav
    out["by_year"] = {
        "RP_three": {str(k): v for k, v in _by_year(base_nav).items()},
        "double_low": {str(k): v for k, v in _by_year(dl_nav).items()},
    }

    # --- 4. 滚动 3 年窗口夏普 ---
    roll = {}
    years = sorted(set(base_nav.index.year))
    for y in years:
        start = pd.Timestamp(f"{y}-01-01")
        end = pd.Timestamp(f"{y+2}-12-31")
        seg = _slice(base_nav, start, end)
        if len(seg) > 120:
            roll[f"{y}-{y+2}"] = compute_metrics(seg).get("sharpe")
    out["rolling_3y_sharpe"] = roll

    _report(out)


def base_weights_for_dl(legs_sig, eligible, open_w):
    return topn_weights(
        legs_sig["double_low"], eligible, 20, 2.0, rebalance_freq="W",
        execution_open_wide=open_w,
    )


def _report(out):
    lines = ["# RP_three 稳健性检验\n"]
    lines.append(f"组合 = 风险平价({'+'.join(LEGS)})，基准配比 {out['base_coeffs']}。")
    lines.append(f"IS ≤{IS_END}，OOS ≥{OOS_START}。\n")

    lines.append("## 1. 参数敏感性（N × buffer，值=夏普）\n")
    lines.append("| | buf1.0 | buf1.5 | buf2.0 | buf2.5 |")
    lines.append("| --- | --- | --- | --- | --- |")
    for n in (15, 20, 25, 30):
        row = []
        for buf in (1.0, 1.5, 2.0, 2.5):
            g = out["param_grid"][f"N{n}_buf{buf}"]
            row.append(f"{g['full']}/{g['oos']}")
        lines.append(f"| N{n} | " + " | ".join(row) + " |")
    lines.append("\n（每格=全样本夏普/OOS夏普）\n")

    lines.append("## 2. 配比鲁棒性\n")
    cr = out["coeff_robustness"]
    lines.append(f"- 风险平价：全样本 {cr['risk_parity']['full']} / OOS {cr['risk_parity']['oos']}")
    lines.append(f"- 等权：全样本 {cr['equal_weight']['full']} / OOS {cr['equal_weight']['oos']}")
    p = cr["perturbed_oos_sharpe"]
    lines.append(f"- ±30% 随机扰动配比（{p['n']} 次）OOS 夏普：均值 {p['mean']}，区间 [{p['min']}, {p['max']}]，标准差 {p['std']}")
    lines.append(f"  → {'配比不敏感，组合稳健' if p['std'] < 0.15 else '配比较敏感，需谨慎'}\n")

    lines.append("## 3. 分年收益（%）\n")
    yrs = sorted(set(out["by_year"]["RP_three"]) | set(out["by_year"]["double_low"]))
    lines.append("| 年份 | RP_three | double_low |")
    lines.append("| --- | --- | --- |")
    for y in yrs:
        lines.append(f"| {y} | {out['by_year']['RP_three'].get(y,'')} | {out['by_year']['double_low'].get(y,'')} |")
    lines.append("")

    lines.append("## 4. 滚动 3 年窗口夏普\n")
    for k, v in out["rolling_3y_sharpe"].items():
        lines.append(f"- {k}: {v}")
    lines.append("")

    # 综合判断
    oos_sharpes = [g["oos"] for g in out["param_grid"].values() if g["oos"] is not None]
    full_sharpes = [g["full"] for g in out["param_grid"].values() if g["full"] is not None]
    lines.append("## 综合判断\n")
    lines.append(f"- 参数网格 OOS 夏普范围 [{min(oos_sharpes)}, {max(oos_sharpes)}]，"
                 f"全样本 [{min(full_sharpes)}, {max(full_sharpes)}]。")
    stable = min(oos_sharpes) > 0.8 and cr["perturbed_oos_sharpe"]["std"] < 0.15
    lines.append(f"- {'稳健：所有参数组合 OOS 夏普均 >0.8 且配比扰动不敏感，RP_three 可作为正式候选。' if stable else '部分参数下夏普明显下滑或配比敏感，需在文档标注边界、不无条件上线。'}")
    lines.append("- 注意 regime 提醒：若 by_year 显示 OOS 高夏普集中在单一年份（如 2024-2025 低溢价行情），")
    lines.append("  说明组合仍吃特定 regime，实盘需配合监控，不能假设跨周期稳定。\n")

    report = "\n".join(lines)
    (REPORTS_DIR / "rp_robustness.md").write_text(report, encoding="utf-8")
    (REPORTS_DIR / "rp_robustness.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(report)
    print(f"\n[rp_robustness] 已写入 {REPORTS_DIR/'rp_robustness.md'} 和 .json")


if __name__ == "__main__":
    main()
