"""第 0 步诊断：先验证"组合层分散"这条路的前提，再决定要不要做。

不写策略、不调参，只回答三个问题，全部用真实回测引擎（run_cb_backtest）出数：
  1. 分年归因：基线 baseline_buffer 的回撤主要来自哪些年份？是系统性 beta 还是选券？
  2. 债性腿单独表现：低"债底溢价率"(bond_price/bond_floor) 选券，单独回测的收益/回撤特性。
  3. 两腿相关性：双低股性腿 vs 债底防御腿的周收益相关性。
     —— 这是组合分散的前提。相关性高 → 分散是伪命题，A 方向直接砍掉，不白做。

口径与主回测一致：N=20，周度，到期过滤，缓冲带x2；同时给 20bp / 50bp。
样本内 IS ≤2022-12-30，样本外 OOS ≥2023-01-03。

运行：py -3.14 -B -m src.backtest.run_diagnosis
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.backtest.loader import aligned_wides
from src.backtest.metrics import compute_metrics
from src.backtest.runner import run_cb_backtest
from src.config import REPORTS_DIR, ensure_dirs
from src.strategy.filters import build_filter_masks, combine
from src.strategy.signals import _panel, _wide, raw_double_low

IS_END = "2022-12-30"
OOS_START = "2023-01-03"


def _debt_defensive_score() -> pd.DataFrame:
    """债性防御腿打分 = 债底溢价率 = bond_price / bond_floor（越低越偏债、下行保护越强，越优）。

    双低腿吃的是股性（低溢价=高弹性）；这条腿吃的是债性（贴近债底=抗跌）。
    若两者驱动力真的不同，收益相关性应明显低于 1，才有组合分散价值。
    用 ratio 而非绝对溢价，避免被券面值水平影响截面排序。
    """
    p = _panel()
    price = _wide(p, "bond_price")
    floor = _wide(p, "bond_floor")
    cols = sorted(set(price.columns) & set(floor.columns))
    price = price.reindex(columns=cols)
    floor = floor.reindex(columns=cols).replace(0, np.nan)
    return price / floor  # 越低越优，可直接喂引擎（引擎取分最低的 N 只）


def _run(score, open_w, close_w, eligible, cost_bps):
    return run_cb_backtest(
        score, open_w, close_w, n_hold=20, freq="W",
        cost_bps=cost_bps, eligible_wide=eligible, buffer_mult=2.0,
    )


def _slice(nav, start=None, end=None):
    s = nav
    if start is not None:
        s = s[s.index >= start]
    if end is not None:
        s = s[s.index <= end]
    return s


def _seg_metrics(nav):
    full = compute_metrics(nav)
    is_ = compute_metrics(_slice(nav, end=IS_END))
    oos = compute_metrics(_slice(nav, start=OOS_START))
    return {"full": full, "is": is_, "oos": oos}


def _weekly_returns(nav: pd.Series) -> pd.Series:
    """把日净值降到周频收益，用于两腿相关性（轮动是周度的，日频含太多噪声）。"""
    w = nav.resample("W").last().dropna()
    return w.pct_change().dropna()


def main():
    ensure_dirs()
    score, open_w, close_w = aligned_wides()

    dl = raw_double_low().reindex(index=score.index, columns=score.columns)
    debt = _debt_defensive_score().reindex(index=score.index, columns=score.columns)
    eligible = combine(build_filter_masks(dl), ["maturity"])

    out = {"is_end": IS_END, "oos_start": OOS_START, "legs": {}, "correlation": {}, "by_year": {}}

    for cost in (20.0, 50.0):
        dl_res = _run(dl, open_w, close_w, eligible, cost)
        debt_res = _run(debt, open_w, close_w, eligible, cost)

        out["legs"][f"double_low_{int(cost)}bp"] = _seg_metrics(dl_res.nav)
        out["legs"][f"debt_floor_{int(cost)}bp"] = _seg_metrics(debt_res.nav)

        # 两腿周收益相关性（全样本 + 分段）
        dl_w = _weekly_returns(dl_res.nav)
        debt_w = _weekly_returns(debt_res.nav)
        aligned = pd.concat([dl_w, debt_w], axis=1, keys=["dl", "debt"]).dropna()
        corr_full = float(aligned["dl"].corr(aligned["debt"]))
        is_mask = aligned.index <= IS_END
        oos_mask = aligned.index >= OOS_START
        corr_is = float(aligned[is_mask]["dl"].corr(aligned[is_mask]["debt"]))
        corr_oos = float(aligned[oos_mask]["dl"].corr(aligned[oos_mask]["debt"]))
        out["correlation"][f"{int(cost)}bp"] = {
            "full": round(corr_full, 4), "is": round(corr_is, 4), "oos": round(corr_oos, 4),
            "n_weeks": int(len(aligned)),
        }

        # 分年归因（用 20bp 那次的双低腿净值即可，避免重复）
        if cost == 20.0:
            out["by_year"]["double_low"] = compute_metrics(dl_res.nav).get("by_year_pct", {})
            out["by_year"]["debt_floor"] = compute_metrics(debt_res.nav).get("by_year_pct", {})

    _report(out)


def _fmt(m):
    return (f"CAGR {m.get('cagr_pct')}% / 回撤 {m.get('max_drawdown_pct')}% / "
            f"夏普 {m.get('sharpe')}")


def _report(out):
    lines = ["# 第 0 步诊断：组合分散前提验证\n"]
    lines.append(f"样本内 IS ≤{IS_END}，样本外 OOS ≥{OOS_START}。口径 N=20 周度 到期过滤 缓冲带x2。\n")

    lines.append("## 1. 两腿单独表现\n")
    for cost in (20, 50):
        lines.append(f"### {cost}bp")
        for leg in ("double_low", "debt_floor"):
            key = f"{leg}_{cost}bp"
            seg = out["legs"][key]
            name = "双低股性腿" if leg == "double_low" else "债底防御腿"
            lines.append(f"- {name}：全样本 {_fmt(seg['full'])}；"
                         f"IS {_fmt(seg['is'])}；OOS {_fmt(seg['oos'])}")
        lines.append("")

    lines.append("## 2. 两腿周收益相关性（组合分散的前提）\n")
    lines.append("| 成本 | 全样本 | IS | OOS | 周数 |")
    lines.append("| --- | --- | --- | --- | --- |")
    for cost in (20, 50):
        c = out["correlation"][f"{cost}bp"]
        lines.append(f"| {cost}bp | {c['full']} | {c['is']} | {c['oos']} | {c['n_weeks']} |")
    lines.append("")
    corr20 = out["correlation"]["20bp"]["full"]
    if corr20 >= 0.85:
        verdict = (f"相关性 {corr20} 偏高（≥0.85）：两腿驱动力高度重叠，组合分散增量有限，"
                   f"A 方向应降级或砍掉，把精力转向回撤控制/风险预算。")
    elif corr20 >= 0.6:
        verdict = (f"相关性 {corr20} 中等（0.6~0.85）：有一定分散空间，但不会很大，"
                   f"值得做风险平价组合验证，但要严格看 OOS 是否真抬夏普。")
    else:
        verdict = (f"相关性 {corr20} 较低（<0.6）：两腿确有独立驱动，组合分散最有希望，"
                   f"优先做双低+债底风险平价组合。")
    lines.append(f"**判断**：{verdict}\n")

    lines.append("## 3. 分年收益归因（20bp）\n")
    years = sorted(set(out["by_year"]["double_low"]) | set(out["by_year"]["debt_floor"]))
    lines.append("| 年份 | 双低股性腿 | 债底防御腿 |")
    lines.append("| --- | --- | --- |")
    for y in years:
        a = out["by_year"]["double_low"].get(y, "")
        b = out["by_year"]["debt_floor"].get(y, "")
        lines.append(f"| {y} | {a}% | {b}% |")
    lines.append("")

    report = "\n".join(lines)
    (REPORTS_DIR / "diagnosis.md").write_text(report, encoding="utf-8")
    (REPORTS_DIR / "diagnosis.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(report)
    print(f"\n[diagnosis] 已写入 {REPORTS_DIR/'diagnosis.md'} 和 .json")


if __name__ == "__main__":
    main()
