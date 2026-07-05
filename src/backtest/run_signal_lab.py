"""信号腿实验室：系统化测试一批候选信号腿，并找出和双低真正低相关的腿。

诊断（run_diagnosis）发现：债底防御腿单因子比双低更强（OOS 夏普 0.92 vs 0.69），
但两者相关性 0.91、分散价值低。所以这一步扩大候选信号集，回答两个问题：
  1. 每条信号腿单独的真实表现（IS/OOS × 20/50bp，全走真实引擎、同一到期过滤+缓冲带）。
  2. 全部信号腿两两相关性 —— 找出和双低/债底相关性低的腿，才有组合分散价值。

候选信号腿（全部"越小越优"，统一喂引擎取分最低 N 只）：
  价格/估值维度（预期和双低高相关）：
    double_low      双低分 = 价格 + 溢价率
    debt_floor      债底溢价率 = 价格/债底（越贴债底越优）
    low_price       纯低价
    low_premium     纯低溢价率
  时序动量维度（预期和双低正交，因为是时序而非横截面）：
    cb_mom_rev      转债短期反转（过去 20 日涨得多的排后 → 越小越优用动量本身）
    cb_mom          转债动量（过去 60 日收益，高动量优 → 取负）
    stk_mom         正股动量（过去 60 日收益，取负）
  低波维度：
    cb_lowvol       转债低波（过去 60 日收益波动，低波优）

无未来函数铁律：所有时序信号在 t 日收盘计算，且只用 ≤t 的数据；引擎本身 t+1 开盘成交。

运行：py -3.14 -B -m src.backtest.run_signal_lab
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.backtest.loader import aligned_wides
from src.backtest.metrics import compute_metrics
from src.backtest.runner import run_cb_backtest
from src.config import DATA_DIR, REPORTS_DIR, ensure_dirs
from src.strategy.filters import build_filter_masks, combine
from src.strategy.signals import _panel, _wide

IS_END = "2022-12-30"
OOS_START = "2023-01-03"


# ---------------------------------------------------------------------------
# 候选信号腿构造（全部 date×bond_code，越小越优）
# ---------------------------------------------------------------------------

def _stock_close_wide(cols, index) -> pd.DataFrame:
    """正股收盘价 wide，按 bond_code 列对齐（用 universe 的 bond->stock 映射）。"""
    uni = pd.read_csv(DATA_DIR / "cb_universe" / "cb_universe_latest.csv", dtype=str)
    b2s = dict(zip(uni["bond_code"].str.zfill(6), uni["stock_code"].astype(str).str.zfill(6)))
    frames = {}
    for bc in cols:
        sc = b2s.get(bc)
        if not sc:
            continue
        path = DATA_DIR / "daily" / "stock" / f"{sc}.csv"
        if not path.exists():
            continue
        df = pd.read_csv(path, parse_dates=["date"])
        frames[bc] = df.set_index("date")["close"]
    if not frames:
        return pd.DataFrame(index=index, columns=cols, dtype=float)
    out = pd.DataFrame(frames).reindex(index=index, columns=cols)
    return out


def build_legs(score, close_w):
    """构造全部候选信号腿。返回 {name: wide(date×bond, 越小越优)}。"""
    p = _panel()
    price = _wide(p, "bond_price").reindex(index=score.index, columns=score.columns)
    prem = _wide(p, "premium_em_pct").reindex(index=score.index, columns=score.columns)
    floor = _wide(p, "bond_floor").reindex(index=score.index, columns=score.columns).replace(0, np.nan)
    dl = _wide(p, "double_low").reindex(index=score.index, columns=score.columns)

    legs = {}
    # --- 价格/估值维度 ---
    legs["double_low"] = dl
    legs["debt_floor"] = price / floor
    legs["low_price"] = price
    legs["low_premium"] = prem

    # --- 时序动量/反转维度（只用收盘价，shift 防未来函数）---
    # 用信号日 t 的收盘价相对 N 日前的收益；引擎在 t+1 开盘成交，所以 t 日收盘可用。
    ret20 = close_w / close_w.shift(20) - 1.0
    ret60 = close_w / close_w.shift(60) - 1.0
    # 反转：过去涨多的（ret 高）后面可能回吐 → 越小越优用 ret 本身（低收益=便宜=优）
    legs["cb_mom_rev"] = ret20
    # 动量：高动量优 → 取负（越小越优）
    legs["cb_mom"] = -ret60

    # 低波：过去 60 日日收益标准差，低波优（值越小越优，直接用波动）
    daily_ret = close_w.pct_change()
    legs["cb_lowvol"] = daily_ret.rolling(60, min_periods=30).std()

    # 低振幅：20 日日内振幅 (high-low)/close 均值，低振幅优。与 cb_lowvol 同属低波家族
    # （周收益相关约 0.89），独立性弱；作为 cb_lowvol 防御 sleeve 搭档可抬样本外夏普
    # （2026-07-05 实验，见 docs/factor_scan_2026-07.md）。
    from src.strategy.signals import amplitude_signal
    legs["amplitude"] = amplitude_signal(score.index, score.columns)

    # --- 正股动量 ---
    stk_close = _stock_close_wide(score.columns, score.index)
    stk_ret60 = stk_close / stk_close.shift(60) - 1.0
    legs["stk_mom"] = -stk_ret60  # 高正股动量优 → 取负

    return legs


# ---------------------------------------------------------------------------
# 回测与统计
# ---------------------------------------------------------------------------

def _run(score, open_w, close_w, eligible, cost_bps):
    return run_cb_backtest(
        score, open_w, close_w, n_hold=20, freq="W",
        cost_bps=cost_bps, eligible_wide=eligible, buffer_mult=2.0,
    )


def _slice(s, start=None, end=None):
    if start is not None:
        s = s[s.index >= start]
    if end is not None:
        s = s[s.index <= end]
    return s


def _seg(nav):
    return {
        "full": compute_metrics(nav),
        "is": compute_metrics(_slice(nav, end=IS_END)),
        "oos": compute_metrics(_slice(nav, start=OOS_START)),
    }


def _weekly_ret(nav):
    return nav.resample("W").last().dropna().pct_change().dropna()


def main():
    ensure_dirs()
    score, open_w, close_w = aligned_wides()
    legs = build_legs(score, close_w)

    # 统一到期过滤（基于双低分的可选集，对所有腿一致，保证可比）
    eligible = combine(build_filter_masks(legs["double_low"]), ["maturity"])

    out = {"is_end": IS_END, "oos_start": OOS_START, "legs": {}}
    navs = {}
    for name, sig in legs.items():
        sig = sig.reindex(index=score.index, columns=score.columns)
        res20 = _run(sig, open_w, close_w, eligible, 20.0)
        seg20 = _seg(res20.nav)
        seg50 = _seg(_run(sig, open_w, close_w, eligible, 50.0).nav)
        out["legs"][name] = {"cost20": seg20, "cost50": seg50}
        navs[name] = res20.nav  # 20bp 净值留作相关性

    # 两两相关性（20bp 周收益）
    wk = {name: _weekly_ret(nav) for name, nav in navs.items()}
    wk_df = pd.DataFrame(wk).dropna()
    corr = wk_df.corr()
    out["correlation_matrix"] = json.loads(corr.round(3).to_json())
    out["n_weeks"] = int(len(wk_df))

    _report(out, corr)


def _fmt(m):
    return f"{m.get('cagr_pct')}%/{m.get('max_drawdown_pct')}%/{m.get('sharpe')}"


def _report(out, corr):
    lines = ["# 信号腿实验室：单腿表现 + 相关性筛查\n"]
    lines.append(f"口径 N=20 周度 到期过滤 缓冲带x2；IS ≤{IS_END}，OOS ≥{OOS_START}。")
    lines.append("每格式为 CAGR%/回撤%/夏普。\n")

    lines.append("## 1. 单腿表现\n")
    lines.append("| 信号腿 | 20bp 全样本 | 20bp IS | 20bp OOS | 50bp 全样本 | 50bp OOS |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    # 按 20bp OOS 夏普降序，最有希望的排前面
    order = sorted(out["legs"], key=lambda n: out["legs"][n]["cost20"]["oos"].get("sharpe") or -9,
                   reverse=True)
    for name in order:
        L = out["legs"][name]
        lines.append(f"| {name} | {_fmt(L['cost20']['full'])} | {_fmt(L['cost20']['is'])} | "
                     f"{_fmt(L['cost20']['oos'])} | {_fmt(L['cost50']['full'])} | "
                     f"{_fmt(L['cost50']['oos'])} |")
    lines.append("")

    lines.append(f"## 2. 两腿周收益相关性矩阵（20bp，{out['n_weeks']} 周）\n")
    names = list(corr.columns)
    lines.append("| | " + " | ".join(names) + " |")
    lines.append("| --- |" + " --- |" * len(names))
    for r in names:
        row = " | ".join(f"{corr.loc[r, c]:.2f}" for c in names)
        lines.append(f"| {r} | {row} |")
    lines.append("")

    # 找和 double_low 最低相关的腿
    dl_corr = corr["double_low"].drop("double_low").sort_values()
    lines.append("## 3. 和双低相关性最低的腿（分散潜力排序）\n")
    for name, c in dl_corr.items():
        tag = "← 低相关，有分散潜力" if c < 0.6 else ("← 中等" if c < 0.85 else "")
        lines.append(f"- {name}: {c:.2f} {tag}")
    lines.append("")

    best = dl_corr.index[0]
    lines.append(f"**判断**：和双低相关性最低的是 `{best}`（{dl_corr.iloc[0]:.2f}）。"
                 f"若它单腿 OOS 夏普也不差，则是组合分散的最佳候选；下一步对它做风险平价组合验证。\n")

    report = "\n".join(lines)
    (REPORTS_DIR / "signal_lab.md").write_text(report, encoding="utf-8")
    (REPORTS_DIR / "signal_lab.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(report)
    print(f"\n[signal_lab] 已写入 {REPORTS_DIR/'signal_lab.md'} 和 .json")


if __name__ == "__main__":
    main()
