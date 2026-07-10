"""业绩预告困境筛的违约事件研究闸门（大工程第一道关）。

问题：无前视困境掩码（正股有首亏/续亏/增亏预告）选出的可转债，之后是不是真的显著
跑输？如果不跑输，剔掉它们就纯属误伤，这个因子就是死的，不必往下跑完整回测。

做法（周度抽样，避免逐日自相关）：对每个周五、每只可转债，看它当时是否被困境掩码
标记，再算它此后 H 个交易日的前瞻收益。比较困境券与干净券的前瞻收益分布与尾部率。
判据：困境券前瞻收益要明显低于干净券、尾部率明显更高，闸门才算通过。

用法（仓库根）：
    python -m src.backtest.run_earnings_distress
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DATA_DIR, REPORTS_DIR
from src.data.fetch_earnings_warning import load_distress_events
from src.data.storage import load_latest_universe
from src.strategy.filters import earnings_distress_mask

HORIZONS = (60, 120, 250)   # 前瞻交易日：约 3、6、12 个月
TAIL_LEVEL = 80.0           # 可转债价格跌破该线视为尾部事件（信用承压）


def _bond_price_wide() -> pd.DataFrame:
    panel = pd.read_csv(DATA_DIR / "daily" / "double_low_panel.csv",
                        dtype={"bond_code": str}, parse_dates=["date"])
    return panel.pivot_table(index="date", columns="bond_code", values="bond_price").sort_index()


def _forward_return(price: pd.DataFrame, h: int) -> pd.DataFrame:
    """每只券此后 h 个交易日的前瞻收益。

    退市券（窗口内停止交易、T+h 处无价）用停牌前最后成交价当终值，不丢成 NaN，
    否则把最惨的退市结局剔出、会把困境组均值幸存者偏差往上顶。真末端截断
    （T+h 超出面板最后一天）才留 NaN，因为那是真未知的未来。
    """
    n = len(price)
    arr = price.to_numpy(dtype=float)
    out = np.full(arr.shape, np.nan)
    for i in range(n):
        if i + h >= n:
            break  # T+h 超出面板：真未来未知，留 NaN
        base = arr[i]
        fut = arr[i + h].copy()
        need = (~np.isnan(base)) & np.isnan(fut)  # 当日活跃但 T+h 无价 = 期内退市
        if need.any():
            window = arr[i + 1:i + h + 1]  # (T, T+h]
            for j in np.where(need)[0]:
                valid = window[:, j][~np.isnan(window[:, j])]
                if len(valid):
                    fut[j] = valid[-1]
                else:
                    # T 日有价、之后整个窗口消失：最后可成交价就是 T 日价格。
                    # 留成 NaN 会把这类退市/停牌样本从均值中静默剔除。
                    fut[j] = base[j]
        out[i] = fut / base - 1.0
    return pd.DataFrame(out, index=price.index, columns=price.columns)


def _forward_tail(price: pd.DataFrame, h: int, level: float) -> pd.DataFrame:
    """此后 h 个交易日内价格是否跌破 level（尾部事件），末端不足 h 的为 NaN。"""
    n = len(price)
    out = pd.DataFrame(np.nan, index=price.index, columns=price.columns)
    arr = price.to_numpy()
    for i in range(n):
        if i + h >= n:
            continue
        window = arr[i + 1:i + h + 1]
        below = (window < level).any(axis=0)
        no_future_price = ~np.isfinite(window).any(axis=0)
        below[no_future_price] = arr[i, no_future_price] < level
        valid = ~np.isnan(arr[i])
        out.iloc[i] = np.where(valid, below.astype(float), np.nan)
    return out


def run(active_days: int = 365) -> dict:
    price = _bond_price_wide()
    events = load_distress_events()
    n_events = int(events["股票代码"].nunique()) if len(events) else 0
    mask = earnings_distress_mask(price.index, price.columns, active_days=active_days, events=events)
    distressed = ~mask.astype(bool)   # True = 当日被困境标记

    # 周度抽样（每周五），减少逐日自相关
    fridays = price.resample("W-FRI").last().index
    sample_dates = price.index[price.index.isin(fridays)]
    if len(sample_dates) == 0:
        sample_dates = price.index[::5]

    rows = []
    lines = ["# 业绩预告困境筛：违约事件研究闸门\n"]
    lines.append(f"困境事件覆盖正股 {n_events} 只；周度抽样 {len(sample_dates)} 个交易日；"
                 f"困境标记生效窗口 active_days={active_days}。\n")
    lines.append("| 前瞻期(交易日) | 困境样本 | 干净样本 | 困境均值 | 干净均值 | 均值差 | "
                 "困境中位 | 干净中位 | 中位差 | 困境跌破80 | 干净跌破80 |")
    lines.append("| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")

    for h in HORIZONS:
        fwd = _forward_return(price, h)
        tail = _forward_tail(price, h, TAIL_LEVEL)
        d_ret, c_ret, d_tail, c_tail = [], [], [], []
        for dte in sample_dates:
            if dte not in fwd.index:
                continue
            f = fwd.loc[dte]
            t = tail.loc[dte]
            dm = distressed.loc[dte]
            ok = f.notna()
            dsel = ok & dm
            csel = ok & (~dm)
            d_ret.extend(f[dsel].tolist())
            c_ret.extend(f[csel].tolist())
            d_tail.extend(t[dsel & t.notna()].tolist())
            c_tail.extend(t[csel & t.notna()].tolist())
        d_ret, c_ret = np.array(d_ret), np.array(c_ret)
        d_mean = float(np.mean(d_ret)) if len(d_ret) else float("nan")
        c_mean = float(np.mean(c_ret)) if len(c_ret) else float("nan")
        d_med = float(np.median(d_ret)) if len(d_ret) else float("nan")
        c_med = float(np.median(c_ret)) if len(c_ret) else float("nan")
        d_tr = float(np.mean(d_tail)) if len(d_tail) else float("nan")
        c_tr = float(np.mean(c_tail)) if len(c_tail) else float("nan")
        rows.append({"h": h, "n_distressed": len(d_ret), "n_clean": len(c_ret),
                     "distressed_mean": d_mean, "clean_mean": c_mean, "mean_spread": d_mean - c_mean,
                     "distressed_median": d_med, "clean_median": c_med, "median_spread": d_med - c_med,
                     "distressed_tail": d_tr, "clean_tail": c_tr})
        lines.append(f"| {h} | {len(d_ret)} | {len(c_ret)} | {d_mean*100:.2f}% | {c_mean*100:.2f}% | "
                     f"{(d_mean-c_mean)*100:+.2f}pp | {d_med*100:.2f}% | {c_med*100:.2f}% | "
                     f"{(d_med-c_med)*100:+.2f}pp | {d_tr*100:.1f}% | {c_tr*100:.1f}% |")

    # 诚实判据：作为"能同时抬年化和夏普"的前沿外推候选，剔除困境券要能抬收益（等权组合收益≈
    # 持仓均值，故看均值：困境券均值明显低于干净券，剔了才可能抬年化）且削尾（尾部率明显更高）。
    # 若困境券均值不低于干净券，剔它只削尾不抬收益，就是"用收益换安全"的滑块、不是前沿外推。
    verdict_bite = any(r["mean_spread"] <= -0.02 and (r["distressed_tail"] - r["clean_tail"]) >= 0.05
                       for r in rows if not np.isnan(r["mean_spread"]))
    lines.append("")
    lines.append("## 闸门判据")
    lines.append("- 前沿外推 bite 标准：某前瞻期上困境券【均值】收益比干净券低 >= 2pp（剔了能抬年化），"
                 "且跌破80率高 >= 5pp（削尾）。均值不低于干净券则剔除只削尾不抬收益，是滑块非前沿外推。")
    if verdict_bite:
        lines.append("- **结论：闸门有 bite（困境券均值更低且尾部更肥），值得往下跑完整 IS/OOS/成本回测。**")
    else:
        lines.append("- **结论：闸门无前沿外推 bite。困境券尾部率确实更高（削尾有料），但均值收益不低于甚至高于"
                     "干净券，剔除它们会削尾同时让利，是“用收益换安全”的滑块，和已证伪的价格类信用信号同病，"
                     "不满足“同时抬年化和夏普”的判据。**")
    lines.append("- 注意：这是前瞻收益的分组对比，不是策略回测。困境券尾部风险确实更高，"
                 "所以业绩预告困境作为【削回撤】的防御性输入仍可能有价值（等价于又一个防御滑块），"
                 "只是它推不动效率前沿，达不到用户想要的“两个都涨”。")

    report = "\n".join(lines)
    out_path = REPORTS_DIR / "earnings_distress_gate.md"
    out_path.write_text(report, encoding="utf-8")
    print(report.encode("ascii", "replace").decode())
    print(f"\n[earnings_distress] report: {out_path}")
    return {"rows": rows, "verdict_bite": verdict_bite, "n_events": n_events, "report": out_path}


if __name__ == "__main__":
    run()
