"""RP_three 的 regime（市场风格）监控：做一个可量化的"信号灯"，判断当前是不是
RP_three 偏好的"低溢价 / 低波"行情，并回测验证，绿灯时它是否真跑赢双低、红灯时是否该回退。

为什么要做：RP_three 的 OOS 高夏普部分吃了 2023+ 低溢价/低波占优的 regime（见诚实边界）。
直接拿它替换主策略，等于赌这个 regime 延续。与其拍脑袋，不如把"现在还是不是它喜欢的行情"
做成看得见的指标，让"何时可考虑信它/回退双低"变成可量化的判断。

三个 regime 状态量（都只用 ≤t 数据，无未来函数）：
  1. 横截面中位溢价率 prem_median：全市场转债溢价率中位数。低=便宜行情=利好低溢价进攻腿。
  2. 市场已实现波动 mkt_vol：全体可选券等权日收益的滚动年化波动。低波=利好低波防守腿。
  3. 因子动量 factor_mom：low_premium 单腿相对双低单腿的滚动超额（过去 60 交易日）。
     >0 说明低溢价因子最近在赚钱，regime 还在；翻负是 regime 退潮的早期信号。

信号灯定义（溢价率用"相对自身近 1 年的高低"判断，因子动量同步确认，无未来函数）：
  绿灯 = 横截面中位溢价率 < 过去 1 年滚动中位 且 因子动量 > 0（相对便宜 + 低溢价因子在赚钱）
  红灯 = 其余
  关键：不能用 IS 段冻结的绝对阈值，全市场溢价率中枢逐年系统性上漂（2018 中位 ~10 → 2024 ~54），
  绝对阈值会让 OOS 段绿灯永远点不亮（占比 0%），那是 degenerate bug 不是 regime 无效。
回测验证：把每周按当时（用 ≤t 数据算的）灯色分组，比 RP_three 与双低在绿灯周 / 红灯周
各自的表现差。若绿灯周 RP_three 明显赢、红灯周优势收窄甚至翻输，说明这盏灯是有效的择时开关。

运行：py -3.14 -B -m src.backtest.run_regime_monitor
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd

from src.backtest.loader import aligned_wides
from src.backtest.metrics import compute_metrics
from src.backtest.portfolio import combine_weights, topn_weights
from src.backtest.runner import run_cb_backtest
from src.config import REPORTS_DIR, ensure_dirs
from src.strategy.filters import build_filter_masks, combine
from src.strategy.multi_leg import RP_THREE_DEFAULT_COEFFS, RP_THREE_LEGS
from src.strategy.signals import _panel, _wide

IS_END = "2022-12-30"
OOS_START = "2023-01-03"
N_HOLD = 20
BUFFER = 2.0
VOL_WIN = 60       # 市场波动回看窗口（交易日）
MOM_WIN = 60       # 因子动量回看窗口（交易日）
PREM_BASELINE_WIN = 244  # 溢价率自适应基线回看窗口（约 1 年交易日）


def _legs(score, close_w):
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
    }, prem


def _run_weights(weight_wide, open_w, close_w, cost_bps=20.0):
    return run_cb_backtest(weight_wide, open_w, close_w, n_hold=N_HOLD, freq="W",
                           cost_bps=cost_bps, target_weight_wide=weight_wide)


def _slice(s, start=None, end=None):
    if start is not None:
        s = s[s.index >= start]
    if end is not None:
        s = s[s.index <= end]
    return s


def _market_vol(close_w, eligible):
    """全体可选券等权日收益的滚动年化波动（市场已实现波动 proxy）。"""
    ret = close_w.pct_change()
    # 只在可选券上取等权日收益
    masked = ret.where(eligible.reindex_like(ret).fillna(False))
    eq_ret = masked.mean(axis=1)
    return eq_ret.rolling(VOL_WIN, min_periods=VOL_WIN // 2).std() * np.sqrt(244)


def weekly_light(green: pd.Series, wk_index: pd.DatetimeIndex) -> pd.Series:
    """周收益分组用的灯色：必须用"该周起点（上周末）"已知的灯，无前视（纯函数）。

    green.resample("W").last() 的标签是本周末，直接 reindex 到同标签的周收益上，
    等于用含本周自身数据算出的灯给本周收益分组，是前视（2026-07-03 审查发现，
    初版正是这样写的，注释却声称"该周起点"）。shift(1) 之后才是上周末的灯。
    """
    g = green.resample("W").last().shift(1)
    return g.reindex(wk_index).fillna(False).astype(bool)


def current_regime_snapshot(prem_median, prem_baseline, mkt_vol, factor_mom):
    """当前 regime 灯色快照（纯函数，供研究脚本与纸面盘日报共用）。

    绿灯 = 中位溢价率 < 近 1 年滚动基线（相对便宜）且 因子动量 > 0（低溢价因子在赚钱）；
    其余为红灯。取"最新一个基线可判定（非 NaN）的交易日"，基线不足 1 年的末尾日会优雅回退，
    不抛错（无未来函数：只看已发生的最新可判定日）。

    返回 dict：date / prem_median / prem_baseline / mkt_vol_ann_pct / factor_mom_pct / light。
    数据不足以判定时返回 None。
    """
    valid = prem_baseline.dropna().index.intersection(prem_median.dropna().index)
    valid = valid.intersection(factor_mom.dropna().index)
    if len(valid) == 0:
        return None
    last = valid.max()
    cheap = float(prem_median.loc[last]) < float(prem_baseline.loc[last])
    factor_up = float(factor_mom.loc[last]) > 0
    vol = mkt_vol.loc[last] if last in mkt_vol.index else np.nan
    return {
        "date": str(last.date()),
        "prem_median": round(float(prem_median.loc[last]), 2),
        "prem_baseline": round(float(prem_baseline.loc[last]), 2),
        "mkt_vol_ann_pct": round(float(vol) * 100, 2) if pd.notna(vol) else None,
        "factor_mom_pct": round(float(factor_mom.loc[last]) * 100, 2),
        "light": "绿灯" if (cheap and factor_up) else "红灯",
    }


def main():
    ensure_dirs()
    score, open_w, close_w = aligned_wides()
    legs, prem = _legs(score, close_w)
    eligible = combine(build_filter_masks(legs["double_low"]), ["maturity"])

    # --- 三条腿净值 + RP_three 组合 ---
    leg_w = {
        n: topn_weights(
            legs[n], eligible, N_HOLD, BUFFER, rebalance_freq="W",
            execution_open_wide=open_w,
        )
        for n in ("double_low", "low_premium", "cb_lowvol", "debt_floor")
    }
    leg_nav = {n: _run_weights(leg_w[n], open_w, close_w).nav for n in leg_w}
    rp_merged = combine_weights([leg_w[n] for n in RP_THREE_LEGS], list(RP_THREE_DEFAULT_COEFFS))
    rp_nav = _run_weights(rp_merged, open_w, close_w).nav

    # --- regime 状态量（日频，只用 ≤t 数据）---
    prem_median = prem.where(eligible).median(axis=1)               # 横截面中位溢价率
    mkt_vol = _market_vol(close_w, eligible)                        # 市场已实现波动
    # 因子动量：low_premium 净值 / 双低净值 的过去 MOM_WIN 日变化
    rel = (leg_nav["low_premium"] / leg_nav["double_low"]).reindex(score.index).ffill()
    factor_mom = rel / rel.shift(MOM_WIN) - 1.0

    # --- 自适应基线：溢价率"相对自身近 1 年的高低"，不是相对多年前的绝对值 ---
    # 关键修正：全市场溢价率中枢逐年系统性上漂（2018 中位 ~10 → 2024 ~54）。
    # 若用 IS 段冻结的绝对阈值（27），OOS 段溢价率早漂到 40+、绿灯永远点不亮（占比 0%），
    # 那是 degenerate bug 不是 regime 无效。改用过去 1 年滚动中位数做基线（min 120 日，
    # 只用 ≤t 数据、无未来函数）：低于近 1 年中位 = 相对便宜 = 利好低溢价进攻腿。
    prem_baseline = prem_median.rolling(PREM_BASELINE_WIN, min_periods=120).median()
    out = {"is_end": IS_END, "oos_start": OOS_START, "n_hold": N_HOLD,
           "prem_baseline_win": PREM_BASELINE_WIN,
           "vol_win": VOL_WIN, "mom_win": MOM_WIN}

    # --- 灯色（日频）：绿 = 溢价率低于近 1 年中位 且 因子动量>0 ---
    green = (prem_median < prem_baseline) & (factor_mom > 0)
    green = green.reindex(score.index).fillna(False)

    # --- 把灯色对齐到"周收益"口径，比 RP_three vs 双低在绿/红灯周的表现 ---
    rp_wk = rp_nav.resample("W").last().dropna().pct_change().dropna()
    dl_wk = leg_nav["double_low"].resample("W").last().dropna().pct_change().dropna()
    # 每个周收益用"该周起点的灯色"（即 ≤ 上周末的信息，无前视，见 weekly_light）
    green_wk = weekly_light(green, rp_wk.index)

    def _grp_stats(wk, mask):
        seg = wk[mask]
        if len(seg) < 5:
            return None
        return {"n_weeks": int(len(seg)),
                "ann_ret_pct": round(float(seg.mean() * 52) * 100, 2),
                "ann_vol_pct": round(float(seg.std() * np.sqrt(52)) * 100, 2),
                "weekly_winrate_pct": round(float((seg > 0).mean()) * 100, 2)}

    cmp = {}
    for seg_name, idx in (("full", rp_wk.index),
                          ("oos", rp_wk.index[rp_wk.index >= OOS_START])):
        g = green_wk.reindex(idx).fillna(False)
        sub_rp, sub_dl = rp_wk.reindex(idx), dl_wk.reindex(idx)
        cmp[seg_name] = {
            "green": {"rp_three": _grp_stats(sub_rp, g), "double_low": _grp_stats(sub_dl, g)},
            "red": {"rp_three": _grp_stats(sub_rp, ~g), "double_low": _grp_stats(sub_dl, ~g)},
            "green_share_pct": round(float(g.mean()) * 100, 1),
        }
    out["regime_compare"] = cmp

    # --- 当前灯色快照（最新可判定交易日，复用纸面盘共用的纯函数）---
    out["current"] = current_regime_snapshot(prem_median, prem_baseline, mkt_vol, factor_mom)

    # --- 分年灯色占比（看 regime 是不是集中在近几年）---
    yearly = {}
    for y, g in green.groupby(green.index.year):
        yearly[int(y)] = round(float(g.mean()) * 100, 1)
    out["green_share_by_year"] = yearly

    _report(out)


def _report(out):
    c = out["regime_compare"]
    cur = out["current"]
    lines = ["# RP_three regime 监控：低溢价/低波行情的信号灯\n"]
    lines.append(f"口径 N={out['n_hold']} 周度 到期过滤 缓冲带x2 20bp；IS ≤{IS_END}，OOS ≥{OOS_START}。")
    lines.append(f"绿灯定义：横截面中位溢价率 < 过去 1 年滚动中位 且 "
                 f"low_premium 相对双低的 {out['mom_win']} 日因子动量 > 0。"
                 f"溢价率用相对自身近 1 年的高低（中枢逐年上漂，绝对阈值会让 OOS 永不亮绿灯）。\n")

    lines.append("## 1. 当前灯色快照\n")
    if cur is None:
        lines.append("- 数据不足以判定当前 regime（需溢价率基线满 1 年）。\n")
    else:
        lines.append(f"- 最新日 {cur['date']}：**{cur['light']}**")
        lines.append(f"- 中位溢价率 {cur['prem_median']}（绿灯需 < 近 1 年滚动中位 {cur['prem_baseline']}）")
        lines.append(f"- 市场已实现波动(年化) {cur['mkt_vol_ann_pct']}%")
        lines.append(f"- 因子动量(low_premium vs 双低，{out['mom_win']}日) {cur['factor_mom_pct']}%\n")

    def _cmp_block(seg, title):
        S = c[seg]
        lines.append(f"## {title}（绿灯周占比 {S['green_share_pct']}%）\n")
        lines.append("| 灯色 | 策略 | 周数 | 年化收益% | 年化波动% | 周胜率% |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for light in ("green", "red"):
            for strat in ("rp_three", "double_low"):
                s = S[light][strat]
                lname = "绿灯" if light == "green" else "红灯"
                sname = "RP_three" if strat == "rp_three" else "双低"
                if s is None:
                    lines.append(f"| {lname} | {sname} | <5 | - | - | - |")
                else:
                    lines.append(f"| {lname} | {sname} | {s['n_weeks']} | {s['ann_ret_pct']} | {s['ann_vol_pct']} | {s['weekly_winrate_pct']} |")
        lines.append("")

    _cmp_block("full", "2. 全样本：绿灯周 vs 红灯周")
    _cmp_block("oos", "3. 样本外：绿灯周 vs 红灯周")

    lines.append("## 4. 分年绿灯占比\n")
    for y, v in out["green_share_by_year"].items():
        lines.append(f"- {y}: {v}%")
    lines.append("")

    # 综合判断：分两层看，这盏灯(a)作为市场温度计灵不灵，(b)作为 RP_three vs 双低 切换开关灵不灵
    def _ret(seg, light, strat):
        S = c[seg][light][strat]
        return S["ann_ret_pct"] if S else None

    def _edge(seg, light):
        rp, dl = _ret(seg, light, "rp_three"), _ret(seg, light, "double_low")
        return round(rp - dl, 2) if (rp is not None and dl is not None) else None

    g_oos_mkt, r_oos_mkt = _ret("oos", "green", "double_low"), _ret("oos", "red", "double_low")
    g_oos, r_oos = _edge("oos", "green"), _edge("oos", "red")
    g_full, r_full = _edge("full", "green"), _edge("full", "red")
    lines.append("## 综合判断（全部按本轮数据动态陈述，不做预设结论）\n")
    lines.append("> 2026-07-05 真全历史面板重校准后，这盏灯在旧幸存者面板上的全部结论"
                 "（温度计有效、逆风优势反增）方向反转、疑似过拟合，已降级为【仅记录】："
                 "只跟踪 regime 轨迹，不用于任何调仓或策略切换判断，待重新研究。\n")

    # (a) 市场温度计：绿灯周 vs 红灯周，市场整体（用双低做大盘 proxy）涨跌差多少
    lines.append("**(a) 绿灯周 vs 红灯周的市场表现（双低 proxy，OOS 年化）**")
    if g_oos_mkt is not None and r_oos_mkt is not None:
        if g_oos_mkt > r_oos_mkt:
            verdict_a = "绿灯周更强，与'绿灯=顺风'的原假设方向一致。"
        else:
            verdict_a = ("红灯周反而更强，与'绿灯=顺风'的原假设方向相反，"
                         "印证降级决定：该灯当前不能当市场温度计用。")
        lines.append(f"- 绿灯周 {g_oos_mkt}%，红灯周 {r_oos_mkt}%。{verdict_a}")
    else:
        lines.append("- 某一灯色样本不足 5 周，无法比较。")

    # (b) 切换开关：RP_three 对双低的超额，绿灯 vs 红灯哪个大
    lines.append("\n**(b) RP_three 对双低的年化超额，按灯色分组**")
    lines.append(f"- OOS：绿灯周 {g_oos} 个点，红灯周 {r_oos} 个点；"
                 f"全样本：绿灯 {g_full}、红灯 {r_full}。")
    lines.append("- 无论哪边更大都不构成切换依据：两轮面板（幸存者/真全域）给出过方向相反的"
                 "结果，说明该分组统计对样本构成高度敏感。")

    if cur is not None:
        lines.append(f"\n当前 {cur['date']} 为{cur['light']}（中位溢价率 {cur['prem_median']}，"
                     f"近 1 年基线 {cur['prem_baseline']}）。")
    oos_green = c["oos"]["green"]["rp_three"]
    n_green_oos = oos_green["n_weeks"] if oos_green else "少于 5"
    lines.append(f"\n诚实边界：绿灯样本偏少（OOS {n_green_oos} 周）、结论对面板构成敏感；"
                 "本报告只作为 regime 轨迹的记录，日报小节同步按'仅记录'口径输出。\n")

    report = "\n".join(lines)
    (REPORTS_DIR / "regime_monitor.md").write_text(report, encoding="utf-8")
    (REPORTS_DIR / "regime_monitor.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(report)
    print(f"\n[regime_monitor] 已写入 {REPORTS_DIR/'regime_monitor.md'} 和 .json")


if __name__ == "__main__":
    main()
