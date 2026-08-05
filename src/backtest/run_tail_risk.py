"""进攻腿尾部风险刻画：把 low_premium 单腿"回撤大"这件事量化清楚，
并验证 cb_lowvol 防守腿 / RP_three 组合到底把尾部摁住了多少。

RP_three 的第 3 条诚实边界写着：进攻腿 low_premium 单腿回撤 -31%，全靠 cb_lowvol 防守腿
摁住。前面 run_lowvol_robustness 证明了防守力不挑窗口，但还有半句没坐实，进攻腿的尾部到底
有多凶？组合相对单腿压下去了多少？光看一个"最大回撤 -31%"的数字不够，尾部风险要从几个角度看：

  1. 最大回撤 + 最长回撤持续期（跌得深 ≠ 趴得久，两件事都要命）。
  2. 历次回撤事件清单（不只看最深那一次，看它经常跌多深、跌的形态）。
  3. VaR / CVaR（周收益 5% 尾部）：最差的那 5% 的周，平均亏多少（CVaR 才看尾部厚度）。
  4. 最差单月、下行波动（只罚下跌的波动，不罚上涨）。

对三个对象各算一遍并排比：
  low_premium 单腿（进攻，尾部最凶）
  cb_lowvol   单腿（防守，尾部应最轻）
  RP_three    组合（看组合把进攻腿的尾部压到什么程度）

口径与 run_lowvol_robustness 一致：N=20 周度、到期过滤、缓冲带x2、真实引擎、
IS ≤2022-12-30 / OOS ≥2023-01-03、20bp。组合配比用 multi_leg 固化的风险平价默认值。

运行：py -3.14 -B -m src.backtest.run_tail_risk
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
    }


def _run_weights(weight_wide, open_w, close_w, cost_bps=20.0):
    return run_cb_backtest(weight_wide, open_w, close_w, n_hold=N_HOLD, freq="W",
                           cost_bps=cost_bps, target_weight_wide=weight_wide)


def _slice(s, start=None, end=None):
    if start is not None:
        s = s[s.index >= start]
    if end is not None:
        s = s[s.index <= end]
    return s


# ---------------------------------------------------------------------------
# 尾部风险指标（metrics.py 只给了最大回撤，这里补尾部专用的几个）
# ---------------------------------------------------------------------------

def _drawdown_series(nav):
    """每日回撤序列：当前净值相对历史峰值跌了多少（≤0）。"""
    return nav / nav.cummax() - 1.0


def _max_dd_duration_days(nav):
    """最长回撤持续期：从跌破峰值到收复前高，最久趴了多少天。"""
    dd = _drawdown_series(nav)
    longest = cur_start = None
    longest_days = 0
    for d, v in dd.items():
        if v < -1e-9:  # 处于回撤中
            if cur_start is None:
                cur_start = d
        else:  # 收复前高，结一段
            if cur_start is not None:
                span = (d - cur_start).days
                if span > longest_days:
                    longest_days, longest = span, (cur_start, d)
                cur_start = None
    # 末尾仍在回撤中（还没收复）
    if cur_start is not None:
        span = (dd.index[-1] - cur_start).days
        if span > longest_days:
            longest_days, longest = span, (cur_start, dd.index[-1])
    return longest_days, longest


def _drawdown_events(nav, threshold=-0.10):
    """历次显著回撤事件：每段回撤的最低点跌幅，挑跌幅超过 threshold 的列出来。"""
    dd = _drawdown_series(nav)
    events = []
    cur_start = None
    trough = 0.0
    trough_date = None
    for d, v in dd.items():
        if v < -1e-9:
            if cur_start is None:
                cur_start, trough, trough_date = d, v, d
            elif v < trough:
                trough, trough_date = v, d
        else:
            if cur_start is not None and trough <= threshold:
                events.append({"start": str(cur_start.date()), "trough": str(trough_date.date()),
                               "recover": str(d.date()), "depth_pct": round(trough * 100, 2),
                               "days": (d - cur_start).days})
            cur_start = None
            trough = 0.0
    if cur_start is not None and trough <= threshold:
        events.append({"start": str(cur_start.date()), "trough": str(trough_date.date()),
                       "recover": "未收复", "depth_pct": round(trough * 100, 2),
                       "days": (dd.index[-1] - cur_start).days})
    return sorted(events, key=lambda e: e["depth_pct"])


def _var_cvar(nav, q=0.05):
    """周收益的 VaR/CVaR：最差 q 分位的周收益(VaR)，及最差 q 尾部的平均(CVaR)。"""
    wk = nav.resample("W").last().dropna().pct_change().dropna()
    if len(wk) < 20:
        return None, None
    var = float(np.quantile(wk, q))
    cvar = float(wk[wk <= var].mean())
    return round(var * 100, 2), round(cvar * 100, 2)


def _worst_month_pct(nav):
    m = nav.resample("ME").last().pct_change().dropna()
    return round(float(m.min()) * 100, 2) if len(m) else None


def _downside_dev_ann(nav):
    """下行波动（年化）：只算负日收益的标准差，不罚上涨。"""
    ret = nav.pct_change().dropna()
    neg = ret[ret < 0]
    return round(float(neg.std() * np.sqrt(244)) * 100, 2) if len(neg) > 5 else None


def _tail_profile(nav, label):
    dur_days, _ = _max_dd_duration_days(nav)
    var, cvar = _var_cvar(nav)
    m = compute_metrics(nav)
    return {
        "label": label,
        "cagr_pct": m.get("cagr_pct"),
        "sharpe": m.get("sharpe"),
        "max_drawdown_pct": m.get("max_drawdown_pct"),
        "max_dd_duration_days": dur_days,
        "weekly_var5_pct": var,
        "weekly_cvar5_pct": cvar,
        "worst_month_pct": _worst_month_pct(nav),
        "downside_dev_ann_pct": _downside_dev_ann(nav),
        "drawdown_events_le10pct": _drawdown_events(nav, -0.10),
    }


def main():
    ensure_dirs()
    score, open_w, close_w = aligned_wides()
    legs = _legs(score, close_w)
    eligible = combine(build_filter_masks(legs["double_low"]), ["maturity"])

    # 三条 RP 腿的权重表 + RP_three 组合（用 multi_leg 固化的默认风险平价配比）
    leg_w = {
        name: topn_weights(
            legs[name], eligible, N_HOLD, BUFFER, rebalance_freq="W",
            execution_open_wide=open_w,
        )
        for name in RP_THREE_LEGS
    }
    rp_merged = combine_weights([leg_w[n] for n in RP_THREE_LEGS], list(RP_THREE_DEFAULT_COEFFS))

    navs = {
        "low_premium": _run_weights(leg_w["low_premium"], open_w, close_w).nav,
        "cb_lowvol": _run_weights(leg_w["cb_lowvol"], open_w, close_w).nav,
        "RP_three": _run_weights(rp_merged, open_w, close_w).nav,
    }

    out = {"is_end": IS_END, "oos_start": OOS_START,
           "coeffs": dict(zip(RP_THREE_LEGS, RP_THREE_DEFAULT_COEFFS)),
           "full": {}, "oos": {}}
    for name, nav in navs.items():
        out["full"][name] = _tail_profile(nav, name)
        out["oos"][name] = _tail_profile(_slice(nav, start=OOS_START), name)

    _report(out)


def _report(out):
    def block(seg, title):
        S = out[seg]
        lines = [f"## {title}\n"]
        lines.append("| 指标 | low_premium 进攻 | cb_lowvol 防守 | RP_three 组合 |")
        lines.append("| --- | --- | --- | --- |")
        rows = [
            ("年化收益%", "cagr_pct"),
            ("夏普", "sharpe"),
            ("最大回撤%", "max_drawdown_pct"),
            ("最长回撤持续(天)", "max_dd_duration_days"),
            ("周VaR(5%)%", "weekly_var5_pct"),
            ("周CVaR(5%尾部均值)%", "weekly_cvar5_pct"),
            ("最差单月%", "worst_month_pct"),
            ("下行波动(年化)%", "downside_dev_ann_pct"),
        ]
        for disp, key in rows:
            lines.append(f"| {disp} | {S['low_premium'][key]} | {S['cb_lowvol'][key]} | {S['RP_three'][key]} |")
        lines.append("")
        # 回撤事件清单（每个对象列各自≥10%的回撤段数）
        lines.append(f"**{title} 显著回撤事件（跌幅 ≥10% 的段，按深度排序）**\n")
        for name in ("low_premium", "cb_lowvol", "RP_three"):
            evs = S[name]["drawdown_events_le10pct"]
            if not evs:
                lines.append(f"- {name}：无 ≥10% 的回撤段。")
                continue
            lines.append(f"- {name}（共 {len(evs)} 段）：")
            for e in evs[:5]:
                lines.append(f"    - {e['depth_pct']}%，{e['start']}→谷{e['trough']}→{e['recover']}，持续 {e['days']} 天")
        lines.append("")
        return lines

    lines = ["# 进攻腿尾部风险刻画：low_premium vs cb_lowvol vs RP_three\n"]
    lines.append(f"口径 N={N_HOLD} 周度 到期过滤 缓冲带x2 20bp；IS ≤{IS_END}，OOS ≥{OOS_START}。")
    lines.append(f"RP_three 配比（风险平价默认）：{out['coeffs']}。\n")
    lines.append("尾部风险不能只看一个最大回撤数字：跌得深、趴得久、尾部厚、最差月狠，是四件不同的事。\n")

    lines += block("full", "全样本")
    lines += block("oos", "样本外（2023+）")

    # 综合判断：全样本和 OOS 要分开讲，压尾部的机制不一样
    f, o = out["full"], out["oos"]
    lp_f, rp_f, lv_f = f["low_premium"], f["RP_three"], f["cb_lowvol"]
    lp_o, rp_o, lv_o = o["low_premium"], o["RP_three"], o["cb_lowvol"]
    dd_cut_f = lp_f["max_drawdown_pct"] - rp_f["max_drawdown_pct"]
    dd_cut_o = lp_o["max_drawdown_pct"] - rp_o["max_drawdown_pct"]
    lines.append("## 综合判断\n")
    lines.append(f"- 进攻腿 low_premium 尾部确实凶：全样本最大回撤 {lp_f['max_drawdown_pct']}%、"
                 f"最长趴 {lp_f['max_dd_duration_days']} 天、周 CVaR(5%) {lp_f['weekly_cvar5_pct']}%，"
                 f"OOS 段也有 {lp_o['max_drawdown_pct']}%。这是它单独不能用的原因。")
    lines.append(f"- **全样本靠分散压尾部**：RP_three 全样本最大回撤 {rp_f['max_drawdown_pct']}%（比进攻腿"
                 f"压掉 {round(dd_cut_f,1)} 个点），但要注意这一段里 cb_lowvol 自己也吃过 "
                 f"{lv_f['max_drawdown_pct']}% 回撤（2020-2021），并不比进攻腿轻多少，所以全样本组合回撤最浅"
                 f"主要靠三腿最深时点不重合的分散，不是某条腿单独托住的。")
    lines.append(f"- **OOS 靠防守腿压尾部**：到了 2023+（RP_three 真正发挥期），cb_lowvol 才显防守本色，"
                 f"OOS 最大回撤仅 {lv_o['max_drawdown_pct']}%、无 ≥10% 的回撤段、周 CVaR 仅 {lv_o['weekly_cvar5_pct']}%；"
                 f"它把组合 OOS 回撤从进攻腿的 {lp_o['max_drawdown_pct']}% 压到 {rp_o['max_drawdown_pct']}%"
                 f"（压掉 {round(dd_cut_o,1)} 个点）。")
    lines.append(f"- **结论**：进攻腿的尾部风险真实且可观，组合不是消灭它而是显著削平它。给老板讲 RP_three 时这条"
                 f"边界要配这张表讲：组合的回撤优势来自'进攻腿出力、防守腿托底 + 三腿分散'的结构，"
                 f"而防守腿的托底能力本身有 regime 性（它在 2020-2021 也失手过）。一旦低波因子在某种 regime 下失效，"
                 f"进攻腿 -30% 级别的尾部会重新暴露，这正是不无条件替换主策略、要并行监控的理由。\n")

    report = "\n".join(lines)
    (REPORTS_DIR / "tail_risk.md").write_text(report, encoding="utf-8")
    (REPORTS_DIR / "tail_risk.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(report)
    print(f"\n[tail_risk] 已写入 {REPORTS_DIR/'tail_risk.md'} 和 .json")


if __name__ == "__main__":
    main()
