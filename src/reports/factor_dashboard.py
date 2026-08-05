"""因子对比仪表盘:有价值因子 + Amihud + 动态余额(研究案例)。

与主策略仪表盘(dashboard.py)并列,输出到 reports/。统一回测口径:
主策略资格过滤 · 周频 · 信号日冻结 · 下一交易日开盘 · Top20 + 2倍缓冲 ·
单边20bp · stale_mark_to_cash 历史终值代理(研究口径,非可执行实盘)。

每个因子:累计净值曲线 + 逐年收益 + 逐年最大回撤。单因子额外报
Rank IC / ICIR / Q1-Q5(与主策略因子库同一口径)。Amihud=冻结观察,
动态余额=已证否(2026-08-04),均明确标注,不冒充可交易策略。
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.backtest.loader import aligned_wides
from src.backtest.metrics import _max_drawdown, compute_metrics
from src.backtest.portfolio import topn_target_builder
from src.backtest.recent_attribution import (
    build_opportunity_rows, complete_signal_windows,
)
from src.backtest.research_eligibility import observed_signal_day_mask
from src.backtest.run_amihud_cost_comparison import _load_benchmark, _normalise_nav
from src.backtest.run_factor_library_ic import (
    _load_wides, attach_factor, factor_diagnostic,
)
from src.backtest.runner import run_cb_backtest
from src.config import REPORTS_DIR, ensure_dirs
from src.strategy.dynamic_balance_factor import build_balance_shock_20
from src.strategy.filters import main_strategy_eligible
from src.strategy.liquidity_return_factors import build_liquidity_return_signals
from src.strategy.multi_leg import (
    build_dl_dv_blend_target_builder, build_rp_three_target_builder,
    leg_signals,
)
from src.strategy.recent_factors import simple_returns
from src.strategy.signals import make_score

COST_BPS = 20.0
N_HOLD = 20
BUFFER_MULT = 2.0
TERMINAL_VALUE_POLICY = "stale_mark_to_cash"
COMPOSITE = "data/balance_history/balance_observations_factor_input_composite.csv"
PHASES = [("2018-2022", "2018-01-01", "2022-12-31"),
          ("2023-2024", "2023-01-01", "2024-12-31"),
          ("2025+", "2025-01-01", None)]

# 因子定义:kind=single 单因子(报IC), combo 组合策略, research 研究案例
FACTOR_SPEC = [
    ("double_low", "双低", "single", "KEEP_CORE_MONITOR", "主策略基线"),
    ("low_premium", "低转股溢价", "single", "REGIME_COMPONENT", "进攻/风格腿"),
    ("cb_lowvol_60", "转债60日低波", "single", "DEFENSIVE_COMPONENT", "防守腿"),
    ("deep_value", "深度价值", "single", "COMBINATION_CANDIDATE", "组合候选"),
    ("rp_three", "RP_three 三腿风险平价", "combo", "COMBINATION_CANDIDATE",
     "低溢价+低波+债底 (0.1443/0.4557/0.4000)"),
    ("dl_dv_blend", "双低+深度价值 50/50", "combo", "COMBINATION_CANDIDATE",
     "防御混合"),
    ("cb_amihud_120", "转债Amihud 120日", "single", "FREEZE_OBSERVE",
     "IC过闸但组合联合门槛未过,冻结观察"),
    ("balance_shock_20", "动态余额供给冲击", "research", "REJECTED",
     "2026-08-04证否:IC负/方向反转,曲线仅供研究展示,非可交易"),
]
COLORS = {
    "double_low": "#D1495B", "low_premium": "#E76F51", "cb_lowvol_60": "#F4A261",
    "deep_value": "#2A9D8F", "rp_three": "#0F766E", "dl_dv_blend": "#B45309",
    "cb_amihud_120": "#00798C", "balance_shock_20": "#6B7280",
    "benchmark": "#111827",
}


def _per_year_drawdown(nav: pd.Series) -> dict:
    """按自然年切片计算年内最大回撤(compute_metrics只给全期MDD)。"""
    out = {}
    for year, chunk in nav.groupby(nav.index.year):
        if len(chunk) > 1:
            out[int(year)] = round(_max_drawdown(chunk) * 100.0, 2)
    return out


def build_single_signals(raw, close_wide):
    """5个单因子的评分wide(低分=买,与主策略同向)。"""
    (fields, _sh, _sl, _sc, _sa, cb_volume, _mat, _iss) = _load_wides(
        raw.index, raw.columns)
    price = fields["bond_price"]
    premium = fields["premium_em_pct"]
    floor = fields["bond_floor"].where(fields["bond_floor"] > 0)
    conversion = fields["conv_value_em"]
    returns = simple_returns(close_wide)
    liquidity = build_liquidity_return_signals(close_wide, cb_volume)
    return {
        "double_low": raw,
        "low_premium": premium,
        "cb_lowvol_60": returns.rolling(60, min_periods=30).std(),
        "deep_value": (0.5 * conversion.rank(axis=1, pct=True)
                       + 0.5 * (price / floor).rank(axis=1, pct=True)
                       ).where(conversion.notna() & floor.notna()),
        "cb_amihud_120": liquidity["cb_amihud_120"],
    }


def build_balance_factor_wide(raw, calendar, signal_dates):
    """动态余额因子转宽表(仅factor_eligible的PIT样本)。"""
    events = pd.read_csv(COMPOSITE, dtype={"bond_code": str})
    lg = build_balance_shock_20(events, calendar, signal_dates=signal_dates)
    elig = lg[lg["factor_eligible"] == True]
    wide = elig.pivot_table(index="signal_date", columns="bond_code",
                            values="balance_shock_20", aggfunc="first")
    wide.index = pd.DatetimeIndex(wide.index)
    # reindex 到完整交易日历+全券列:早期无余额数据的调仓日为全NaN(空仓),
    # 避免 topn_target_builder 的 score.loc[day] 缺日 KeyError。
    wide = wide.reindex(index=pd.DatetimeIndex(calendar), columns=raw.columns)
    return wide


def _run_one(raw, open_wide, close_wide, eligible, builder):
    result = run_cb_backtest(
        raw, open_wide, close_wide, n_hold=N_HOLD, freq="W",
        cost_bps=COST_BPS, target_weight_builder=builder,
        terminal_value_policy=TERMINAL_VALUE_POLICY)
    return result


def compute_all(raw, open_wide, close_wide, eligible, single_sigs,
                balance_wide, legs):
    """对8个因子跑统一Top20回测,返回 navs / metrics / peryear_dd。"""
    builders = {}
    for name in ("double_low", "low_premium", "cb_lowvol_60", "deep_value",
                 "cb_amihud_120"):
        builders[name] = topn_target_builder(
            single_sigs[name], eligible, N_HOLD, BUFFER_MULT)
    builders["balance_shock_20"] = topn_target_builder(
        balance_wide, eligible, N_HOLD, BUFFER_MULT)
    builders["rp_three"] = build_rp_three_target_builder(
        legs, eligible, n_hold=N_HOLD, buffer_mult=BUFFER_MULT)
    builders["dl_dv_blend"] = build_dl_dv_blend_target_builder(
        single_sigs["double_low"], single_sigs["deep_value"], eligible,
        dl_weight=0.5, n_hold=N_HOLD, buffer_mult=BUFFER_MULT)

    navs, metrics, peryear_dd, common = {}, {}, {}, None
    for name, _lbl, _kind, _st, _note in FACTOR_SPEC:
        result = _run_one(raw, open_wide, close_wide, eligible, builders[name])
        idx = pd.DatetimeIndex(result.nav.index)
        common = idx if common is None else common.union(idx)
        navs[name] = _normalise_nav(result.nav)
        metrics[name] = compute_metrics(result.nav, result.turnover)
        peryear_dd[name] = _per_year_drawdown(result.nav)
    bench = _load_benchmark(common)
    navs["benchmark"] = _normalise_nav(bench)
    metrics["benchmark"] = compute_metrics(bench)
    return navs, metrics, peryear_dd, common


def compute_single_ic(raw, open_wide, close_wide, eligible, single_sigs,
                      balance_wide):
    """单因子(含Amihud/动态余额)三相位IC/ICIR/Q1-Q5。组合不算IC。"""
    windows = complete_signal_windows(close_wide.index, freq="W")
    base = build_opportunity_rows(raw, open_wide, close_wide, eligible,
                                  windows, n_hold=N_HOLD,
                                  buffer_mult=BUFFER_MULT,
                                  missing_exit_policy="drop")
    wides = dict(single_sigs)
    wides["balance_shock_20"] = balance_wide
    ic = {}
    for name, wide in wides.items():
        rows = attach_factor(base, wide)
        per = {}
        for pname, start, end in PHASES:
            s = pd.Timestamp(start) if start else None
            e = pd.Timestamp(end) if end else None
            d = factor_diagnostic(rows, start=s, end=e)
            per[pname] = {k: d.get(k) for k in (
                "coverage_pct", "rank_ic_mean", "rank_ic_ir",
                "rank_ic_hac_p", "q1_minus_q5_weekly_pct", "q1_minus_q5_hac_p")}
        ic[name] = per
    return ic


def _fmt(v, pct=False, dp=2):
    if v is None or (isinstance(v, float) and (np.isnan(v))):
        return "—"
    return f"{float(v):.{dp}f}%" if pct else f"{float(v):.{dp}f}"


def _nav_chart(navs, common):
    import plotly.graph_objects as go
    import plotly.io as pio
    fig = go.Figure()
    frame = pd.DataFrame(navs).reindex(common).ffill()
    for name, _lbl, kind, _st, _note in FACTOR_SPEC:
        lbl = dict((s[0], s[1]) for s in FACTOR_SPEC)[name]
        dash = "dot" if kind == "research" else None
        w = 2.6 if name == "double_low" else 1.6
        fig.add_trace(go.Scatter(
            x=frame.index, y=frame[name], name=lbl,
            line=dict(color=COLORS[name], width=w, dash=dash)))
    fig.add_trace(go.Scatter(
        x=frame.index, y=frame["benchmark"], name="中证转债指数",
        line=dict(color=COLORS["benchmark"], width=1.8, dash="dash")))
    fig.update_layout(
        title="有价值因子统一回测净值(Top20·周频·2倍缓冲·20bp·stale_mark_to_cash代理)",
        yaxis_title="累计净值(起点=1)", template="plotly_white",
        height=560, hovermode="x unified",
        legend=dict(orientation="h", y=-0.15))
    return pio.to_html(fig, include_plotlyjs=False, full_html=False)


def _metrics_table(metrics):
    hdr = "<tr><th>因子</th><th>状态</th><th>CAGR</th><th>夏普</th><th>最大回撤</th><th>Calmar</th><th>年换手</th><th>说明</th></tr>"
    body = ""
    for name, lbl, kind, st, note in FACTOR_SPEC:
        m = metrics[name]
        body += (f"<tr><td>{lbl}</td><td>{st}</td>"
                 f"<td>{_fmt(m.get('cagr_pct'),1)}</td>"
                 f"<td>{_fmt(m.get('sharpe'))}</td>"
                 f"<td>{_fmt(m.get('max_drawdown_pct'),1)}</td>"
                 f"<td>{_fmt(m.get('calmar'))}</td>"
                 f"<td>{_fmt(m.get('annual_turnover_pct'),0)}</td>"
                 f"<td class='note'>{note}</td></tr>")
    return f"<table>{hdr}{body}</table>"


def _peryear_table(metrics, peryear_dd):
    years = sorted({y for name, *_ in FACTOR_SPEC for y in metrics[name].get("by_year_pct", {})})
    hdr = "<tr><th>因子</th>" + "".join(f"<th>{y}</th>" for y in years) + "</tr>"
    body = ""
    for name, lbl, *_ in FACTOR_SPEC:
        by = metrics[name].get("by_year_pct", {})
        dd = peryear_dd.get(name, {})
        cells = ""
        for y in years:
            r = by.get(y); d = dd.get(y)
            if r is None:
                cells += "<td>—</td>"
            else:
                cells += f"<td>{r:.1f}%<br><span class='dd'>{('' if d is None else f'{d:.1f}%')}</span></td>"
        body += f"<tr><td>{lbl}</td>{cells}</tr>"
    return f"<p class='cap'>逐年收益(上)与年内最大回撤(下,灰)</p><table>{hdr}{body}</table>"


def _ic_table(ic):
    hdr = "<tr><th>单因子</th><th>相位</th><th>覆盖%</th><th>RankIC</th><th>ICIR</th><th>IC HAC-p</th><th>Q1-Q5周%</th></tr>"
    body = ""
    for name, lbl, kind, *_ in FACTOR_SPEC:
        if name not in ic:
            continue
        for i, (pname, _s, _e) in enumerate(PHASES):
            d = ic[name][pname]
            first = f"<td rowspan='3'>{lbl}</td>" if i == 0 else ""
            body += (f"<tr>{first}<td>{pname}</td>"
                     f"<td>{_fmt(d.get('coverage_pct'),0,1)}</td>"
                     f"<td>{_fmt(d.get('rank_ic_mean'),dp=4)}</td>"
                     f"<td>{_fmt(d.get('rank_ic_ir'),dp=3)}</td>"
                     f"<td>{_fmt(d.get('rank_ic_hac_p'),dp=3)}</td>"
                     f"<td>{_fmt(d.get('q1_minus_q5_weekly_pct'),dp=4)}</td></tr>")
    return (f"<p class='cap'>单因子IC(正IC=低分预期高收益,即因子假设成立;组合不计IC)</p>"
            f"<table>{hdr}{body}</table>")


_CSS = """<style>
body{font-family:'Segoe UI','Microsoft YaHei',sans-serif;margin:24px;color:#1f2937;background:#fafaf9}
h1{font-size:22px}h2{font-size:16px;margin-top:28px;border-left:4px solid #0f766e;padding-left:8px}
.meta{color:#6b7280;font-size:13px}
table{border-collapse:collapse;margin:8px 0;font-size:13px;width:100%}
th,td{border:1px solid #e5e7eb;padding:5px 8px;text-align:center}
th{background:#f3f4f6}td.note{text-align:left;color:#4b5563;font-size:12px}
.dd{color:#9ca3af;font-size:11px}.cap{font-size:13px;color:#374151;margin:14px 0 2px}
.warn{background:#fef2f2;border-left:4px solid #dc2626;padding:8px 12px;font-size:13px;margin:10px 0}
</style>"""


def _embed_plotlyjs(body):
    from plotly.offline import get_plotlyjs
    return body.replace("</head>", f"<script>{get_plotlyjs()}</script>\n</head>", 1)


def assemble(nav_html, metrics, peryear_dd, ic, cutoff):
    gen = dt.datetime.now().isoformat(timespec="seconds")
    warn = ("<div class='warn'>研究口径提醒:曲线用 stale_mark_to_cash 历史终值代理,"
            "非可执行实盘业绩。<b>动态余额已于 2026-08-04 证否</b>(IC负、方向反转),"
            "此处曲线仅为研究留痕,不进主策略/组合/纸面盘。Amihud 为冻结观察(组合联合门槛未过)。</div>")
    html = (f"<!DOCTYPE html><html><head><meta charset='utf-8'>"
            f"<title>因子对比仪表盘</title>{_CSS}</head><body>"
            f"<h1>可转债因子对比仪表盘</h1>"
            f"<p class='meta'>数据截止 {cutoff} · 生成 {gen} · "
            f"统一口径 Top20/周频/2倍缓冲/20bp</p>{warn}"
            f"<h2>累计净值曲线</h2>{nav_html}"
            f"<h2>指标汇总</h2>{_metrics_table(metrics)}"
            f"<h2>逐年收益 / 回撤</h2>{_peryear_table(metrics, peryear_dd)}"
            f"<h2>单因子 IC / Q1-Q5</h2>{_ic_table(ic)}"
            f"</body></html>")
    return _embed_plotlyjs(html)


def run(report_date=None):
    ensure_dirs()
    today = report_date or dt.date.today().isoformat()
    _score, open_wide, close_wide = aligned_wides()
    raw = make_score("raw").reindex(index=close_wide.index, columns=close_wide.columns)
    eligible = main_strategy_eligible(raw) & observed_signal_day_mask(raw, close_wide)
    single_sigs = build_single_signals(raw, close_wide)
    windows = complete_signal_windows(close_wide.index, freq="W")
    sig_dates = list(windows["signal_date"])
    balance_wide = build_balance_factor_wide(raw, close_wide.index, sig_dates)
    legs = leg_signals(raw.index, raw.columns, close_wide)
    navs, metrics, peryear_dd, common = compute_all(
        raw, open_wide, close_wide, eligible, single_sigs, balance_wide, legs)
    ic = compute_single_ic(raw, open_wide, close_wide, eligible,
                           single_sigs, balance_wide)
    nav_html = _nav_chart(navs, common)
    html = assemble(nav_html, metrics, peryear_dd, ic, str(common[-1].date()))
    out = REPORTS_DIR / f"factor_dashboard_{today}.html"
    out.write_text(html, encoding="utf-8")
    # 同时存结构化数据
    data = {"generated_at": dt.datetime.now().isoformat(timespec="seconds"),
            "cutoff": str(common[-1].date()), "cost_bps": COST_BPS,
            "metrics": {k: {kk: vv for kk, vv in v.items() if kk != "by_year_pct"}
                        | {"by_year_pct": v.get("by_year_pct", {})}
                        for k, v in metrics.items()},
            "per_year_drawdown": peryear_dd, "single_factor_ic": ic}
    (REPORTS_DIR / f"factor_dashboard_{today}.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2, default=str), encoding="utf-8")
    print(f"[factor-dashboard] wrote {out}")
    return str(out)


if __name__ == "__main__":
    run()
