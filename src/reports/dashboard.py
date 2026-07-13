"""可转债策略可视化仪表盘：一条命令生成自包含 Plotly 单页 HTML。

用法（仓库根）：
    py -3.14 -B -m src.reports.dashboard
产出 reports/dashboard_<日期>.html，双击用浏览器打开。

设计见 docs/superpowers/specs/2026-06-24-strategy-dashboard-design.md。
任一数据源缺失只降级该区块为"暂无数据"占位，不让整页崩。

数据流（只读不重算原则）：
    回测净值/回撤/分年   实时调 runner.run_cb_backtest（主策略 baseline_buffer）
    多策略风险收益对比   读 reports/drawdown_optimizations_*.json 缓存
    模拟盘持仓           读 data/paper/<信号日>/<策略>/orders.csv
"""
from __future__ import annotations

import datetime as dt
import glob
import html
import json
import os

import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio

from src.config import DATA_DIR, REPORTS_DIR, ensure_dirs

_PLACEHOLDER = '<div class="placeholder">暂无数据：{reason}</div>'
_PAPER_STRATEGIES = ["baseline_buffer", "layered_vol18_floor70", "rp_three", "dl_dv_blend"]


# ---------------------------------------------------------------------------
# 采集层：三类数据分而治之
# ---------------------------------------------------------------------------

def collect_backtest() -> dict | None:
    """实时跑主策略与 RP_three，返回净值/基准/指标，供曲线对比。

    净值序列在引擎里算出，老脚本画完图即丢弃、JSON 里没有；这里直接调引擎门面
    拿 result.nav，自然得到净值曲线数据，且不污染既有脚本。面板缺失返回 None。
    RP_three 失败（如字段缺失）不影响主策略展示，单独降级为 None。
    """
    try:
        from src.backtest.benchmark import load_cbond_index
        from src.backtest.loader import aligned_wides
        from src.backtest.metrics import compute_metrics
        from src.backtest.runner import run_cb_backtest
        from src.strategy.filters import main_strategy_eligible
        from src.strategy.signals import make_score

        score, open_w, close_w = aligned_wides()
        raw = make_score("raw").reindex(index=score.index, columns=score.columns)
        # 主策略 2026-07-05 起纳入正股质量筛，回测口径与纸面盘选券一致
        eligible = main_strategy_eligible(raw)
        result = run_cb_backtest(raw, open_w, close_w, n_hold=20, freq="W",
                                 cost_bps=10.0, eligible_wide=eligible, buffer_mult=2.0)
        bench = load_cbond_index()
        metrics = compute_metrics(result.nav, result.turnover, bench)
    except Exception as exc:  # noqa: BLE001 - 回测区块失败降级为占位，不拖垮整页
        # try 必须罩住全流程：只护 import/aligned_wides 时，后半段任何异常都会
        # 让整个 run() 崩掉，违背"任一数据缺失显示占位不崩"的承诺
        print(f"[dashboard] 回测区块生成失败，降级为占位：{exc!r}")
        return None
    bench_aligned = None
    if bench is not None:
        bench_aligned = bench.reindex(result.nav.index).ffill().dropna()
    out = {"nav": result.nav, "benchmark": bench_aligned, "metrics": metrics}

    # 叠加组合候选 RP_three 净值（同口径 10bp），用于和双低主策略对比曲线。
    rp = _collect_rp_three(score, open_w, close_w)
    if rp is not None:
        out["rp_three_nav"] = rp["nav"]
        out["rp_three_metrics"] = rp["metrics"]
    return out


def _collect_rp_three(score, open_w, close_w) -> dict | None:
    """RP_three 组合净值（风险平价 low_premium+cb_lowvol+debt_floor，固定配比）。失败返回 None。"""
    try:
        from src.backtest.metrics import compute_metrics
        from src.backtest.runner import run_cb_backtest
        from src.strategy.filters import build_filter_masks, combine
        from src.strategy.multi_leg import (RP_THREE_DEFAULT_COEFFS, build_rp_three_weights,
                                            leg_signals)
        from src.strategy.signals import make_score

        raw = make_score("raw").reindex(index=score.index, columns=score.columns)
        eligible = combine(build_filter_masks(raw), ["maturity"])
        legs = leg_signals(score.index, score.columns, close_w)
        weights = build_rp_three_weights(legs, eligible, coeffs=list(RP_THREE_DEFAULT_COEFFS),
                                         n_hold=20, buffer_mult=2.0)
        # score_wide 传 raw 信号而非权重表：引擎用它做候选资格判定，
        # 权重表当 score 传只是碰巧能跑（权重行恰好稠密），不符合接口约定
        result = run_cb_backtest(raw, open_w, close_w, n_hold=20, freq="W",
                                 cost_bps=10.0, target_weight_wide=weights)
        return {"nav": result.nav, "metrics": compute_metrics(result.nav, result.turnover)}
    except Exception:  # noqa: BLE001 - 组合候选失败不应拖垮整个仪表盘
        return None



def collect_optimizations() -> list | None:
    """读最新一份 drawdown_optimizations JSON，提取各变体收益/回撤/夏普。无则 None。"""
    paths = sorted(glob.glob(str(REPORTS_DIR / "drawdown_optimizations_*.json")))
    if not paths:
        return None
    source_path = paths[-1]
    source_file = os.path.basename(source_path)
    source_date = source_file.removeprefix("drawdown_optimizations_").removesuffix(".json")
    try:
        with open(source_path, encoding="utf-8") as source:
            data = json.load(source)
    except (OSError, json.JSONDecodeError):
        return None
    out = []
    for v in data.get("variants", []):
        m = v.get("cost_20", {}).get("full")
        if not m:
            continue
        out.append({"label": v.get("label", "?"),
                    "cagr": float(m["cagr_pct"]),
                    "mdd": abs(float(m["max_drawdown_pct"])),
                    "sharpe": float(m["sharpe"]),
                    "cache_source_file": source_file,
                    "cache_source_date": source_date,
                    "cache_data_end": str(m.get("end") or "")})
    return out or None


def collect_freshness() -> dict | None:
    """面板最新日的横截面健康度 + 各策略最新信号日。失败返回 None，页面照常出。

    项目多次事故（新券独占面板、字段塌缩、缓存冻结）共同点都是"数据静默变旧变稀"，
    这里把关键体征放到仪表盘第一行，打开第一眼就能看出不对劲。
    """
    try:
        panel = pd.read_csv(DATA_DIR / "daily" / "double_low_panel.csv",
                            dtype={"bond_code": str}, parse_dates=["date"])
        last_day = panel["date"].max()
        last = panel[panel["date"] == last_day]
        out = {
            "panel_end": str(last_day.date()),
            "n_bonds_last_day": int(last["double_low"].notna().sum()),
            "premium_covered": int(last["premium_em_pct"].notna().sum()),
            "signal_dates": {},
        }
        paper_dir = DATA_DIR / "paper"
        if paper_dir.exists():
            days = sorted(d.name for d in paper_dir.iterdir()
                          if d.is_dir() and d.name.startswith("20"))
            for strat in _PAPER_STRATEGIES:
                for day in reversed(days):
                    if (paper_dir / day / strat / "orders.csv").exists():
                        out["signal_dates"][strat] = day
                        break
        return out
    except Exception:  # noqa: BLE001 - 健康行是附加信息，失败不拖垮仪表盘
        return None


def _freshness_line(f: dict | None) -> str:
    """把健康度 dict 渲染成一行文字（纯函数）。None 优雅退化为空串。"""
    if not f:
        return ""
    # panel_end 必须渲染出来："数据静默变旧"正是这行要防的头号事故
    line = (f"面板最新日 {f.get('panel_end')} ｜ 最新横截面 {f.get('n_bonds_last_day')} 只券"
            f"（premium 覆盖 {f.get('premium_covered')}）")
    sig = f.get("signal_dates") or {}
    if sig:
        line += " ｜ 信号日：" + "，".join(f"{k} {v}" for k, v in sig.items())
    return line


def collect_paper() -> dict:
    """读最新信号日各策略的持仓权重，并附 P&L（口径 A 区间盈亏 + 口径 B 盯市净值）。

    无产物返回空 dict（不抛错）。P&L 用 src.paper_trading.pnl 的纯函数计算。
    """
    paper_dir = DATA_DIR / "paper"
    if not paper_dir.exists():
        return {}
    day_dirs = sorted(d for d in glob.glob(str(paper_dir / "2*")) if os.path.isdir(d))
    if not day_dirs:
        return {}
    latest = day_dirs[-1]
    signal_date = os.path.basename(latest)
    out: dict = {"signal_date": signal_date, "holdings": {}, "nav": {}, "periods": {},
                 "actual_accounts": {}, "actual_holdings": {}, "actual_nav": {},
                 "actual_pending": pd.DataFrame(), "redemption_alerts": pd.DataFrame()}
    try:
        from src.paper_trading import pnl
    except ImportError:
        pnl = None
    for strat in _PAPER_STRATEGIES:
        # 持仓图需要最新信号日目录下的订单；但 rp_three 的信号日可能因字段护栏
        # 回退到更早的目录，订单不在最新目录时仍要算它的 P&L 曲线，不能整个跳过
        orders = os.path.join(latest, strat, "orders.csv")
        if os.path.exists(orders):
            try:
                df = pd.read_csv(orders, dtype={"bond_code": str})
            except OSError:
                df = None
            if df is not None and "target_weight" in df.columns:
                held = df[pd.to_numeric(df["target_weight"], errors="coerce") > 0].copy()
                if len(held):
                    held = held.sort_values("target_weight", ascending=False)
                    keep = [c for c in ["bond_code", "bond_name", "target_weight"] if c in held.columns]
                    out["holdings"][strat] = held[keep]
        if pnl is not None:
            nav_res = pnl.paper_nav(strat)
            if nav_res is not None:
                out["nav"][strat] = nav_res["nav"]
            periods = pnl.holding_period_pnl(strat)
            if periods:
                out["periods"][strat] = periods
    try:
        from src.paper_trading import realistic_account

        actual = realistic_account.account_summary()
        out["actual_accounts"] = actual.get("accounts", {})
        out["actual_holdings"] = actual.get("holdings", {})
        out["actual_nav"] = actual.get("nav", {})
        pending_path = realistic_account.PENDING_PATH
        if pending_path.exists():
            pending = pd.read_csv(pending_path, dtype=str).fillna("")
            active = pending.get("status", pd.Series(dtype=str)).isin(["PLANNED", "PARTIAL"])
            out["actual_pending"] = pending[active].copy()
    except Exception as exc:  # noqa: BLE001 - legacy estimates remain visible
        print(f"[dashboard] 现实纸面账户读取失败，保留旧估算：{exc!r}")

    try:
        from src.paper_trading.redemption_guard import enrich, load_guard

        guard = load_guard()
        alerts = []
        for strat, held in list(out["actual_holdings"].items()):
            marked = enrich(held, guard)
            out["actual_holdings"][strat] = marked
            action = marked.get("redemption_action", pd.Series(index=marked.index, dtype=object))
            risky = marked[action.eq("EXIT_BLOCK_BUY")].copy()
            if not risky.empty:
                risky["strategy"] = strat
                alerts.append(risky)
        if alerts:
            out["redemption_alerts"] = pd.concat(alerts, ignore_index=True)
    except Exception as exc:  # noqa: BLE001 - holdings remain visible on degradation
        print(f"[dashboard] 强赎风险标记读取失败：{exc!r}")

    # Actual account data is preferred. Legacy target-weight estimates remain as an
    # explicitly labelled comparison and preserve the pre-migration audit history.
    useful = (out["actual_accounts"] or out["holdings"] or out["nav"] or out["periods"])
    return out if useful else {}


# ---------------------------------------------------------------------------
# 绘图层：每类数据 → 一个 Plotly Figure（全中文标签）
# ---------------------------------------------------------------------------

def _nav_figure(nav: pd.Series, benchmark: pd.Series | None,
                rp_nav: pd.Series | None = None) -> go.Figure:
    fig = go.Figure()
    base = nav / nav.iloc[0]
    fig.add_trace(go.Scatter(x=base.index, y=base.values,
                             name="双低主策略（研究回测）", mode="lines"))
    if rp_nav is not None and len(rp_nav):
        r = rp_nav / rp_nav.iloc[0]
        fig.add_trace(go.Scatter(x=r.index, y=r.values, name="RP_three 组合候选", mode="lines"))
    if benchmark is not None and len(benchmark):
        b = benchmark / benchmark.iloc[0]
        fig.add_trace(go.Scatter(x=b.index, y=b.values, name="中证转债指数", mode="lines"))
    fig.update_layout(title="研究回测净值曲线（起点=1.0）", xaxis_title="日期",
                      yaxis_title="净值", hovermode="x unified")
    return fig


def _drawdown_figure(nav: pd.Series, rp_nav: pd.Series | None = None) -> go.Figure:
    fig = go.Figure()
    base = nav / nav.iloc[0]
    dd = (base / base.cummax() - 1.0) * 100
    fig.add_trace(go.Scatter(x=dd.index, y=dd.values, name="双低主策略", fill="tozeroy",
                             line=dict(color="#dc2626")))
    if rp_nav is not None and len(rp_nav):
        r = rp_nav / rp_nav.iloc[0]
        rdd = (r / r.cummax() - 1.0) * 100
        fig.add_trace(go.Scatter(x=rdd.index, y=rdd.values, name="RP_three 组合候选",
                                 line=dict(color="#2563eb")))
    fig.update_layout(title="回撤水位图", xaxis_title="日期", yaxis_title="回撤 %",
                      hovermode="x unified")
    return fig


def _year_figure(by_year_pct: dict, rp_by_year: dict | None = None) -> go.Figure:
    years = list(by_year_pct.keys())
    vals = [float(by_year_pct[y]) for y in years]
    fig = go.Figure(go.Bar(x=years, y=vals, name="双低主策略", marker_color="#2563eb"))
    if rp_by_year:
        rp_vals = [float(rp_by_year.get(y, 0.0)) for y in years]
        fig.add_trace(go.Bar(x=years, y=rp_vals, name="RP_three 组合候选",
                             marker_color="#dc2626"))
    if rp_by_year:
        fig.update_layout(barmode="group")
    fig.update_layout(title="分年收益", xaxis_title="年份", yaxis_title="收益 %")
    return fig


def _scatter_figure(variants: list) -> go.Figure:
    fig = go.Figure(go.Scatter(
        x=[v["mdd"] for v in variants],
        y=[v["cagr"] for v in variants],
        mode="markers+text",
        text=[v["label"] for v in variants],
        textposition="top center",
        marker=dict(size=12, color=[v["sharpe"] for v in variants],
                    colorscale="Viridis", showscale=True, colorbar=dict(title="夏普")),
        hovertemplate="%{text}<br>回撤 %{x:.1f}%<br>CAGR %{y:.1f}%<extra></extra>",
    ))
    fig.update_layout(title="策略风险收益对比（20bp）",
                      xaxis_title="最大回撤 %（越低越好）",
                      yaxis_title="CAGR %（越高越好）")
    return fig


def _holdings_figure(strat: str, held: pd.DataFrame) -> go.Figure:
    name_col = held["bond_name"].fillna("").astype(str) if "bond_name" in held.columns else ""
    labels = held["bond_code"].astype(str) + " " + name_col
    fig = go.Figure(go.Bar(
        x=labels, y=pd.to_numeric(held["target_weight"], errors="coerce") * 100,
        marker_color="#16a34a",
        hovertemplate="%{x}<br>权重 %{y:.2f}%<extra></extra>"))
    fig.update_layout(title=f"{strat} 持仓权重", xaxis_title="转债", yaxis_title="权重 %")
    return fig


def _paper_nav_figure(nav_by_strat: dict) -> go.Figure:
    """口径 B：纸面盯市净值曲线（英文标签，per 用户偏好）。"""
    fig = go.Figure()
    for strat, nav in nav_by_strat.items():
        base = nav / nav.iloc[0]
        fig.add_trace(go.Scatter(x=base.index, y=base.values, name=strat, mode="lines"))
    fig.update_layout(title="Legacy Target-Weight NAV (estimate, not executable fills)",
                      xaxis_title="Date", yaxis_title="NAV (start=1.0)",
                      hovermode="x unified")
    return fig


def _actual_paper_nav_figure(nav_by_strat: dict) -> go.Figure:
    """Executable account NAV from actual shares, cash, fees and constrained fills."""
    fig = go.Figure()
    for strat, nav in nav_by_strat.items():
        base = nav / nav.iloc[0]
        fig.add_trace(go.Scatter(x=base.index, y=base.values, name=strat,
                                 mode="lines+markers"))
    fig.update_layout(title="Executable Paper Account NAV (post-migration actual ledger)",
                      xaxis_title="Date", yaxis_title="NAV (start=1.0)",
                      hovermode="x unified")
    return fig


def _actual_holdings_figure(strat: str, held: pd.DataFrame) -> go.Figure:
    names = held["bond_name"].fillna("").astype(str) if "bond_name" in held.columns else ""
    labels = held["bond_code"].astype(str) + " " + names
    weights = pd.to_numeric(held["current_weight"], errors="coerce") * 100
    shares = pd.to_numeric(held["shares"], errors="coerce")
    redeem = held.get("redeem_status", pd.Series("", index=held.index)).fillna("").astype(str)
    last_day = held.get("last_trade_date", pd.Series("", index=held.index)).fillna("").astype(str)
    risky = held.get("redemption_action", pd.Series("", index=held.index)).eq("EXIT_BLOCK_BUY")
    custom = pd.DataFrame({"shares": shares, "redeem": redeem, "last_day": last_day}).to_numpy()
    fig = go.Figure(go.Bar(
        x=labels, y=weights, customdata=custom,
        marker_color=["#dc2626" if value else "#0f766e" for value in risky],
        hovertemplate=("%{x}<br>实际权重 %{y:.2f}%<br>持有 %{customdata[0]:.0f} 张"
                       "<br>强赎状态 %{customdata[1]}<br>最后交易日 %{customdata[2]}<extra></extra>")))
    fig.update_layout(title=f"{strat} Executable Holdings",
                      xaxis_title="转债", yaxis_title="实际权重 %")
    return fig


def _period_pnl_figure(periods_by_strat: dict) -> go.Figure:
    """口径 A：分持仓区间组合收益柱状（英文标签）。"""
    fig = go.Figure()
    for strat, periods in periods_by_strat.items():
        labels = [f'{p["start"]}→{p["end"]}' for p in periods]
        vals = [p["portfolio_return_pct"] for p in periods]
        fig.add_trace(go.Bar(name=strat, x=labels, y=vals,
                             hovertemplate="%{x}<br>%{y:.2f}%<extra></extra>"))
    fig.update_layout(title="Holding-Period P&L (paper mark-to-market)",
                      xaxis_title="Holding period", yaxis_title="Return %",
                      barmode="group")
    return fig


# ---------------------------------------------------------------------------
# 区块拼装层：数据缺失返回占位，不让整页崩
# ---------------------------------------------------------------------------

def _placeholder(reason: str) -> str:
    return _PLACEHOLDER.format(reason=reason)


def _fig_div(fig: go.Figure) -> str:
    return pio.to_html(fig, include_plotlyjs=False, full_html=False)


def _backtest_section_html(backtest: dict | None) -> str:
    if not backtest:
        return _placeholder("回测数据不可用（引擎未跑通或面板缺失）")
    m = backtest["metrics"]
    ex = (m.get("excess") or {}).get("excess_cagr_pct")
    ex_txt = f' ｜ 对中证转债超额年化 {ex}%' if ex is not None else ""
    cards = ('<div class="cards"><strong>研究回测（非可执行账户）：</strong>'
             '上方主曲线不包含 frozen-target（信号日冻结目标）、whole-lot（整手离散）、'
             '现金约束、volume（成交量容量约束）或 retry（余单重试）等可执行逻辑；'
             '历史强赎、回售、到期赎回事件时间线也未接入。请勿把它视为下方可执行纸面账户的历史复现。'
             '</div>')
    cards += ('<div class="meta">研究回测口径：N=20 周度调仓 到期≥1年过滤 正股质量筛(正股<2元) '
             '缓冲带x2 10bp，与 AGENTS.md 主口径一致</div>')
    cards += (f'<div class="cards">双低主策略：CAGR {m.get("cagr_pct")}% ｜ '
              f'最大回撤 {m.get("max_drawdown_pct")}% ｜ 夏普 {m.get("sharpe")} ｜ '
              f'年化换手 {m.get("annual_turnover_pct")}%{ex_txt}</div>')
    cards += ('<div class="meta">说明：上方历史回测曲线只展示已经接入实时回测采集的策略；'
              '下方模拟盘持仓展示四套纸面跟踪策略。因此 layered_vol18_floor70 和 dl_dv_blend '
              '可能只出现在持仓或 Paper NAV 区，不出现在上方历史回测曲线里。</div>')
    rp_nav = backtest.get("rp_three_nav")
    rpm = backtest.get("rp_three_metrics")
    if rpm is not None:
        cards += (f'<div class="cards">RP_three 组合候选：CAGR {rpm.get("cagr_pct")}% ｜ '
                  f'最大回撤 {rpm.get("max_drawdown_pct")}% ｜ 夏普 {rpm.get("sharpe")} '
                  f'（与双低并行跟踪，详见 docs/multi_leg_research.md）</div>')
    divs = [
        _fig_div(_nav_figure(backtest["nav"], backtest.get("benchmark"), rp_nav)),
        _fig_div(_drawdown_figure(backtest["nav"], rp_nav)),
        _fig_div(_year_figure(m.get("by_year_pct", {}),
                              rp_by_year=(rpm or {}).get("by_year_pct"))),
    ]
    return cards + "\n".join(divs)


def _optimization_section_html(optimization: list | None) -> str:
    if not optimization:
        return _placeholder("优化对比数据不可用（reports 下无 *_optimizations_*.json）")
    first = next((item for item in optimization if isinstance(item, dict)), {})
    source_file = str(first.get("cache_source_file", "") or "")
    source_date = str(first.get("cache_source_date", "") or "")
    data_end = str(first.get("cache_data_end", "") or "")
    if source_date:
        source_label = html.escape(source_file or f"drawdown_optimizations_{source_date}.json")
        note = (f'<div class="meta"><strong>独立缓存口径：</strong>来源 {source_label} ｜ '
                f'缓存源日期 {html.escape(source_date)}')
        if data_end:
            note += f' ｜ 缓存内研究回测数据截至 {html.escape(data_end)}'
        note += '。本图不沿用页首“数据截至”日期。</div>'
    else:
        note = ('<div class="meta"><strong>独立缓存口径：</strong>缓存源日期未知；'
                '本图不沿用页首“数据截至”日期。</div>')
    return note + _fig_div(_scatter_figure(optimization))


def _paper_section_html(paper: dict | None) -> str:
    if not paper:
        return _placeholder("模拟盘数据不可用（data/paper 下无信号产物）")
    parts = [f'<div class="cards">最新信号日：{paper.get("signal_date", "?")} ｜ '
             '优先展示可执行账户；旧权重净值仅保留为迁移前审计参照</div>']

    alerts = paper.get("redemption_alerts")
    if isinstance(alerts, pd.DataFrame) and not alerts.empty:
        rows = []
        for _, item in alerts.iterrows():
            link = str(item.get("announcement_url", "") or "")
            title = str(item.get("announcement_title", "") or "未取得官方公告链接，按集思录预警从严处理")
            last_trade = item.get("last_trade_date", "")
            last_trade = "" if pd.isna(last_trade) else str(last_trade)
            evidence = (f'<a href="{html.escape(link)}" target="_blank" rel="noopener">'
                        f'{html.escape(title)}</a>') if link else html.escape(title)
            rows.append(
                "<tr>"
                f"<td>{html.escape(str(item.get('strategy', '')))}</td>"
                f"<td>{html.escape(str(item.get('bond_code', '')))} {html.escape(str(item.get('bond_name', '')))}</td>"
                f"<td>{html.escape(str(item.get('redeem_status', '')))}</td>"
                f"<td>{html.escape(str(item.get('shares', '')))}</td>"
                f"<td>{html.escape(last_trade)}</td>"
                f"<td>{evidence}</td>"
                "</tr>"
            )
        parts.append(
            '<div class="risk-alert"><strong>强赎风控：以下实际持仓已进入退出队列，禁止新买。</strong>'
            '<table><thead><tr><th>策略</th><th>转债</th><th>状态</th><th>张数</th>'
            '<th>最后交易日</th><th>官方证据</th></tr></thead><tbody>'
            + "".join(rows) + "</tbody></table></div>"
        )

    accounts = paper.get("actual_accounts", {})
    if accounts:
        account_text = []
        for strat, item in accounts.items():
            account_text.append(
                f'{strat}: 资产 {item["nav"]:,.2f} 元 ｜ 现金 {item["cash"]:,.2f} 元 '
                f'({item["cash_pct"]:.2f}%)'
            )
        parts.append('<div class="cards">可执行纸面账户（真实张数/现金/费用）：<br>'
                     + '<br>'.join(account_text) + '</div>')
    pending = paper.get("actual_pending")
    if isinstance(pending, pd.DataFrame) and not pending.empty:
        rows = []
        pending = pending.sort_values(["strategy", "action", "bond_code", "order_id"])
        for _, item in pending.iterrows():
            rows.append(
                "<tr>"
                f"<td>{html.escape(str(item.get('strategy', '')))}</td>"
                f"<td>{html.escape(str(item.get('bond_code', '')))} {html.escape(str(item.get('bond_name', '')))}</td>"
                f"<td>{html.escape(str(item.get('action', '')))}</td>"
                f"<td>{html.escape(str(item.get('remaining_shares', '')))}</td>"
                f"<td>{html.escape(str(item.get('attempts', '')))}</td>"
                f"<td>{html.escape(str(item.get('order_kind', '')))}</td>"
                f"<td>{html.escape(str(item.get('last_reason', '')))}</td>"
                f"<td>{html.escape(str(item.get('updated_at', '')))}</td>"
                "</tr>"
            )
        parts.append(
            '<div class="risk-alert"><strong>待执行/待重试订单（PLANNED/PARTIAL）</strong>'
            '<table><thead><tr><th>策略</th><th>转债</th><th>方向</th><th>剩余张数</th>'
            '<th>尝试</th><th>类型</th><th>原因</th><th>更新时间</th></tr></thead><tbody>'
            + "".join(rows) + "</tbody></table></div>"
        )
    actual_nav = paper.get("actual_nav", {})
    if actual_nav:
        parts.append(_fig_div(_actual_paper_nav_figure(actual_nav)))
    for strat, held in paper.get("actual_holdings", {}).items():
        parts.append(_fig_div(_actual_holdings_figure(strat, held)))

    nav_by_strat = paper.get("nav", {})
    if nav_by_strat:
        parts.append('<div class="meta">以下为旧目标权重连续盯市估算，不代表整手、现金约束或真实成交。</div>')
        parts.append(_fig_div(_paper_nav_figure(nav_by_strat)))
    periods_by_strat = paper.get("periods", {})
    if periods_by_strat:
        parts.append(_fig_div(_period_pnl_figure(periods_by_strat)))
    if not paper.get("actual_holdings"):
        for strat, held in paper.get("holdings", {}).items():
            parts.append(_fig_div(_holdings_figure(strat, held)))
    return "\n".join(parts)

# ---------------------------------------------------------------------------
# 单页组装与入口
# ---------------------------------------------------------------------------

_PAGE_TEMPLATE = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>可转债策略仪表盘</title>
<style>
 body {{ font-family: "Microsoft YaHei", SimHei, sans-serif; margin: 24px; background:#fafafa; color:#222; }}
 h1 {{ font-size: 22px; }}
 h2 {{ font-size: 17px; border-left: 4px solid #2563eb; padding-left: 8px; margin-top: 28px; }}
 .meta {{ color:#666; font-size: 13px; margin-bottom: 16px; }}
 .cards {{ background:#eef2ff; padding:10px 14px; border-radius:6px; margin:8px 0; font-size:14px; }}
 .placeholder {{ color:#999; padding: 24px; background:#f0f0f0; border-radius:6px; }}
 .risk-alert {{ background:#fff1f2; border-left:4px solid #dc2626; padding:12px 14px; margin:10px 0; }}
 table {{ border-collapse:collapse; width:100%; margin-top:8px; font-size:13px; }}
 th, td {{ border-bottom:1px solid #fecdd3; padding:7px 6px; text-align:left; vertical-align:top; }}
</style>
</head>
<body>
<h1>可转债策略仪表盘</h1>
<div class="meta">数据截至 {data_date} ｜ 生成于 {today}</div>
{freshness_html}
<h2>研究回测：净值、回撤与分年收益</h2>
{backtest}
<h2>策略风险收益对比</h2>
{optimization}
<h2>模拟盘：持仓与纸面 P&L</h2>
{paper}
</body>
</html>"""


def assemble_html(backtest: dict | None, optimization: list | None,
                  paper: dict | None, data_date: str,
                  freshness: str | None = None) -> str:
    today = dt.date.today().isoformat()
    freshness_html = f'<div class="meta">{freshness}</div>' if freshness else ""
    return _PAGE_TEMPLATE.format(
        data_date=data_date,
        today=today,
        freshness_html=freshness_html,
        backtest=_backtest_section_html(backtest),
        optimization=_optimization_section_html(optimization),
        paper=_paper_section_html(paper),
    )


def embed_plotlyjs(body: str) -> str:
    """把 plotly.js 完整库本体整段内嵌到 <head>，使整页离线自包含。

    用官方 plotly.offline.get_plotlyjs() 取完整库源码整段嵌入；不要用字符串切片抽 <script>，
    to_html(include_plotlyjs=True) 会产出多段 script，切片只截到第一段（约 170KB），
    截不全约 3.5MB 的库本体，浏览器里 Plotly 对象不存在直接白屏（2026-06-24 踩过）。
    """
    from plotly.offline import get_plotlyjs

    plotlyjs = get_plotlyjs()
    return body.replace(
        "</head>",
        f'<script type="text/javascript">{plotlyjs}</script>\n</head>',
        1,
    )


def run() -> str:
    """生成仪表盘 HTML，返回文件路径。"""
    ensure_dirs()
    backtest = collect_backtest()
    optimization = collect_optimizations()
    paper = collect_paper()
    data_date = "未知"
    if backtest and len(backtest["nav"]):
        data_date = str(backtest["nav"].index.max().date())
    freshness = _freshness_line(collect_freshness())
    body = embed_plotlyjs(assemble_html(backtest, optimization, paper, data_date,
                                        freshness=freshness))
    today = dt.date.today().isoformat()
    path = REPORTS_DIR / f"dashboard_{today}.html"
    path.write_text(body, encoding="utf-8")
    print(f"[dashboard] 已生成：{path}")
    return str(path)


if __name__ == "__main__":
    run()
