"""可转债策略可视化仪表盘：一条命令生成自包含 Plotly 单页 HTML。

用法（仓库根）：
    py -3.14 -B -m src.reports.dashboard
产出 reports/dashboard_<日期>.html，双击用浏览器打开。

设计见 docs/superpowers/specs/2026-06-24-strategy-dashboard-design.md。
任一数据源缺失只降级该区块为"暂无数据"占位，不让整页崩。

数据流：
    回测净值/回撤/分年   实时调 runner.run_cb_backtest（baseline / RP_three / dl_dv_blend）
    止损实验             同口径实时重跑无止损 / 8% / 10% / 15% 单券追踪止损
    模拟盘持仓           读 data/paper/<信号日>/<策略>/orders.csv
    可执行周度净值       迁移前冻结订单按现实规则重建 + 迁移后 *_realistic.csv 实际账本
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
from src.backtest.formal_contract import (
    FORMAL_ACCOUNT_CAPITAL_CNY,
    FORMAL_BUFFER_MULT,
    FORMAL_N_HOLD,
    formal_backtest_kwargs,
    load_account_dependent_recovery as load_formal_account_recovery,
    load_complete_corporate_actions as load_formal_corporate_actions,
    load_verified_last_trade_dates as load_formal_last_trade_dates,
    strategy_backtest_error,
)

_PLACEHOLDER = '<div class="placeholder">暂无数据：{reason}</div>'
_PAPER_STRATEGIES = ("baseline_buffer", "rp_three", "dl_dv_blend")
_TERMINAL_ACCOUNT_CAPITAL_CNY = FORMAL_ACCOUNT_CAPITAL_CNY
_STRATEGY_LABELS = {
    "baseline_buffer": "双低主策略",
    "rp_three": "三腿固定逆波动率组合",
    "dl_dv_blend": "双低深度价值组合",
}
_STRATEGY_COLORS = {
    "baseline_buffer": "#2563eb",
    "rp_three": "#0f766e",
    "dl_dv_blend": "#b45309",
}
_ANNOUNCEMENT_SOURCE_LABELS = {"SSE": "上交所", "SZSE": "深交所", "CNINFO": "巨潮"}
_ACTION_LABELS = {"BUY": "买入", "SELL": "卖出", "HOLD": "持有"}
_ACCOUNT_STATUS_LABELS = {
    "OK": "正常",
    "INSUFFICIENT_HISTORY": "历史不足",
    "DEGRADED": "账本降级",
    "BLOCKED_LEDGER": "账本阻断",
}
_ORDER_KIND_LABELS = {
    "": "常规调仓",
    "REBALANCE": "常规调仓",
    "REDEMPTION_EXIT": "强赎退出",
}
_REASON_LABELS = {
    "": "等待执行",
    "risk_guard_refresh_failed": "强赎守门刷新失败",
    "no_quote_or_suspended": "无可靠报价或停牌",
    "price_limit": "触及涨跌停",
    "no_reliable_volume": "缺少可靠成交量",
    "cash_or_capacity": "现金或成交容量不足",
    "filled": "已成交",
    "redemption_exit_partial_retry": "强赎退出部分成交，继续重试",
    "retry_exhausted_after_partial": "部分成交后重试次数用尽",
    "capacity_or_cash_partial": "受成交容量或现金限制，仅部分成交",
    "superseded_by_new_signal": "已被新信号替代",
}


def _strategy_label(strategy: str) -> str:
    """把内部策略代码翻译为仪表盘展示名。"""
    return _STRATEGY_LABELS.get(str(strategy), "其他策略")


def _code_label(value, labels: dict[str, str]) -> str:
    """翻译执行台账枚举值；未知内部代码在老板版统一显示为“其他”。"""
    text = str(value or "")
    return labels.get(text, "其他")


def _account_warning_cn(value: object) -> str:
    text = str(value or "")
    prefix = "applied corporate actions lack accounting-date/share/cash evidence:"
    if text.startswith(prefix):
        return "已入账公司行为缺少会计日期、张数或现金证据：" + text[len(prefix):].strip()
    if "cash residual" in text:
        return (
            text.replace("cash residual", "现金残差")
            .replace(
                "; corporate action or ledger gap needs evidence",
                "；需要补充公司行为或账本缺口证据",
            )
        )
    return text


# ---------------------------------------------------------------------------
# 采集层：三类数据分而治之
# ---------------------------------------------------------------------------

def _load_complete_corporate_actions(index: pd.DatetimeIndex) -> pd.DataFrame:
    """主曲线只接受覆盖完整的公司行为历史；缺口由 collect_backtest 降级占位。"""
    return load_formal_corporate_actions(index)


def _load_verified_last_trade_dates() -> dict[str, pd.Timestamp]:
    """只接受官方核验过的最后交易日；快照缺失时拒绝生成正式主曲线。"""
    return load_formal_last_trade_dates(DATA_DIR)


def _load_account_dependent_recovery() -> pd.DataFrame:
    """Load hashed cash-tier evidence; account claims are checked in the engine."""
    return load_formal_account_recovery()


def _strategy_backtest_error(exc: Exception) -> str:
    """Turn a strict terminal-data failure into a short dashboard disclosure."""
    return strategy_backtest_error(exc)


def collect_backtest() -> dict | None:
    """实时跑主策略、RP_three 与 dl_dv_blend，返回净值/基准/指标。

    净值序列在引擎里算出，老脚本画完图即丢弃、JSON 里没有；这里直接调引擎门面
    拿 result.nav，自然得到净值曲线数据，且不污染既有脚本。面板缺失返回 None。
    RP_three 失败（如字段缺失）不影响主策略展示，单独降级为 None。
    """
    try:
        from src.backtest.benchmark import load_cbond_index
        from src.backtest.loader import aligned_wides
        from src.backtest.metrics import compute_metrics
        from src.backtest.portfolio import topn_target_builder
        from src.backtest.runner import run_cb_backtest
        from src.strategy.filters import main_strategy_eligible
        from src.strategy.signals import make_score

        score, open_w, close_w = aligned_wides()
        raw = make_score("raw").reindex(index=score.index, columns=score.columns)
        # 主策略 2026-07-05 起纳入正股质量筛，回测口径与纸面盘选券一致
        eligible = main_strategy_eligible(raw)
        corporate_actions = _load_complete_corporate_actions(raw.index)
        account_recovery = _load_account_dependent_recovery()
        last_trade_dates = _load_verified_last_trade_dates()
        target_builder = topn_target_builder(
            raw, eligible, n=FORMAL_N_HOLD,
            buffer_mult=FORMAL_BUFFER_MULT, coverage_floor=0,
        )
        result = run_cb_backtest(
            raw, open_w, close_w,
            **formal_backtest_kwargs(
                eligible_wide=eligible,
                target_weight_builder=target_builder,
                corporate_actions=corporate_actions,
                account_dependent_recovery=account_recovery,
                last_trade_date=last_trade_dates,
            ),
        )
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
    out = {
        "nav": result.nav,
        "benchmark": bench_aligned,
        "metrics": metrics,
        "terminal_account_recovery": getattr(result, "params", {}).get(
            "account_dependent_recovery_audit", []
        ),
    }

    # 三条曲线共用同一张主策略资格表，保证横向对比只改变信号与配权。
    rp = _collect_rp_three(
        score, open_w, close_w, eligible, corporate_actions, last_trade_dates,
        account_recovery,
    )
    if rp and rp.get("error"):
        out["rp_three_error"] = rp["error"]
    elif rp is not None:
        out["rp_three_nav"] = rp["nav"]
        out["rp_three_metrics"] = rp["metrics"]
    dldv = _collect_dl_dv_blend(
        score, open_w, close_w, eligible, corporate_actions, last_trade_dates,
        account_recovery,
    )
    if dldv and dldv.get("error"):
        out["dl_dv_blend_error"] = dldv["error"]
    elif dldv is not None:
        out["dl_dv_blend_nav"] = dldv["nav"]
        out["dl_dv_blend_metrics"] = dldv["metrics"]
    stoploss = _collect_stoploss_comparison(
        raw, open_w, close_w, eligible, bench, corporate_actions,
        last_trade_dates, account_recovery,
    )
    if stoploss is not None:
        out["stoploss_comparison"] = stoploss
    return out


def _collect_rp_three(score, open_w, close_w,
                      eligible_wide: pd.DataFrame | None = None,
                      corporate_actions: pd.DataFrame | None = None,
                      last_trade_dates: dict[str, pd.Timestamp] | None = None,
                      account_recovery: pd.DataFrame | None = None) -> dict | None:
    """RP_three 组合净值（low_premium+cb_lowvol+debt_floor 固定逆波动率）。"""
    try:
        from src.backtest.metrics import compute_metrics
        from src.backtest.runner import run_cb_backtest
        from src.strategy.filters import main_strategy_eligible
        from src.strategy.multi_leg import (
            RP_THREE_DEFAULT_COEFFS,
            build_rp_three_target_builder,
            leg_signals,
        )
        from src.strategy.signals import make_score

        raw = make_score("raw").reindex(index=score.index, columns=score.columns)
        eligible = (eligible_wide.reindex(index=raw.index, columns=raw.columns)
                    if eligible_wide is not None else main_strategy_eligible(raw))
        legs = leg_signals(score.index, score.columns, close_w)
        builder = build_rp_three_target_builder(
            legs, eligible, coeffs=list(RP_THREE_DEFAULT_COEFFS),
            n_hold=20, buffer_mult=2.0,
        )
        result = run_cb_backtest(
            raw, open_w, close_w,
            **formal_backtest_kwargs(
                eligible_wide=eligible,
                target_weight_builder=builder,
                corporate_actions=corporate_actions,
                account_dependent_recovery=account_recovery,
                last_trade_date=last_trade_dates,
            ),
        )
        return {"nav": result.nav, "metrics": compute_metrics(result.nav, result.turnover)}
    except Exception as exc:  # noqa: BLE001 - 组合候选失败不应拖垮整个仪表盘
        print(f"[dashboard] 三腿固定逆波动率组合生成失败，独立曲线降级：{exc!r}")
        return {"error": _strategy_backtest_error(exc)}


def _collect_dl_dv_blend(score, open_w, close_w,
                         eligible_wide: pd.DataFrame | None = None,
                         corporate_actions: pd.DataFrame | None = None,
                         last_trade_dates: dict[str, pd.Timestamp] | None = None,
                         account_recovery: pd.DataFrame | None = None) -> dict | None:
    """双低50%+深度价值50%的统一权重回测；失败时只降级该曲线。"""
    try:
        from src.backtest.metrics import compute_metrics
        from src.backtest.runner import run_cb_backtest
        from src.strategy.filters import main_strategy_eligible
        from src.strategy.multi_leg import build_dl_dv_blend_target_builder
        from src.strategy.signals import deep_value_signal, make_score

        raw = make_score("raw").reindex(index=score.index, columns=score.columns)
        eligible = (eligible_wide.reindex(index=raw.index, columns=raw.columns)
                    if eligible_wide is not None else main_strategy_eligible(raw))
        deep_value = deep_value_signal(score.index, score.columns)
        builder = build_dl_dv_blend_target_builder(
            raw, deep_value, eligible, dl_weight=0.5, n_hold=20, buffer_mult=2.0,
        )
        result = run_cb_backtest(
            raw, open_w, close_w,
            **formal_backtest_kwargs(
                eligible_wide=eligible,
                target_weight_builder=builder,
                corporate_actions=corporate_actions,
                account_dependent_recovery=account_recovery,
                last_trade_date=last_trade_dates,
            ),
        )
        return {"nav": result.nav, "metrics": compute_metrics(result.nav, result.turnover)}
    except Exception as exc:  # noqa: BLE001 - 防御组合失败不应拖垮主策略展示
        print(f"[dashboard] 双低深度价值组合生成失败，独立曲线降级：{exc!r}")
        return {"error": _strategy_backtest_error(exc)}


def _collect_stoploss_comparison(raw, open_w, close_w, eligible_wide,
                                 benchmark: pd.Series | None = None,
                                 corporate_actions: pd.DataFrame | None = None,
                                 last_trade_dates: dict[str, pd.Timestamp] | None = None,
                                 account_recovery: pd.DataFrame | None = None) -> dict | None:
    """同一执行口径重跑无止损与三档追踪止损；失败只降级独立图。"""
    try:
        from src.backtest.metrics import compute_metrics
        from src.backtest.portfolio import topn_target_builder
        from src.backtest.realistic import execution_wides
        from src.backtest.run_stoploss import STOP_LEVELS, STOPLOSS_RULES
        from src.backtest.runner import run_cb_backtest

        _, limit_up, limit_down = execution_wides(open_w, close_w)
        specs = [("baseline", "主策略（同口径无止损）", None)]
        specs.extend(
            (f"stop_{int(level * 100)}", f"{int(level * 100)}%追踪止损", level)
            for level in STOP_LEVELS
        )
        variants = []
        for key, label, stop_pct in specs:
            target_builder = topn_target_builder(
                raw, eligible_wide, n=FORMAL_N_HOLD,
                buffer_mult=FORMAL_BUFFER_MULT, coverage_floor=0,
            )
            common = formal_backtest_kwargs(
                eligible_wide=eligible_wide,
                target_weight_builder=target_builder,
                corporate_actions=corporate_actions,
                account_dependent_recovery=account_recovery,
                last_trade_date=last_trade_dates,
            )
            result = run_cb_backtest(
                raw, open_w, close_w,
                stop_loss_pct=stop_pct, rules=STOPLOSS_RULES,
                limit_up_wide=limit_up, limit_down_wide=limit_down,
                **common,
            )
            events = result.risk_log
            variants.append({
                "key": key,
                "label": label,
                "stop_loss_pct": stop_pct,
                "nav": result.nav,
                "metrics": compute_metrics(result.nav, result.turnover, benchmark),
                "stop_triggers": sum(
                    event.get("event") == "stop_loss_triggered" for event in events
                ),
                "stop_executions": sum(
                    event.get("event") == "stop_loss_executed" for event in events
                ),
            })
        return {"variants": variants}
    except Exception as exc:  # noqa: BLE001 - 止损研究失败不拖垮正式策略与纸面账户
        print(f"[dashboard] 止损实验生成失败，独立图降级为占位：{exc!r}")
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
            f"（溢价率覆盖 {f.get('premium_covered')}）")
    sig = f.get("signal_dates") or {}
    if sig:
        line += " ｜ 信号日：" + "，".join(
            f"{_strategy_label(k)} {v}" for k, v in sig.items()
        )
    return line


def collect_paper() -> dict:
    """读最新信号日持仓、周度区间盈亏和可执行账户净值。

    无产物返回空 dict（不抛错）。迁移前净值按可执行规则重建，迁移后读取
    ``*_realistic.csv`` 实际账本；旧目标权重净值不再进入老板版仪表盘。
    """
    paper_dir = DATA_DIR / "paper"
    if not paper_dir.exists():
        return {}
    day_dirs = sorted(d for d in glob.glob(str(paper_dir / "2*")) if os.path.isdir(d))
    if not day_dirs:
        return {}
    latest = day_dirs[-1]
    signal_date = os.path.basename(latest)
    out: dict = {"signal_date": signal_date, "holdings": {}, "periods": {},
                 "reconstructed_nav": {},
                 "actual_accounts": {}, "actual_holdings": {}, "actual_nav": {},
                 "actual_account_audit": {},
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
        try:
            out["reconstructed_nav"] = pnl.executable_nav_history(_PAPER_STRATEGIES)
        except Exception as exc:  # noqa: BLE001 - 实际账本仍可独立展示
            print(f"[dashboard] 迁移前可执行口径重建失败，仅展示实际账本：{exc!r}")
    try:
        from src.paper_trading import realistic_account

        actual = realistic_account.account_summary()
        out["actual_accounts"] = actual.get("accounts", {})
        out["actual_holdings"] = actual.get("holdings", {})
        out["actual_nav"] = actual.get("nav", {})
        from src.paper_trading.weekly_account_nav import load_weekly_account_nav

        for strategy in _PAPER_STRATEGIES:
            try:
                weekly = load_weekly_account_nav(strategy)
                audit = {
                    "status": weekly.status,
                    "warnings": list(weekly.warnings),
                    "pending_summary": dict(weekly.pending_summary),
                }
                out["actual_account_audit"][strategy] = audit
                if weekly.status == "DEGRADED":
                    out["actual_accounts"].pop(strategy, None)
                    out["actual_nav"].pop(strategy, None)
                    out["reconstructed_nav"].pop(strategy, None)
                    out["periods"].pop(strategy, None)
                    continue
                out["actual_nav"][strategy] = weekly.nav_series(normalized=False)
                out["periods"][strategy] = weekly.period_records()
            except Exception as exc:  # noqa: BLE001 - fail closed per account
                out["actual_account_audit"][strategy] = {
                    "status": "BLOCKED_LEDGER",
                    "warnings": [f"{type(exc).__name__}:{exc}"],
                    "pending_summary": {},
                }
                out["actual_accounts"].pop(strategy, None)
                out["actual_nav"].pop(strategy, None)
                out["reconstructed_nav"].pop(strategy, None)
                out["periods"].pop(strategy, None)
        pending_path = realistic_account.PENDING_PATH
        if pending_path.exists():
            pending = pd.read_csv(pending_path, dtype=str).fillna("")
            active = pending.get("status", pd.Series(dtype=str)).isin(["PLANNED", "PARTIAL"])
            out["actual_pending"] = pending[active].copy()
    except Exception as exc:  # noqa: BLE001 - pre-migration reconstruction remains visible
        print(f"[dashboard] 现实纸面账户读取失败，仅保留迁移前规则重建：{exc!r}")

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

    out = _dashboard_paper_only(out)
    useful = (out["actual_accounts"] or out["holdings"]
              or out["reconstructed_nav"] or out["periods"])
    return out if useful else {}


def _dashboard_paper_only(paper: dict | None) -> dict:
    """只保留仪表盘当前展示策略，避免已下线策略从账户侧车重新混入。"""
    if not paper:
        return {}
    allowed = set(_PAPER_STRATEGIES)
    out = dict(paper)
    for key in ("holdings", "nav", "periods", "reconstructed_nav", "actual_accounts",
                "actual_holdings", "actual_nav", "actual_account_audit"):
        values = out.get(key) or {}
        out[key] = {name: value for name, value in values.items() if name in allowed}
    for key in ("actual_pending", "redemption_alerts"):
        frame = out.get(key)
        if isinstance(frame, pd.DataFrame) and "strategy" in frame.columns:
            out[key] = frame[frame["strategy"].isin(allowed)].copy()
    return out


# ---------------------------------------------------------------------------
# 绘图层：每类数据 → 一个 Plotly Figure（全中文标签）
# ---------------------------------------------------------------------------

def _nav_figure(nav: pd.Series, benchmark: pd.Series | None,
                rp_nav: pd.Series | None = None,
                dldv_nav: pd.Series | None = None) -> go.Figure:
    fig = go.Figure()
    base = nav / nav.iloc[0]
    fig.add_trace(go.Scatter(x=base.index, y=base.values,
                             name="双低主策略（研究回测）", mode="lines"))
    if rp_nav is not None and len(rp_nav):
        r = rp_nav / rp_nav.iloc[0]
        fig.add_trace(go.Scatter(x=r.index, y=r.values, name="三腿固定逆波动率组合", mode="lines"))
    if dldv_nav is not None and len(dldv_nav):
        d = dldv_nav / dldv_nav.iloc[0]
        fig.add_trace(go.Scatter(x=d.index, y=d.values,
                                 name="双低深度价值组合", mode="lines"))
    if benchmark is not None and len(benchmark):
        b = benchmark / benchmark.iloc[0]
        fig.add_trace(go.Scatter(x=b.index, y=b.values, name="中证转债指数", mode="lines"))
    fig.update_layout(title="研究回测净值曲线（起点=1.0）", xaxis_title="日期",
                      yaxis_title="净值", hovermode="x unified")
    return fig


def _drawdown_figure(nav: pd.Series, rp_nav: pd.Series | None = None,
                     dldv_nav: pd.Series | None = None) -> go.Figure:
    fig = go.Figure()
    base = nav / nav.iloc[0]
    dd = (base / base.cummax() - 1.0) * 100
    fig.add_trace(go.Scatter(x=dd.index, y=dd.values, name="双低主策略", fill="tozeroy",
                             line=dict(color="#dc2626")))
    if rp_nav is not None and len(rp_nav):
        r = rp_nav / rp_nav.iloc[0]
        rdd = (r / r.cummax() - 1.0) * 100
        fig.add_trace(go.Scatter(x=rdd.index, y=rdd.values, name="三腿固定逆波动率组合",
                                 line=dict(color="#2563eb")))
    if dldv_nav is not None and len(dldv_nav):
        d = dldv_nav / dldv_nav.iloc[0]
        ddd = (d / d.cummax() - 1.0) * 100
        fig.add_trace(go.Scatter(x=ddd.index, y=ddd.values, name="双低深度价值组合",
                                 line=dict(color="#16a34a")))
    fig.update_layout(title="回撤水位图", xaxis_title="日期", yaxis_title="回撤 %",
                      hovermode="x unified")
    return fig


def _year_figure(by_year_pct: dict, rp_by_year: dict | None = None,
                 dldv_by_year: dict | None = None) -> go.Figure:
    years = list(by_year_pct.keys())
    vals = [float(by_year_pct[y]) for y in years]
    fig = go.Figure(go.Bar(x=years, y=vals, name="双低主策略", marker_color="#2563eb"))
    if rp_by_year:
        rp_vals = [float(rp_by_year.get(y, 0.0)) for y in years]
        fig.add_trace(go.Bar(x=years, y=rp_vals, name="三腿固定逆波动率组合",
                             marker_color="#dc2626"))
    if dldv_by_year:
        dldv_vals = [float(dldv_by_year.get(y, 0.0)) for y in years]
        fig.add_trace(go.Bar(x=years, y=dldv_vals, name="双低深度价值组合",
                             marker_color="#16a34a"))
    if rp_by_year or dldv_by_year:
        fig.update_layout(barmode="group")
    fig.update_layout(title="分年收益", xaxis_title="年份", yaxis_title="收益 %")
    return fig


def _stoploss_nav_figure(comparison: dict) -> go.Figure:
    """无止损与8%/10%/15%追踪止损的独立净值对照图。"""
    colors = {
        "baseline": "#111827",
        "stop_8": "#dc2626",
        "stop_10": "#d97706",
        "stop_15": "#2563eb",
    }
    fig = go.Figure()
    for variant in comparison.get("variants") or []:
        nav = variant.get("nav")
        if not isinstance(nav, pd.Series) or nav.empty:
            continue
        base = nav / nav.iloc[0]
        key = str(variant.get("key", ""))
        fig.add_trace(go.Scatter(
            x=base.index,
            y=base.values,
            name=str(variant.get("label", key)),
            mode="lines",
            line={"color": colors.get(key, "#6b7280"),
                  "width": 3 if key == "baseline" else 2},
        ))
    fig.update_layout(
        title="主策略单券追踪止损同口径对照（起点=1.0）",
        xaxis_title="日期",
        yaxis_title="净值",
        hovermode="x unified",
    )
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
        hovertemplate="%{text}<br>回撤 %{x:.1f}%<br>年化收益率 %{y:.1f}%<extra></extra>",
    ))
    fig.update_layout(title="策略风险收益对比（20个基点）",
                      xaxis_title="最大回撤 %（越低越好）",
                      yaxis_title="年化收益率 %（越高越好）")
    return fig


def _holdings_figure(strat: str, held: pd.DataFrame) -> go.Figure:
    name_col = held["bond_name"].fillna("").astype(str) if "bond_name" in held.columns else ""
    labels = held["bond_code"].astype(str) + " " + name_col
    fig = go.Figure(go.Bar(
        x=labels, y=pd.to_numeric(held["target_weight"], errors="coerce") * 100,
        marker_color="#16a34a",
        hovertemplate="%{x}<br>权重 %{y:.2f}%<extra></extra>"))
    fig.update_layout(title=f"{_strategy_label(strat)}持仓权重",
                      xaxis_title="转债", yaxis_title="权重 %")
    return fig


def _weekly_display_series(series: pd.Series) -> pd.Series:
    """展示层每个自然周只保留最后一个可用点；底层日频账本保持不变。"""
    if not isinstance(series, pd.Series) or series.empty:
        return pd.Series(dtype=float)
    clean = series.copy()
    clean.index = pd.DatetimeIndex(pd.to_datetime(clean.index))
    clean = clean[~clean.index.duplicated(keep="last")].sort_index()
    return clean.groupby(clean.index.to_period("W")).tail(1)


def _stitched_weekly_nav(actual: pd.Series | None,
                         reconstructed: pd.Series | None) -> tuple[pd.Series, list[str], pd.Timestamp | None]:
    """把迁移前规则重建与迁移后实际账本接成一条周度收益路径。

    迁移日现实账户重新以 10 万元建账，因此不能直接拼绝对金额。本函数保留迁移前
    重建的累计收益，再把实际账本从迁移日开始的相对收益接在其后；不会改写任一
    底层序列。返回值同时携带每个展示点的来源，供悬停提示披露口径。
    """
    actual_clean = pd.Series(index=pd.DatetimeIndex([]), dtype=float)
    if isinstance(actual, pd.Series) and not actual.empty:
        actual_clean = actual.copy()
        actual_clean.index = pd.DatetimeIndex(pd.to_datetime(actual_clean.index))
        actual_clean = actual_clean[~actual_clean.index.duplicated(keep="last")].sort_index()
    recon_clean = pd.Series(index=pd.DatetimeIndex([]), dtype=float)
    if isinstance(reconstructed, pd.Series) and not reconstructed.empty:
        recon_clean = reconstructed.copy()
        recon_clean.index = pd.DatetimeIndex(pd.to_datetime(recon_clean.index))
        recon_clean = recon_clean[~recon_clean.index.duplicated(keep="last")].sort_index()

    migration = actual_clean.index.min() if not actual_clean.empty else None
    pre = recon_clean[recon_clean.index < migration] if migration is not None else recon_clean
    pre_weekly_raw = _weekly_display_series(pre)
    if migration is not None and not pre_weekly_raw.empty:
        # 迁移周只展示该周最后一个实际账本点；迁移日由竖线标注，不额外塞入
        # 7/8 重建点或 7/9 日点，保证每条曲线每个自然周最多一个数据点。
        pre_weekly_raw = pre_weekly_raw[
            pre_weekly_raw.index.to_period("W") < migration.to_period("W")
        ]
    pieces: list[pd.Series] = []
    sources: list[str] = []
    bridge = 1.0
    if not pre_weekly_raw.empty:
        base = float(pre_weekly_raw.iloc[0])
        if base > 0:
            pre_weekly = pre_weekly_raw / base
            pieces.append(pre_weekly)
            sources.extend(["迁移前规则重建"] * len(pre_weekly))
            anchor_rows = recon_clean[recon_clean.index <= migration] if migration is not None else recon_clean
            if not anchor_rows.empty:
                bridge = float(anchor_rows.iloc[-1]) / base

    if not actual_clean.empty:
        actual_base = float(actual_clean.iloc[0])
        if actual_base > 0:
            actual_weekly = _weekly_display_series(actual_clean / actual_base * bridge)
            pieces.append(actual_weekly)
            sources.extend(["迁移后实际账本"] * len(actual_weekly))

    if not pieces:
        return pd.Series(dtype=float), [], migration
    combined = pd.concat(pieces)
    keep = ~combined.index.duplicated(keep="last")
    if not keep.all():
        sources = [source for source, use in zip(sources, keep) if use]
        combined = combined[keep]
    return combined.sort_index(), sources, migration


def _actual_paper_nav_figure(nav_by_strat: dict,
                             reconstructed_by_strat: dict | None = None) -> go.Figure:
    """6月15日起的可执行账户周度净值：迁移前重建，迁移后实际账本。"""
    fig = go.Figure()
    reconstructed_by_strat = reconstructed_by_strat or {}
    migrations = []
    strategies = [name for name in _PAPER_STRATEGIES
                  if name in nav_by_strat or name in reconstructed_by_strat]
    for strat in strategies:
        weekly, sources, migration = _stitched_weekly_nav(
            nav_by_strat.get(strat), reconstructed_by_strat.get(strat),
        )
        if weekly.empty:
            continue
        if migration is not None:
            migrations.append(migration)
        fig.add_trace(go.Scatter(
            x=weekly.index, y=weekly.values, customdata=sources,
            name=_strategy_label(strat), mode="lines+markers",
            line={"color": _STRATEGY_COLORS.get(strat)},
            hovertemplate=("%{x|%Y-%m-%d}<br>累计净值 %{y:.4f}"
                           "<br>口径：%{customdata}<extra>%{fullData.name}</extra>"),
        ))
    if migrations:
        migration = min(migrations)
        # Plotly's add_vline annotation path tries to average timestamp values and
        # fails with newer pandas. Keep the shape and annotation as separate calls.
        fig.add_vline(x=migration, line_width=1, line_dash="dash", line_color="#64748b")
        fig.add_annotation(
            x=migration, y=1.0, xref="x", yref="paper", text="实际账本起点",
            showarrow=False, xanchor="left", yanchor="bottom",
            font={"color": "#64748b", "size": 11},
        )
    fig.update_layout(title="可执行纸面账户周度净值（6月15日起；迁移前按现实规则重建）",
                      xaxis_title="日期", yaxis_title="累计净值（首个周度点=1.0）",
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
    fig.update_layout(title=f"{_strategy_label(strat)}可执行账户持仓",
                      xaxis_title="转债", yaxis_title="实际权重 %")
    return fig


def _period_pnl_figure(periods_by_strat: dict) -> go.Figure:
    """按相邻周度信号日划分的持仓区间组合收益柱状图。"""
    fig = go.Figure()
    for strat, periods in periods_by_strat.items():
        labels = [f'{p["start"]}→{p["end"]}' for p in periods]
        vals = [p["portfolio_return_pct"] for p in periods]
        fig.add_trace(go.Bar(name=_strategy_label(strat), x=labels, y=vals,
                             hovertemplate="%{x}<br>%{y:.2f}%<extra></extra>"))
    fig.update_layout(title="周度持仓区间盈亏（纸面盯市）",
                      xaxis_title="周度信号区间", yaxis_title="收益率 %",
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
        return _placeholder(
            "历史净值暂不展示：引擎、面板或终值/退市现金证据闸门未通过；"
            "下方可执行纸面账户仍按实际张数、现金和已确认成交独立更新"
        )
    m = backtest["metrics"]
    ex = (m.get("excess") or {}).get("excess_cagr_pct")
    ex_txt = f' ｜ 对中证转债超额年化 {ex}%' if ex is not None else ""
    cards = ('<div class="meta">历史研究口径：每周产生信号、下一交易日开盘成交、单边交易成本10个基点。'
             '已成功生成的候选曲线统一使用到期不少于1年、正股价格不低于2元的资格条件。主策略持有20只并使用'
             '2倍缓冲区；双低深度价值组合由'
             '双低前20只与深度价值前20只各占一半，两部分分别使用2倍缓冲区。现实执行结果见下方纸面账户。</div>')
    recovery_rows = backtest.get("terminal_account_recovery") or []
    if recovery_rows:
        codes = "、".join(str(row.get("bond", "")) for row in recovery_rows)
        cards += (
            '<div class="meta">复杂清偿口径：历史曲线按10万元独立模拟债权人核算。'
            f'{html.escape(codes)}在事件日的完整债权均低于官方全现金档，按公告金额结算；'
            '任一账户债权超过现金档时本页会停止生成，不估算抵债股票或信托份额。</div>'
        )
    cards += (f'<div class="cards">双低主策略：年化收益率 {m.get("cagr_pct")}% ｜ '
              f'最大回撤 {m.get("max_drawdown_pct")}% ｜ 夏普 {m.get("sharpe")} ｜ '
              f'年化换手率 {m.get("annual_turnover_pct")}%{ex_txt}</div>')
    cards += ('<div class="meta">说明：本页只展示通过严格终值证据闸门的历史研究曲线；'
              '纸面账户的跟踪范围与历史曲线可用性分别列示。</div>')
    rp_nav = backtest.get("rp_three_nav")
    rpm = backtest.get("rp_three_metrics")
    if rpm is not None:
        cards += (f'<div class="cards">三腿固定逆波动率组合：年化收益率 {rpm.get("cagr_pct")}% ｜ '
                  f'最大回撤 {rpm.get("max_drawdown_pct")}% ｜ 夏普 {rpm.get("sharpe")} ｜ '
                  f'年化换手率 {rpm.get("annual_turnover_pct")}% '
                  f'（与双低主策略并行跟踪）</div>')
    elif backtest.get("rp_three_error"):
        cards += (
            '<div class="cards"><strong>三腿固定逆波动率组合历史曲线暂不可用</strong>：'
            f'{html.escape(str(backtest["rp_three_error"]))}。'
            '纸面账户仍按实际张数和现金独立记录。</div>'
        )
    dldv_nav = backtest.get("dl_dv_blend_nav")
    dldvm = backtest.get("dl_dv_blend_metrics")
    if dldvm is not None:
        cards += (f'<div class="cards">双低深度价值组合：年化收益率 {dldvm.get("cagr_pct")}% ｜ '
                  f'最大回撤 {dldvm.get("max_drawdown_pct")}% ｜ 夏普 {dldvm.get("sharpe")} ｜ '
                  f'年化换手率 {dldvm.get("annual_turnover_pct")}% '
                  f'（双低占50%，深度价值占50%）</div>')
    elif backtest.get("dl_dv_blend_error"):
        cards += (
            '<div class="cards"><strong>双低深度价值组合历史曲线暂不可用</strong>：'
            f'{html.escape(str(backtest["dl_dv_blend_error"]))}。'
            '纸面账户仍按实际张数和现金独立记录。</div>'
        )
    divs = [
        _fig_div(_nav_figure(backtest["nav"], backtest.get("benchmark"), rp_nav, dldv_nav)),
        _fig_div(_drawdown_figure(backtest["nav"], rp_nav, dldv_nav)),
        _fig_div(_year_figure(m.get("by_year_pct", {}),
                              rp_by_year=(rpm or {}).get("by_year_pct"),
                              dldv_by_year=(dldvm or {}).get("by_year_pct"))),
    ]
    return cards + "\n".join(divs)


def _stoploss_section_html(comparison: dict | None) -> str:
    if not comparison or not comparison.get("variants"):
        return _placeholder("止损实验数据不可用；下方可执行纸面账户不受影响")
    rows = []
    for variant in comparison["variants"]:
        metrics = variant.get("metrics") or {}
        label = html.escape(str(variant.get("label", "")))
        execution = ""
        if variant.get("stop_loss_pct") is not None:
            execution = (f' ｜ 触发 {variant.get("stop_triggers", 0)} 次'
                         f' ｜ 执行 {variant.get("stop_executions", 0)} 次')
        rows.append(
            f'<strong>{label}</strong>：年化收益率 {metrics.get("cagr_pct")}% ｜ '
            f'最大回撤 {metrics.get("max_drawdown_pct")}% ｜ 夏普 {metrics.get("sharpe")} ｜ '
            f'年化换手率 {metrics.get("annual_turnover_pct")}%{execution}'
        )
    note = (
        '<div class="meta">独立研究实验：四条曲线共用双低主策略、到期与正股质量过滤、'
        '周度调仓、2倍缓冲区、下一交易日开盘、显式单边10个基点费用和日线涨跌停近似；'
        '唯一变化是止损阈值。高水位以买入日开盘价初始化，此后随有效收盘价上移；'
        '收盘触发后在下一交易日开盘卖出，并持有现金到下一次正常周度调仓。'
        '本图的无止损基准也应用日线涨跌停阻断，因此可能与上方沿用历史简化执行口径的'
        '正式主曲线略有差异。'
        '8%、10%和15%止损均未纳入当前主策略或纸面账户。</div>'
    )
    summary = '<div class="cards">' + '<br>'.join(rows) + '</div>'
    return note + summary + _fig_div(_stoploss_nav_figure(comparison))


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
    paper = _dashboard_paper_only(paper)
    parts = [f'<div class="cards">最新信号日：{paper.get("signal_date", "?")} ｜ '
             '优先展示可执行账户；底层每日盯市记账，净值图和持仓区间只按周度展示；'
             '6月15日至7月8日按当时冻结名单和现实成交规则重建，7月9日起使用实际账本</div>']

    account_audit = paper.get("actual_account_audit", {})
    unsafe_accounts = {
        strategy: audit for strategy, audit in account_audit.items()
        if audit.get("status") in {"DEGRADED", "BLOCKED_LEDGER"}
    }
    if unsafe_accounts:
        rows = []
        for strategy, audit in unsafe_accounts.items():
            warnings = "；".join(
                _account_warning_cn(item) for item in audit.get("warnings", [])
            )
            status = str(audit.get("status", ""))
            rows.append(
                "<tr>"
                f"<td>{html.escape(_strategy_label(strategy))}</td>"
                f"<td>{html.escape(_ACCOUNT_STATUS_LABELS.get(status, status))}</td>"
                f"<td>{html.escape(warnings)}</td>"
                "</tr>"
            )
        parts.append(
            '<div class="risk-alert"><strong>账户账本失败关闭：</strong>'
            '下列账户的净值、资产卡和周度区间已停止展示；实际张数持仓仅供继续处置。'
            '<table><thead><tr><th>策略</th><th>状态</th><th>原因</th></tr></thead><tbody>'
            + "".join(rows) + "</tbody></table></div>"
        )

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
            source_code = str(item.get("announcement_source", "") or "")
            source_text = _ANNOUNCEMENT_SOURCE_LABELS.get(source_code, source_code or "待核验")
            confirmations = [
                _ANNOUNCEMENT_SOURCE_LABELS.get(value, value)
                for value in str(item.get("evidence_sources", "") or "").split(",")
                if value
            ]
            if len(confirmations) > 1:
                source_text += f"（{'、'.join(confirmations)}交叉确认）"
            rows.append(
                "<tr>"
                f"<td>{html.escape(_strategy_label(item.get('strategy', '')))}</td>"
                f"<td>{html.escape(str(item.get('bond_code', '')))} {html.escape(str(item.get('bond_name', '')))}</td>"
                f"<td>{html.escape(str(item.get('redeem_status', '')))}</td>"
                f"<td>{html.escape(str(item.get('shares', '')))}</td>"
                f"<td>{html.escape(last_trade)}</td>"
                f"<td>{html.escape(source_text)}</td>"
                f"<td>{evidence}</td>"
                "</tr>"
            )
        parts.append(
            '<div class="risk-alert"><strong>强赎风控：以下实际持仓已进入退出队列，禁止新买。</strong>'
            '<table><thead><tr><th>策略</th><th>转债</th><th>状态</th><th>张数</th>'
            '<th>最后交易日</th><th>公告源</th><th>官方证据</th></tr></thead><tbody>'
            + "".join(rows) + "</tbody></table></div>"
        )

    accounts = paper.get("actual_accounts", {})
    if accounts:
        account_text = []
        for strat, item in accounts.items():
            account_text.append(
                f'{_strategy_label(strat)}：资产 {item["nav"]:,.2f} 元 ｜ 现金 {item["cash"]:,.2f} 元 '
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
                f"<td>{html.escape(_strategy_label(item.get('strategy', '')))}</td>"
                f"<td>{html.escape(str(item.get('bond_code', '')))} {html.escape(str(item.get('bond_name', '')))}</td>"
                f"<td>{html.escape(_code_label(item.get('action', ''), _ACTION_LABELS))}</td>"
                f"<td>{html.escape(str(item.get('remaining_shares', '')))}</td>"
                f"<td>{html.escape(str(item.get('attempts', '')))}</td>"
                f"<td>{html.escape(_code_label(item.get('order_kind', ''), _ORDER_KIND_LABELS))}</td>"
                f"<td>{html.escape(_code_label(item.get('last_reason', ''), _REASON_LABELS))}</td>"
                f"<td>{html.escape(str(item.get('updated_at', '')))}</td>"
                "</tr>"
            )
        parts.append(
            '<div class="risk-alert"><strong>待执行或待重试订单（计划中/部分成交）</strong>'
            '<table><thead><tr><th>策略</th><th>转债</th><th>方向</th><th>剩余张数</th>'
            '<th>尝试</th><th>类型</th><th>原因</th><th>更新时间</th></tr></thead><tbody>'
            + "".join(rows) + "</tbody></table></div>"
        )
    actual_nav = paper.get("actual_nav", {})
    reconstructed_nav = paper.get("reconstructed_nav", {})
    if actual_nav or reconstructed_nav:
        parts.append(
            '<div class="meta"><strong>周度净值口径：</strong>'
            '迁移前使用当时已冻结的纸面名单，按10万元、10张整手、卖出优先、现金约束、'
            '2.6bp费用、12bp单边滑点、上一交易日成交量1%容量及涨跌停限制重建；'
            '这不是历史券商成交回报。7月9日起改用真实张数、现金、费用和实际纸面成交账本；'
            '为连续展示，只把迁移后的相对收益接在重建曲线之后。</div>'
        )
        parts.append(_fig_div(_actual_paper_nav_figure(actual_nav, reconstructed_nav)))
    for strat, held in paper.get("actual_holdings", {}).items():
        parts.append(_fig_div(_actual_holdings_figure(strat, held)))

    periods_by_strat = paper.get("periods", {})
    if periods_by_strat:
        parts.append(
            '<div class="meta"><strong>周度持仓区间口径：</strong>'
            '仅使用实际账户的净值、现金、张数、费用、成交与公司行为账本；'
            '不读取旧目标权重估算。历史开盘重建参与现金核对，但不作为实时成交证据。</div>'
        )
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
<h2>单券追踪止损实验：无止损与8% / 10% / 15%</h2>
{stoploss}
<h2>模拟盘：持仓与纸面盈亏</h2>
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
        stoploss=_stoploss_section_html(
            backtest.get("stoploss_comparison") if backtest else None
        ),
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
    paper = collect_paper()
    freshness_data = collect_freshness()
    data_date = str((freshness_data or {}).get("panel_end") or "未知")
    if backtest and len(backtest["nav"]):
        data_date = str(backtest["nav"].index.max().date())
    elif paper and paper.get("signal_date"):
        data_date = max(data_date, str(paper["signal_date"])) if data_date != "未知" else str(paper["signal_date"])
    freshness = _freshness_line(freshness_data)
    body = embed_plotlyjs(assemble_html(backtest, None, paper, data_date,
                                        freshness=freshness))
    today = dt.date.today().isoformat()
    path = REPORTS_DIR / f"dashboard_{today}.html"
    path.write_text(body, encoding="utf-8")
    print(f"[dashboard] 已生成：{path}")
    return str(path)


if __name__ == "__main__":
    run()
