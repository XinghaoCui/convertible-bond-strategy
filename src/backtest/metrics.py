"""绩效指标：从每日净值序列算年化、回撤、夏普、Calmar、换手、分年份、月胜率。"""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 244  # 可转债年均交易日，近似


def anchored_nav_slice(
    nav: pd.Series,
    *,
    start: pd.Timestamp | str | None = None,
    end: pd.Timestamp | str | None = None,
) -> pd.Series:
    """Slice a performance window while retaining its prior-close anchor.

    Period returns beginning on ``start`` need the last NAV before that date
    as their denominator.  Slicing first and then calling ``pct_change`` would
    silently discard the first in-window trading day's return.
    """
    clean = nav.dropna().sort_index()
    if clean.empty:
        return clean
    start_ts = pd.Timestamp(start) if start is not None else None
    end_ts = pd.Timestamp(end) if end is not None else None
    mask = pd.Series(True, index=clean.index)
    if start_ts is not None:
        mask &= clean.index >= start_ts
    if end_ts is not None:
        mask &= clean.index <= end_ts
    sample = clean.loc[mask.to_numpy()]
    if sample.empty or start_ts is None:
        return sample
    prior = clean[clean.index < start_ts]
    if prior.empty:
        return sample
    return pd.concat([prior.iloc[[-1]], sample])


def compute_metrics(nav: pd.Series, turnover: pd.Series | None = None,
                    benchmark: pd.Series | None = None) -> dict:
    nav = nav.dropna()
    ret = nav.pct_change().dropna()
    n_years = max((nav.index[-1] - nav.index[0]).days / 365.25, 1e-9)

    total_return = nav.iloc[-1] / nav.iloc[0] - 1
    cagr = (nav.iloc[-1] / nav.iloc[0]) ** (1 / n_years) - 1
    vol = ret.std() * np.sqrt(TRADING_DAYS)
    sharpe = (ret.mean() * TRADING_DAYS) / (ret.std() * np.sqrt(TRADING_DAYS)) if ret.std() > 0 else np.nan
    mdd = _max_drawdown(nav)
    calmar = cagr / abs(mdd) if mdd < 0 else np.nan

    res = {
        "start": str(nav.index[0].date()),
        "end": str(nav.index[-1].date()),
        "years": round(n_years, 2),
        "total_return_pct": round(total_return * 100, 2),
        "cagr_pct": round(cagr * 100, 2),
        "vol_pct": round(vol * 100, 2),
        "sharpe": round(sharpe, 2),
        "max_drawdown_pct": round(mdd * 100, 2),
        "calmar": round(calmar, 2) if np.isfinite(calmar) else None,
        "by_year_pct": _by_year(nav),
        "monthly_win_rate_pct": _monthly_win_rate(nav),
    }
    if turnover is not None and len(turnover):
        rebs_per_year = len(turnover) / n_years
        res["avg_turnover_pct"] = round(float(turnover.mean()) * 100, 2)
        res["annual_turnover_pct"] = round(float(turnover.mean()) * rebs_per_year * 100, 2)
    if benchmark is not None:
        res["excess"] = _excess(nav, benchmark)
    return res


def _max_drawdown(nav: pd.Series) -> float:
    peak = nav.cummax()
    return float((nav / peak - 1).min())


def _by_year(nav: pd.Series) -> dict:
    """分年收益。基数用上一年最后一个净值：若用当年首日净值做基数，
    每年第一个交易日的收益会被静默丢掉（一年丢一天，长样本累计偏差可观）。
    首年没有上一年，用自身首日净值。"""
    out = {}
    prev_last = None
    for y, g in nav.groupby(nav.index.year):
        base = prev_last if prev_last is not None else g.iloc[0]
        out[int(y)] = round((g.iloc[-1] / base - 1) * 100, 2)
        prev_last = g.iloc[-1]
    return out


def _monthly_win_rate(nav: pd.Series) -> float:
    m = nav.resample("ME").last()
    mr = m.pct_change().dropna()
    if not len(mr):
        return float("nan")
    return round(float((mr > 0).mean()) * 100, 2)


def _excess(nav: pd.Series, bench: pd.Series) -> dict:
    b = bench.reindex(nav.index).ffill().dropna()
    common = nav.index.intersection(b.index)
    if len(common) < 2:
        return {}
    nav_c = nav.loc[common] / nav.loc[common].iloc[0]
    b_c = b.loc[common] / b.loc[common].iloc[0]
    n_years = max((common[-1] - common[0]).days / 365.25, 1e-9)
    strat_cagr = nav_c.iloc[-1] ** (1 / n_years) - 1
    bench_cagr = b_c.iloc[-1] ** (1 / n_years) - 1
    # 简单 beta/alpha：策略日收益对基准日收益回归
    rs = nav_c.pct_change().dropna()
    rb = b_c.pct_change().reindex(rs.index).dropna()
    common_r = rs.index.intersection(rb.index)
    beta = alpha_ann = None
    if len(common_r) > 30 and rb.loc[common_r].var() > 0:
        cov = np.cov(rs.loc[common_r], rb.loc[common_r])[0, 1]
        beta = float(cov / rb.loc[common_r].var())
        alpha_daily = float(rs.loc[common_r].mean() - beta * rb.loc[common_r].mean())
        alpha_ann = round(alpha_daily * TRADING_DAYS * 100, 2)
    return {
        "benchmark_cagr_pct": round(bench_cagr * 100, 2),
        "excess_cagr_pct": round((strat_cagr - bench_cagr) * 100, 2),
        "benchmark_total_pct": round((b_c.iloc[-1] - 1) * 100, 2),
        "beta": round(beta, 3) if beta is not None else None,
        "alpha_ann_pct": alpha_ann,
    }


def trade_metrics(result) -> dict:
    """从回测结果的成交流水与执行日志算成交层面的绩效与执行质量。

    需要 result 带 trades / exec_log（即回测时传了 CBTradingRules）。没有这些数据时
    相应字段返回 None，并标注 note，绝不用估计值冒充真实成交统计。
    """
    trades = getattr(result, "trades", None) or []
    exec_log = getattr(result, "exec_log", None) or []
    if not trades:
        return {
            "note": "本次回测未启用真实成交模型（未传 CBTradingRules），无逐笔成交流水，"
                    "成交层面指标不可得。需要时用 rules=DEFAULT_CB_RULES 重跑。",
            "n_trades": 0,
            "fill_rate_pct": None,
            "total_fee": None,
            "total_slippage_cost": None,
        }
    fees = [t["fee"] for t in trades]
    slips = [t["slippage_cost"] for t in trades]
    # 按券配对买卖，估单笔已实现盈亏（均价成本近似）。部分减仓只按卖出份额
    # 消耗成本台账，剩余持仓成本保留，旧实现一笔卖出就清空台账，后续减仓
    # 因台账为空被静默丢弃，周频权重模式下已实现盈亏被系统性低计。
    pnl_by_bond: dict[str, float] = {}
    open_sh: dict[str, float] = {}
    open_cost: dict[str, float] = {}
    realized = []
    for t in sorted(trades, key=lambda x: x["date"]):
        b = t["bond"]
        if t["side"] == "buy":
            open_sh[b] = open_sh.get(b, 0.0) + t["shares"]
            open_cost[b] = open_cost.get(b, 0.0) + t["exec_price"] * t["shares"]
        else:  # sell：按当前均价成本结转卖出份额的盈亏，台账等比例扣减
            sh = open_sh.get(b, 0.0)
            if sh > 0:
                avg_cost = open_cost[b] / sh
                sell_sh = min(abs(t["shares"]), sh)
                pnl = (t["exec_price"] - avg_cost) * sell_sh
                realized.append(pnl)
                pnl_by_bond[b] = pnl_by_bond.get(b, 0.0) + pnl
                open_sh[b] = sh - sell_sh
                open_cost[b] = avg_cost * open_sh[b]
    realized = pd.Series(realized, dtype=float)
    wins = realized[realized > 0]
    losses = realized[realized < 0]
    reasons: dict[str, int] = {}
    for e in exec_log:
        reasons[e["reason"]] = reasons.get(e["reason"], 0) + 1
    partial_reasons = {"volume_cap_partial_fill", "cash_constraint_partial_fill"}
    n_failed = sum(v for k, v in reasons.items() if k not in partial_reasons)
    attempted = len(trades) + n_failed
    return {
        "n_trades": len(trades),
        "n_realized_round_trips": int(len(realized)),
        "win_rate_pct": round(float((realized > 0).mean()) * 100, 2) if len(realized) else None,
        "profit_loss_ratio": round(float(wins.mean() / abs(losses.mean())), 2)
        if len(wins) and len(losses) and losses.mean() != 0 else None,
        "avg_trade_pnl": round(float(realized.mean()), 6) if len(realized) else None,
        "max_single_loss": round(float(realized.min()), 6) if len(realized) else None,
        "total_fee": round(float(sum(fees)), 6),
        "total_slippage_cost": round(float(sum(slips)), 6),
        "fill_rate_pct": round(len(trades) / attempted * 100, 2) if attempted else None,
        "n_failed_fills": int(n_failed),
        "n_partial_fills": int(sum(reasons.get(k, 0) for k in partial_reasons)),
        "unfilled_reasons": reasons,
    }


def avg_holding_days(result) -> float | None:
    """平均持仓天数：用调仓段长度的简单近似（相邻调仓日间隔的均值）。"""
    rebs = getattr(result, "rebalances", None) or []
    if len(rebs) < 2:
        return None
    gaps = [(rebs[i + 1] - rebs[i]).days for i in range(len(rebs) - 1)]
    return round(float(np.mean(gaps)), 1) if gaps else None
