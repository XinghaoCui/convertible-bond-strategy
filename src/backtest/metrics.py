"""绩效指标：从每日净值序列算年化、回撤、夏普、Calmar、换手、分年份、月胜率。"""
from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 244  # 可转债年均交易日，近似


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
    out = {}
    for y, g in nav.groupby(nav.index.year):
        out[int(y)] = round((g.iloc[-1] / g.iloc[0] - 1) * 100, 2)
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
    return {
        "benchmark_cagr_pct": round(bench_cagr * 100, 2),
        "excess_cagr_pct": round((strat_cagr - bench_cagr) * 100, 2),
        "benchmark_total_pct": round((b_c.iloc[-1] - 1) * 100, 2),
    }
