"""Run the frozen 2026-07 recent-market convertible-bond factor study.

Usage from the repository root::

    python -B -m src.backtest.run_recent_factor_mining

The script writes a research report only.  It never changes dashboard or paper
strategy configuration, even if a candidate passes the pre-registered gate.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json

import numpy as np
import pandas as pd

from src.backtest.engine import BacktestResult
from src.backtest.factor_statistics import moving_block_max_mean_test
from src.backtest.loader import aligned_wides
from src.backtest.metrics import compute_metrics
from src.backtest.portfolio import topn_target_builder
from src.backtest.recent_attribution import (
    build_opportunity_rows,
    complete_signal_windows,
    factor_quintile_returns,
)
from src.backtest.runner import run_cb_backtest
from src.config import DATA_DIR, REPORTS_DIR, REPO_ROOT, ensure_dirs
from src.strategy.filters import _stock_close_wide, main_strategy_eligible
from src.strategy.recent_factors import FACTOR_NAMES, build_recent_factor_signals
from src.strategy.signals import deep_value_signal

N_HOLD = 20
BUFFER = 2.0
COVERAGE_FLOOR = 0.6
COSTS = (10.0, 20.0, 50.0)
START_2023 = pd.Timestamp("2023-01-01")
END_2024 = pd.Timestamp("2024-12-31")
START_2025 = pd.Timestamp("2025-01-01")
BOOT_BLOCK = 8
BOOT_SAMPLES = 2_000
BOOT_SEED = 20_260_713

LABELS = {
    "stock_downside_vol_40": "正股下行半方差",
    "stock_rsj_40": "正股RSJ",
    "cb_rsj_40": "转债RSJ",
    "cheap_option_proxy_40": "便宜期权代理",
    "main": "双低主策略",
    "low_premium": "低溢价",
    "cb_lowvol": "转债低波",
    "deep_value": "深度价值",
}

GATE_LABELS = {
    "cagr_20bp_2023_plus": "20bp、2023+ CAGR至少高1pp",
    "sharpe_20bp_2023_plus": "20bp、2023+ 夏普至少高0.10",
    "drawdown_20bp_2023_plus": "20bp、2023+ 回撤恶化不超过1pp",
    "turnover_20bp_2023_plus": "20bp、2023+ 换手不超过主策略110%",
    "cagr_50bp_2023_plus": "50bp、2023+ CAGR不低于主策略",
    "recent_cagr_and_sharpe": "2025+ CAGR和夏普都高于主策略",
    "ic_both_recent_slices": "2023-2024与2025+平均Rank IC均为正",
    "quintile_spread_both_slices": "两段Q1-Q5周均收益差均为正",
    "coverage": "2023+因子覆盖率至少80%",
    "single_year_concentration": "单一年份不超过正主动收益60%",
    "reality_check": "四候选主动收益Reality Check校正p值不高于0.10",
}


def _panel_wide(field: str, index: pd.Index, columns: pd.Index) -> pd.DataFrame:
    panel = pd.read_csv(
        DATA_DIR / "daily" / "double_low_panel.csv",
        dtype={"bond_code": str},
        parse_dates=["date"],
    )
    return (panel.pivot_table(index="date", columns="bond_code", values=field)
            .reindex(index=index, columns=columns))


def _run(
    score: pd.DataFrame,
    open_wide: pd.DataFrame,
    close_wide: pd.DataFrame,
    eligible: pd.DataFrame,
    cost: float,
) -> BacktestResult:
    target_builder = topn_target_builder(
        score,
        eligible,
        N_HOLD,
        BUFFER,
        coverage_floor=COVERAGE_FLOOR,
    )
    return run_cb_backtest(
        score,
        open_wide,
        close_wide,
        n_hold=N_HOLD,
        freq="W",
        cost_bps=cost,
        eligible_wide=eligible,
        buffer_mult=BUFFER,
        target_weight_builder=target_builder,
        freeze_targets=True,
    )


def _slice_metrics(
    result: BacktestResult,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
) -> dict:
    full = result.nav
    inside = full.index
    if start is not None:
        inside = inside[inside >= start]
    if end is not None:
        inside = inside[inside <= end]
    if not len(inside):
        raise ValueError("Requested NAV slice is empty")

    base_date = None
    first = inside[0]
    if start is not None:
        prior = full.index[full.index < start]
        if len(prior):
            base_date = prior[-1]
            first = base_date
    nav = full[full.index >= first]
    if end is not None:
        nav = nav[nav.index <= end]
    turnover = result.turnover
    if start is not None:
        turnover = turnover[turnover.index >= start]
    if end is not None:
        turnover = turnover[turnover.index <= end]
    metrics = compute_metrics(nav, turnover=turnover)
    metrics["_gate_raw"] = _raw_gate_metrics(nav, turnover)
    metrics["analysis_start"] = str(inside[0].date())
    metrics["analysis_end"] = str(inside[-1].date())
    metrics["base_date"] = str(base_date.date()) if base_date is not None else None
    low_year = start.year if start is not None else int(inside[0].year)
    high_year = end.year if end is not None else int(inside[-1].year)
    metrics["by_year_pct"] = {
        year: value for year, value in metrics["by_year_pct"].items()
        if low_year <= int(year) <= high_year
    }
    return metrics


def _raw_gate_metrics(nav: pd.Series, turnover: pd.Series) -> dict[str, float | None]:
    """Unrounded values used only for pass/fail decisions."""
    clean = nav.dropna()
    returns = clean.pct_change(fill_method=None).dropna()
    years = max((clean.index[-1] - clean.index[0]).days / 365.25, 1e-9)
    ratio = float(clean.iloc[-1] / clean.iloc[0])
    cagr = ratio ** (1.0 / years) - 1.0
    std = float(returns.std())
    sharpe = (
        float(returns.mean()) * 244.0 / (std * np.sqrt(244.0))
        if std > 0 else None
    )
    drawdown = float((clean / clean.cummax() - 1.0).min())
    annual_turnover = (
        float(turnover.mean()) * (len(turnover) / years) * 100.0
        if len(turnover) else None
    )
    return {
        "cagr_pct": cagr * 100.0,
        "sharpe": sharpe,
        "max_drawdown_pct": drawdown * 100.0,
        "annual_turnover_pct": annual_turnover,
    }


def _segments(result: BacktestResult) -> dict[str, dict]:
    return {
        "full": _slice_metrics(result),
        "pre_2023": _slice_metrics(result, end=pd.Timestamp("2022-12-30")),
        "years_2023_2024": _slice_metrics(result, START_2023, END_2024),
        "from_2023": _slice_metrics(result, START_2023),
        "from_2025": _slice_metrics(result, START_2025),
    }


def _weekly_returns(nav: pd.Series, start: pd.Timestamp = START_2023) -> pd.Series:
    # Drop empty holiday weeks before pct_change, otherwise the first week back
    # loses the full cross-holiday return.
    weekly = (
        nav.resample("W-FRI").last().dropna()
        .pct_change(fill_method=None).dropna()
    )
    return weekly[weekly.index >= start]


def _label_window(
    rows: pd.DataFrame,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
) -> pd.DataFrame:
    """Slice diagnostics by the full entry-to-exit label window."""
    sample = rows
    if start is not None:
        date_col = "entry_date" if "entry_date" in sample else "signal_date"
        sample = sample[sample[date_col] >= start]
    if end is not None:
        date_col = "exit_date" if "exit_date" in sample else "signal_date"
        sample = sample[sample[date_col] <= end]
    return sample


def _weekly_corr(left: pd.Series, right: pd.Series) -> float | None:
    frame = pd.concat([_weekly_returns(left), _weekly_returns(right)], axis=1).dropna()
    return round(float(frame.iloc[:, 0].corr(frame.iloc[:, 1])), 4) if len(frame) >= 3 else None


def _active_weekly(alternative: pd.Series, baseline: pd.Series) -> pd.Series:
    frame = pd.concat(
        [_weekly_returns(alternative), _weekly_returns(baseline)], axis=1,
    ).dropna()
    return frame.iloc[:, 0] - frame.iloc[:, 1]


def _rank_ic_series(
    rows: pd.DataFrame,
    factor: str,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
) -> pd.Series:
    sample = _label_window(rows, start, end)
    records: dict[pd.Timestamp, float] = {}
    for signal, group in sample.groupby("signal_date", sort=True):
        complete = group[[factor, "forward_return"]].dropna()
        if len(complete) < 5 or complete[factor].nunique() < 2:
            continue
        prediction = (-complete[factor]).rank(method="average")
        realized = complete["forward_return"].rank(method="average")
        value = prediction.corr(realized)
        if pd.notna(value):
            records[pd.Timestamp(signal)] = float(value)
    return pd.Series(records, dtype=float).sort_index()


def _rank_autocorrelation(
    rows: pd.DataFrame,
    factor: str,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
) -> float | None:
    sample = _label_window(rows, start, end)
    prior: pd.Series | None = None
    values: list[float] = []
    for _, group in sample.groupby("signal_date", sort=True):
        current = group.dropna(subset=[factor]).set_index("bond_code")[factor]
        current = current.rank(method="average", pct=True)
        if prior is not None:
            common = prior.index.intersection(current.index)
            if len(common) >= 5:
                corr = prior.loc[common].corr(current.loc[common])
                if pd.notna(corr):
                    values.append(float(corr))
        prior = current
    return round(float(np.mean(values)), 4) if values else None


def _diagnostic(
    rows: pd.DataFrame,
    factor: str,
    start: pd.Timestamp,
    end: pd.Timestamp | None = None,
) -> dict:
    sample = _label_window(rows, start, end).copy()
    ic = _rank_ic_series(sample, factor)
    table = factor_quintile_returns(sample, [factor])
    group = table[table["feature"] == factor].set_index("quintile")
    q = {
        int(number): float(group.at[number, "mean_weekly_return"])
        for number in group.index
    }
    low = q.get(1)
    high = q.get(5)
    spread = low - high if low is not None and high is not None else None
    monotonic = None
    if len(q) >= 3:
        monotonic = float(pd.Series(q).corr(pd.Series(q).index.to_series()))
    raw_ic_mean = float(ic.mean()) if len(ic) else None
    raw_spread_pct = float(spread) * 100.0 if spread is not None else None
    raw_coverage = (
        float(sample[factor].notna().mean()) * 100.0 if len(sample) else None
    )
    return {
        "signal_start": str(sample["signal_date"].min().date()) if len(sample) else None,
        "signal_end": str(sample["signal_date"].max().date()) if len(sample) else None,
        "n_weeks": int(sample["signal_date"].nunique()),
        "candidate_rows": int(len(sample)),
        "coverage_pct": round(float(sample[factor].notna().mean()) * 100.0, 2)
        if len(sample) else None,
        "rank_ic_n": int(len(ic)),
        "rank_ic_mean": round(float(ic.mean()), 4) if len(ic) else None,
        "rank_ic_median": round(float(ic.median()), 4) if len(ic) else None,
        "positive_ic_week_pct": round(float((ic > 0).mean()) * 100.0, 2)
        if len(ic) else None,
        "quintile_weekly_return": {str(key): round(value, 8) for key, value in q.items()},
        "q1_minus_q5_weekly_pct": round(float(spread) * 100.0, 4)
        if spread is not None else None,
        "quintile_monotonic_corr": round(monotonic, 4) if monotonic is not None else None,
        "rank_autocorrelation": _rank_autocorrelation(sample, factor),
        "_gate_raw": {
            "rank_ic_mean": raw_ic_mean,
            "q1_minus_q5_weekly_pct": raw_spread_pct,
            "coverage_pct": raw_coverage,
        },
    }


def _label_audit(
    rows: pd.DataFrame,
    start: pd.Timestamp | None = None,
    end: pd.Timestamp | None = None,
) -> dict:
    sample = _label_window(rows, start, end)
    total = int(len(sample))
    complete = int(sample["forward_return"].notna().sum()) if total else 0
    proxy_mask = (
        sample["label_is_proxy"].fillna(False).astype(bool)
        if "label_is_proxy" in sample
        else pd.Series(False, index=sample.index)
    )
    proxy = int(proxy_mask.sum()) if total else 0
    selected = sample[sample["selected"]] if total and "selected" in sample else sample.iloc[0:0]
    selected_proxy = (
        int(selected["label_is_proxy"].fillna(False).astype(bool).sum())
        if len(selected) and "label_is_proxy" in selected else 0
    )
    return {
        "rows": total,
        "complete_labels": complete,
        "label_coverage_pct": round(complete / total * 100.0, 4) if total else None,
        "prior_close_mark_labels": proxy,
        "prior_close_mark_pct": round(proxy / total * 100.0, 4) if total else None,
        "selected_rows": int(len(selected)),
        "selected_prior_close_marks": selected_proxy,
        "selected_prior_close_mark_pct": (
            round(selected_proxy / len(selected) * 100.0, 4) if len(selected) else None
        ),
        "policy": (
            "scheduled exit open; if absent, last valid close strictly before "
            "exit date is a mark, never an invented fill"
        ),
    }


def _proxy_quintile_audit(
    rows: pd.DataFrame,
    factor: str,
    start: pd.Timestamp,
    end: pd.Timestamp | None = None,
) -> dict[str, dict[str, float | int | None]]:
    """Show whether prior-close label proxies concentrate in factor quintiles."""
    sample = _label_window(rows, start, end).dropna(
        subset=[factor, "forward_return"],
    ).copy()
    if sample.empty:
        return {}
    sample["quintile"] = sample.groupby("signal_date")[factor].transform(
        lambda values: np.ceil(
            values.rank(method="average", pct=True) * 5.0,
        ).clip(1, 5),
    )
    sample = sample.dropna(subset=["quintile"])
    sample["quintile"] = sample["quintile"].astype(int)
    proxy = sample["label_is_proxy"].fillna(False).astype(bool)
    sample["proxy"] = proxy
    out: dict[str, dict[str, float | int | None]] = {}
    for quintile in range(1, 6):
        group = sample[sample["quintile"].eq(quintile)]
        count = int(len(group))
        proxy_count = int(group["proxy"].sum()) if count else 0
        out[str(quintile)] = {
            "rows": count,
            "proxy_labels": proxy_count,
            "proxy_pct": round(proxy_count / count * 100.0, 4) if count else None,
        }
    return out


def _research_provenance(data_end: pd.Timestamp) -> dict:
    protocol = REPO_ROOT / "docs" / "recent_factor_mining_2026-07.md"
    protocol_text = protocol.read_text(encoding="utf-8")
    frozen_text = protocol_text.split("## 7. 运行结果", 1)[0]
    implementation_files = [
        REPO_ROOT / "src" / "strategy" / "recent_factors.py",
        REPO_ROOT / "src" / "backtest" / "factor_statistics.py",
        REPO_ROOT / "src" / "backtest" / "run_recent_factor_mining.py",
        REPO_ROOT / "src" / "backtest" / "recent_attribution.py",
        REPO_ROOT / "src" / "backtest" / "runner.py",
        REPO_ROOT / "src" / "backtest" / "engine.py",
        REPO_ROOT / "src" / "backtest" / "metrics.py",
        REPO_ROOT / "src" / "backtest" / "loader.py",
        REPO_ROOT / "src" / "backtest" / "calendar.py",
        REPO_ROOT / "src" / "strategy" / "filters.py",
        REPO_ROOT / "src" / "strategy" / "signals.py",
    ]
    implementation = hashlib.sha256()
    for path in implementation_files:
        implementation.update(path.relative_to(REPO_ROOT).as_posix().encode("utf-8"))
        implementation.update(b"\0")
        implementation.update(path.read_bytes())
        implementation.update(b"\0")
    return {
        "protocol_path": str(protocol.relative_to(REPO_ROOT)),
        "protocol_frozen_sections_sha256": hashlib.sha256(
            frozen_text.encode("utf-8"),
        ).hexdigest(),
        "protocol_hash_scope": "UTF-8 text before '## 7. 运行结果'",
        "implementation_sha256": implementation.hexdigest(),
        "implementation_files": [
            str(path.relative_to(REPO_ROOT)).replace("\\", "/")
            for path in implementation_files
        ],
        "data_cutoff": str(pd.Timestamp(data_end).date()),
        "precommit_status": (
            "The initial protocol was written before viewing results but was not "
            "committed or externally timestamped; this hash is reproducibility "
            "metadata, not cryptographic proof of the original freeze time."
        ),
    }


def _selected_sets(
    score: pd.DataFrame,
    open_wide: pd.DataFrame,
    close_wide: pd.DataFrame,
    eligible: pd.DataFrame,
    windows: pd.DataFrame,
) -> dict[pd.Timestamp, set[str]]:
    rows = build_opportunity_rows(
        score,
        open_wide,
        close_wide,
        eligible,
        windows,
        n_hold=N_HOLD,
        buffer_mult=BUFFER,
    )
    selected = rows.loc[rows["selected"]]
    return {
        pd.Timestamp(day): set(group["bond_code"].astype(str))
        for day, group in selected.groupby("signal_date")
    }


def _mean_overlap(
    left: dict[pd.Timestamp, set[str]],
    right: dict[pd.Timestamp, set[str]],
) -> dict:
    days = sorted(day for day in set(left) & set(right) if day >= START_2023)
    values = [len(left[day] & right[day]) / N_HOLD for day in days]
    return {
        "n_weeks": int(len(values)),
        "mean_pct": round(float(np.mean(values)) * 100.0, 2) if values else None,
        "median_pct": round(float(np.median(values)) * 100.0, 2) if values else None,
    }


def _active_concentration(active: pd.Series) -> dict:
    by_year = active.groupby(active.index.year).sum() * 100.0
    positive = by_year[by_year > 0]
    if positive.empty:
        largest_year = None
        share = None
    else:
        largest_year = int(positive.idxmax())
        share = float(positive.max() / positive.sum()) * 100.0
    return {
        "weekly_active_return_sum_by_year_pct": {
            int(year): round(float(value), 4) for year, value in by_year.items()
        },
        "largest_positive_year": largest_year,
        "largest_positive_year_share_pct": round(share, 2) if share is not None else None,
        "note": "Arithmetic weekly active-return sum; not an additive CAGR decomposition.",
        "_gate_raw": {"largest_positive_year_share_pct": share},
    }


def _delta(alternative: dict, baseline: dict) -> dict:
    alternative_raw = alternative.get("_gate_raw", alternative)
    baseline_raw = baseline.get("_gate_raw", baseline)
    base_turnover = float(baseline_raw["annual_turnover_pct"])
    return {
        "cagr_pp": alternative_raw["cagr_pct"] - baseline_raw["cagr_pct"],
        "sharpe": alternative_raw["sharpe"] - baseline_raw["sharpe"],
        "max_drawdown_pp": (
            alternative_raw["max_drawdown_pct"] - baseline_raw["max_drawdown_pct"]
        ),
        "annual_turnover_ratio": (
            alternative_raw["annual_turnover_pct"] / base_turnover
            if base_turnover > 0 else None
        ),
    }


def _gate(
    baseline: dict[float, dict],
    candidate: dict[float, dict],
    diagnostics: dict,
    concentration: dict,
    adjusted_active_pvalue: float | None,
) -> dict:
    delta20 = _delta(candidate[20.0]["from_2023"], baseline[20.0]["from_2023"])
    delta50 = _delta(candidate[50.0]["from_2023"], baseline[50.0]["from_2023"])
    recent_alt = candidate[20.0]["from_2025"].get(
        "_gate_raw", candidate[20.0]["from_2025"],
    )
    recent_base = baseline[20.0]["from_2025"].get(
        "_gate_raw", baseline[20.0]["from_2025"],
    )
    diag_2324 = diagnostics["years_2023_2024"]
    diag_25 = diagnostics["from_2025"]
    diag_23 = diagnostics["from_2023"]
    share = concentration.get("_gate_raw", {}).get(
        "largest_positive_year_share_pct",
        concentration["largest_positive_year_share_pct"],
    )
    raw_2324 = diag_2324.get("_gate_raw", diag_2324)
    raw_25 = diag_25.get("_gate_raw", diag_25)
    raw_23 = diag_23.get("_gate_raw", diag_23)
    checks = {
        "cagr_20bp_2023_plus": delta20["cagr_pp"] >= 1.0,
        "sharpe_20bp_2023_plus": delta20["sharpe"] >= 0.10,
        "drawdown_20bp_2023_plus": delta20["max_drawdown_pp"] >= -1.0,
        "turnover_20bp_2023_plus": (
            delta20["annual_turnover_ratio"] is not None
            and delta20["annual_turnover_ratio"] <= 1.10
        ),
        "cagr_50bp_2023_plus": delta50["cagr_pp"] >= 0.0,
        "recent_cagr_and_sharpe": (
            recent_alt["cagr_pct"] > recent_base["cagr_pct"]
            and recent_alt["sharpe"] > recent_base["sharpe"]
        ),
        "ic_both_recent_slices": (
            raw_2324["rank_ic_mean"] is not None
            and raw_2324["rank_ic_mean"] > 0
            and raw_25["rank_ic_mean"] is not None
            and raw_25["rank_ic_mean"] > 0
        ),
        "quintile_spread_both_slices": (
            raw_2324["q1_minus_q5_weekly_pct"] is not None
            and raw_2324["q1_minus_q5_weekly_pct"] > 0
            and raw_25["q1_minus_q5_weekly_pct"] is not None
            and raw_25["q1_minus_q5_weekly_pct"] > 0
        ),
        "coverage": (
            raw_23["coverage_pct"] is not None and raw_23["coverage_pct"] >= 80.0
        ),
        "single_year_concentration": share is not None and share <= 60.0,
        "reality_check": (
            adjusted_active_pvalue is not None and adjusted_active_pvalue <= 0.10
        ),
    }
    return {
        "checks": checks,
        "overall_pass": all(checks.values()),
        "delta_20bp_2023_plus": delta20,
        "delta_50bp_2023_plus": delta50,
        "adjusted_active_pvalue": adjusted_active_pvalue,
    }


def run() -> dict:
    ensure_dirs()
    raw, open_wide, close_wide = aligned_wides()
    raw.columns = raw.columns.astype(str)
    open_wide.columns = open_wide.columns.astype(str)
    close_wide.columns = close_wide.columns.astype(str)
    base_eligible = main_strategy_eligible(raw) & raw.notna()
    premium = _panel_wide("premium_em_pct", raw.index, raw.columns)
    stock_close = _stock_close_wide(raw.index, raw.columns)
    signals = build_recent_factor_signals(stock_close, close_wide, premium)
    eligible = {
        name: base_eligible & signal.notna() for name, signal in signals.items()
    }

    print("[recent-factor] baseline at 10/20/50bp...")
    baseline_runs = {
        cost: _run(raw, open_wide, close_wide, base_eligible, cost) for cost in COSTS
    }
    candidate_runs: dict[str, dict[float, BacktestResult]] = {}
    for name in FACTOR_NAMES:
        print(f"[recent-factor] {name} at 10/20/50bp...")
        candidate_runs[name] = {
            cost: _run(signals[name], open_wide, close_wide, eligible[name], cost)
            for cost in COSTS
        }

    cb_lowvol = close_wide.pct_change(fill_method=None).rolling(60, min_periods=30).std()
    controls = {
        "low_premium": premium,
        "cb_lowvol": cb_lowvol,
        "deep_value": deep_value_signal(raw.index, raw.columns),
    }
    print("[recent-factor] 20bp controls...")
    control_runs = {
        name: _run(
            score,
            open_wide,
            close_wide,
            base_eligible & score.notna(),
            20.0,
        )
        for name, score in controls.items()
    }

    windows = complete_signal_windows(close_wide.index, freq="W")
    print("[recent-factor] common-universe IC/quintile diagnostics...")
    common_rows = build_opportunity_rows(
        raw,
        open_wide,
        close_wide,
        base_eligible,
        windows,
        features=signals,
        n_hold=N_HOLD,
        buffer_mult=BUFFER,
        missing_exit_policy="prior_close_mark",
    )
    diagnostics: dict[str, dict] = {}
    ic_series: dict[str, pd.Series] = {}
    for name in FACTOR_NAMES:
        diagnostics[name] = {
            "years_2023_2024": _diagnostic(common_rows, name, START_2023, END_2024),
            "from_2023": _diagnostic(common_rows, name, START_2023),
            "from_2025": _diagnostic(common_rows, name, START_2025),
            "open_only_years_2023_2024": _diagnostic(
                common_rows[~common_rows["label_is_proxy"]],
                name, START_2023, END_2024,
            ),
            "open_only_from_2023": _diagnostic(
                common_rows[~common_rows["label_is_proxy"]], name, START_2023,
            ),
            "open_only_from_2025": _diagnostic(
                common_rows[~common_rows["label_is_proxy"]], name, START_2025,
            ),
            "proxy_quintiles_years_2023_2024": _proxy_quintile_audit(
                common_rows, name, START_2023, END_2024,
            ),
            "proxy_quintiles_from_2025": _proxy_quintile_audit(
                common_rows, name, START_2025,
            ),
        }
        ic_series[name] = _rank_ic_series(common_rows, name, START_2023)

    active_series = {
        name: _active_weekly(
            candidate_runs[name][20.0].nav, baseline_runs[20.0].nav,
        )
        for name in FACTOR_NAMES
    }
    active_frame = pd.DataFrame(active_series).sort_index()
    ic_frame = pd.DataFrame(ic_series).sort_index()
    active_reality = moving_block_max_mean_test(
        active_frame,
        block_size=BOOT_BLOCK,
        n_boot=BOOT_SAMPLES,
        seed=BOOT_SEED,
    )
    ic_reality = moving_block_max_mean_test(
        ic_frame,
        block_size=BOOT_BLOCK,
        n_boot=BOOT_SAMPLES,
        seed=BOOT_SEED,
    )

    print("[recent-factor] overlap and redundancy diagnostics...")
    main_sets = _selected_sets(raw, open_wide, close_wide, base_eligible, windows)
    deep_sets = _selected_sets(
        controls["deep_value"],
        open_wide,
        close_wide,
        base_eligible & controls["deep_value"].notna(),
        windows,
    )
    overlaps: dict[str, dict] = {}
    correlations: dict[str, dict] = {}
    for name in FACTOR_NAMES:
        factor_sets = _selected_sets(
            signals[name], open_wide, close_wide, eligible[name], windows,
        )
        overlaps[name] = {
            "vs_main_2023_plus": _mean_overlap(factor_sets, main_sets),
            "vs_deep_value_2023_plus": _mean_overlap(factor_sets, deep_sets),
        }
        correlations[name] = {
            "vs_main_2023_plus": _weekly_corr(
                candidate_runs[name][20.0].nav, baseline_runs[20.0].nav,
            ),
            "vs_cb_lowvol_2023_plus": _weekly_corr(
                candidate_runs[name][20.0].nav, control_runs["cb_lowvol"].nav,
            ),
            "vs_deep_value_2023_plus": _weekly_corr(
                candidate_runs[name][20.0].nav, control_runs["deep_value"].nav,
            ),
        }

    baseline_segments = {cost: _segments(run_) for cost, run_ in baseline_runs.items()}
    candidate_segments = {
        name: {cost: _segments(run_) for cost, run_ in runs.items()}
        for name, runs in candidate_runs.items()
    }
    concentrations = {
        name: _active_concentration(active_series[name]) for name in FACTOR_NAMES
    }
    gates = {
        name: _gate(
            baseline_segments,
            candidate_segments[name],
            diagnostics[name],
            concentrations[name],
            active_reality["adjusted_pvalue"].get(name),
        )
        for name in FACTOR_NAMES
    }
    classifications = {}
    for name in FACTOR_NAMES:
        if not gates[name]["overall_pass"]:
            classifications[name] = "rejected"
        elif (
            correlations[name]["vs_main_2023_plus"] is not None
            and correlations[name]["vs_main_2023_plus"] <= 0.80
            and overlaps[name]["vs_main_2023_plus"]["mean_pct"] is not None
            and overlaps[name]["vs_main_2023_plus"]["mean_pct"] <= 70.0
        ):
            classifications[name] = "independent_candidate"
        else:
            classifications[name] = "main_strategy_enhancement"

    result = {
        "run_date": dt.date.today().isoformat(),
        "frozen_protocol": "docs/recent_factor_mining_2026-07.md",
        "interpretation": "retrospective factor mining; not fresh out-of-sample evidence",
        "candidate_names": list(FACTOR_NAMES),
        "cost_model": {
            "tested_bps_per_side": [float(cost) for cost in COSTS],
            "convention": "single-side cost charged separately on every buy and sell",
            "charge_base": "absolute fair-price traded notional",
            "round_trip_bps_if_same_notional": [float(cost * 2.0) for cost in COSTS],
            "note": "research friction proxy; no separate slippage model in these runs",
        },
        "provenance": _research_provenance(close_wide.index.max()),
        "baseline": baseline_segments,
        "candidates": candidate_segments,
        "controls_20bp": {
            name: _segments(run_) for name, run_ in control_runs.items()
        },
        "diagnostics": diagnostics,
        "label_audit": {
            "years_2023_2024": _label_audit(common_rows, START_2023, END_2024),
            "from_2023": _label_audit(common_rows, START_2023),
            "from_2025": _label_audit(common_rows, START_2025),
        },
        "reality_check": {
            "active_weekly_return": active_reality,
            "weekly_rank_ic": ic_reality,
        },
        "correlations": correlations,
        "overlaps": overlaps,
        "active_year_concentration": concentrations,
        "gates": gates,
        "classification": classifications,
        "passed_candidates": [
            name for name in FACTOR_NAMES if gates[name]["overall_pass"]
        ],
        "open_source_methods": {
            "alphalens": "IC, quintile returns, rank persistence and turnover diagnostics",
            "qlib": "common signal/portfolio evaluation workflow and explicit factor registry",
            "arch": "Reality-Check-style shared moving-block multiple-testing correction",
            "note": "No third-party source code was copied and no new dependency was installed.",
        },
        "limitations": [
            "stock closes are unadjusted; returns above 22% are removed but smaller dividend jumps remain",
            "cheap_option_proxy is not implied volatility and omits contract terms and credit spread",
            "all recent windows were visible before this run, so results are retrospective",
            "missing scheduled exit opens in IC/quintile labels use a disclosed prior-close mark, not an assumed fill",
            "moving-block max-mean test is a conservative local implementation, not full SPA/MCS",
            "no dashboard or paper strategy is changed by this study",
        ],
    }
    _write(result)
    return result


def _metric_cell(metrics: dict) -> str:
    return (
        f"{metrics['cagr_pct']}% / {metrics['max_drawdown_pct']}% / "
        f"{metrics['sharpe']} / {metrics['annual_turnover_pct']}%"
    )


def _fmt(value, digits: int = 2) -> str:
    if value is None or not np.isfinite(value):
        return "-"
    return f"{float(value):.{digits}f}"


def _report(result: dict) -> str:
    passed = result["passed_candidates"]
    status = "有候选通过" if passed else "没有候选通过"
    lines = [
        "# 近年可转债因子挖掘报告",
        "",
        f"> 运行日期：{result['run_date']}。预注册结论：**{status}**。"
        "这是回溯研究，不是新样本外证据；仪表盘和纸面盘均未改变。",
        "",
        "## 正式引擎结果",
        "",
        "单元格依次为 CAGR / 最大回撤 / 夏普 / 年化换手。成本为单边20bp：每次买入和卖出分别计费。",
        "",
        "| 策略（20bp） | 全历史 | 截至2022 | 2023-2024 | 2023+ | 2025+ |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        f"| {LABELS['main']} | {_metric_cell(result['baseline'][20.0]['full'])} | "
        f"{_metric_cell(result['baseline'][20.0]['pre_2023'])} | "
        f"{_metric_cell(result['baseline'][20.0]['years_2023_2024'])} | "
        f"{_metric_cell(result['baseline'][20.0]['from_2023'])} | "
        f"{_metric_cell(result['baseline'][20.0]['from_2025'])} |",
    ]
    for name in FACTOR_NAMES:
        row = result["candidates"][name][20.0]
        lines.append(
            f"| {LABELS[name]} | {_metric_cell(row['full'])} | "
            f"{_metric_cell(row['pre_2023'])} | "
            f"{_metric_cell(row['years_2023_2024'])} | "
            f"{_metric_cell(row['from_2023'])} | {_metric_cell(row['from_2025'])} |"
        )

    lines.extend([
        "",
        "## 成本与主策略差异",
        "",
        "| 因子 | 单边成本 | 2023+ CAGR | 相对主策略 | 夏普差 | 回撤差 | 换手倍数 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for name in FACTOR_NAMES:
        for cost in COSTS:
            metrics = result["candidates"][name][cost]["from_2023"]
            delta = _delta(metrics, result["baseline"][cost]["from_2023"])
            lines.append(
                f"| {LABELS[name]} | {int(cost)}bp | {metrics['cagr_pct']}% | "
                f"{delta['cagr_pp']:+.2f}pp | {delta['sharpe']:+.2f} | "
                f"{delta['max_drawdown_pp']:+.2f}pp | "
                f"{_fmt(delta['annual_turnover_ratio'], 3)} |"
            )

    active_rc = result["reality_check"]["active_weekly_return"]
    ic_rc = result["reality_check"]["weekly_rank_ic"]
    lines.extend([
        "",
        "## 前瞻标签审计",
        "",
        "因子诊断优先使用计划退出日开盘；若该开盘不存在，只用退出日前最后有效收盘做账户盯市标记，"
        "不把它冒充成交。这样保留停牌/退市风险样本，并单独报告代理占比。",
        "",
        "| 切片 | 候选行 | 标签覆盖 | 前收标记 | 已选行 | 已选前收标记 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for key, label in (
        ("years_2023_2024", "2023-2024"),
        ("from_2023", "2023+"),
        ("from_2025", "2025+"),
    ):
        audit = result["label_audit"][key]
        lines.append(
            f"| {label} | {audit['rows']} | {_fmt(audit['label_coverage_pct'], 4)}% | "
            f"{audit['prior_close_mark_labels']} ({_fmt(audit['prior_close_mark_pct'], 4)}%) | "
            f"{audit['selected_rows']} | {audit['selected_prior_close_marks']} "
            f"({_fmt(audit['selected_prior_close_mark_pct'], 4)}%) |"
        )

    lines.extend([
        "",
        "## 因子诊断与多重检验",
        "",
        "Q1 是理论最优的低分组。Reality Check 为四候选共同的8周移动区块最大均值检验。"
        f"主动收益共用 {active_rc['n_obs']} 周，IC 共用 {ic_rc['n_obs']} 周；长假空周先删除再算跨假期收益。",
        "",
        "| 因子 | 23-24 IC | 23-24 Q1-Q5 | 2025+ IC | 2025+ Q1-Q5 | 23+仅开盘IC | 覆盖 | 排名自相关 | 主动收益校正p | IC校正p |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for name in FACTOR_NAMES:
        d1 = result["diagnostics"][name]["years_2023_2024"]
        d2 = result["diagnostics"][name]["from_2025"]
        d3 = result["diagnostics"][name]["from_2023"]
        d_open = result["diagnostics"][name]["open_only_from_2023"]
        lines.append(
            f"| {LABELS[name]} | {_fmt(d1['rank_ic_mean'], 4)} | "
            f"{_fmt(d1['q1_minus_q5_weekly_pct'], 4)}% | "
            f"{_fmt(d2['rank_ic_mean'], 4)} | "
            f"{_fmt(d2['q1_minus_q5_weekly_pct'], 4)}% | "
            f"{_fmt(d_open['rank_ic_mean'], 4)} | "
            f"{_fmt(d3['coverage_pct'])}% | {_fmt(d3['rank_autocorrelation'], 4)} | "
            f"{_fmt(active_rc['adjusted_pvalue'].get(name), 4)} | "
            f"{_fmt(ic_rc['adjusted_pvalue'].get(name), 4)} |"
        )

    lines.extend([
        "",
        "### 仅真实退出开盘敏感性",
        "",
        "主诊断保留停牌/退市风险并用前收盯市；下表删除所有代理标签，按正式闸门的相同切片重算。",
        "",
        "| 因子 | 23-24 IC 主/仅开盘 | 23-24 Q1-Q5 主/仅开盘 | 2025+ IC 主/仅开盘 | 2025+ Q1-Q5 主/仅开盘 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for name in FACTOR_NAMES:
        diag = result["diagnostics"][name]
        main_early = diag["years_2023_2024"]
        open_early = diag["open_only_years_2023_2024"]
        main_recent = diag["from_2025"]
        open_recent = diag["open_only_from_2025"]
        lines.append(
            f"| {LABELS[name]} | {_fmt(main_early['rank_ic_mean'], 4)} / "
            f"{_fmt(open_early['rank_ic_mean'], 4)} | "
            f"{_fmt(main_early['q1_minus_q5_weekly_pct'], 4)}% / "
            f"{_fmt(open_early['q1_minus_q5_weekly_pct'], 4)}% | "
            f"{_fmt(main_recent['rank_ic_mean'], 4)} / "
            f"{_fmt(open_recent['rank_ic_mean'], 4)} | "
            f"{_fmt(main_recent['q1_minus_q5_weekly_pct'], 4)}% / "
            f"{_fmt(open_recent['q1_minus_q5_weekly_pct'], 4)}% |"
        )

    lines.extend([
        "",
        "### 前收代理在因子五分位中的分布",
        "",
        "单元格为各分位中前收盯市标签占比；Q1 是理论最优组。",
        "",
        "| 因子/切片 | Q1 | Q2 | Q3 | Q4 | Q5 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ])
    for name in FACTOR_NAMES:
        for key, label in (
            ("proxy_quintiles_years_2023_2024", "23-24"),
            ("proxy_quintiles_from_2025", "2025+"),
        ):
            audit = result["diagnostics"][name][key]
            cells = " | ".join(
                f"{_fmt(audit.get(str(q), {}).get('proxy_pct'), 4)}%"
                for q in range(1, 6)
            )
            lines.append(f"| {LABELS[name]} {label} | {cells} |")

    lines.extend([
        "",
        "## 预注册闸门",
        "",
        "| 因子 | 通过项 | 失败项 | 分类 |",
        "| --- | ---: | --- | --- |",
    ])
    for name in FACTOR_NAMES:
        checks = result["gates"][name]["checks"]
        failed = [GATE_LABELS[key] for key, ok in checks.items() if not ok]
        lines.append(
            f"| {LABELS[name]} | {sum(checks.values())}/{len(checks)} | "
            f"{'；'.join(failed) if failed else '-'} | {result['classification'][name]} |"
        )

    lines.extend([
        "",
        "## 现有对照（20bp）",
        "",
        "| 对照 | 全历史 | 2023+ | 2025+ |",
        "| --- | ---: | ---: | ---: |",
    ])
    for name in ("low_premium", "cb_lowvol", "deep_value"):
        row = result["controls_20bp"][name]
        lines.append(
            f"| {LABELS[name]} | {_metric_cell(row['full'])} | "
            f"{_metric_cell(row['from_2023'])} | {_metric_cell(row['from_2025'])} |"
        )

    lines.extend([
        "",
        "## 相关性与持仓重叠（2023+）",
        "",
        "| 因子 | 与主策略周收益相关 | 与低波相关 | 与deep_value相关 | 与主策略持仓重叠 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for name in FACTOR_NAMES:
        corr = result["correlations"][name]
        overlap = result["overlaps"][name]["vs_main_2023_plus"]
        lines.append(
            f"| {LABELS[name]} | {_fmt(corr['vs_main_2023_plus'], 4)} | "
            f"{_fmt(corr['vs_cb_lowvol_2023_plus'], 4)} | "
            f"{_fmt(corr['vs_deep_value_2023_plus'], 4)} | "
            f"{_fmt(overlap['mean_pct'])}% |"
        )

    lines.extend(["", "## 结论", ""])
    if passed:
        names = "、".join(LABELS[name] for name in passed)
        lines.append(
            f"{names}通过了冻结闸门，但仍只能进入下一轮滚动和现实执行验证，"
            "本轮不接仪表盘、不改纸面盘。"
        )
    else:
        lines.append(
            "四个候选都没有同时通过收益、风险、成本、分段排序与多重检验闸门。"
            "这意味着本轮没有找到足以替代或增强主策略的可信 Alpha；局部好年份只作风格暴露记录。"
        )
    lines.extend([
        "",
        "开源方法吸收：Alphalens 的 IC/分层/排名稳定度、Qlib 的统一因子注册与信号-组合双评估、"
        "arch 的区块Bootstrap/Reality Check思想。没有复制第三方代码，也没有新增运行依赖。",
        "",
        "已知边界：正股不复权、便宜期权只是代理、近年样本已被看过、前收退出只是盯市代理、"
        "局部Reality Check不等于完整SPA。",
        "",
        "复现元数据：数据截止 " + result["provenance"]["data_cutoff"]
        + "；冻结章节 SHA-256 `" + result["provenance"]["protocol_frozen_sections_sha256"]
        + "`；实现 SHA-256 `" + result["provenance"]["implementation_sha256"] + "`。",
        "初次运行前协议虽已写入文件，但未提交或外部时间戳，因此哈希只用于复现，"
        "不作为事前冻结时间的密码学证明。后续实验必须先提交冻结协议再运行。",
    ])
    return "\n".join(lines) + "\n"


def _write(result: dict) -> None:
    stamp = result["run_date"]
    json_path = REPORTS_DIR / f"recent_factor_mining_{stamp}.json"
    md_path = REPORTS_DIR / f"recent_factor_mining_{stamp}.md"
    json_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=_json_default),
        encoding="utf-8",
    )
    md_path.write_text(_report(result), encoding="utf-8")
    print(f"[recent-factor] JSON: {json_path}")
    print(f"[recent-factor] report: {md_path}")


def _json_default(value):
    """Convert pandas/NumPy scalars without silently stringifying unknown types."""
    if isinstance(value, np.bool_):
        return bool(value)
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, (pd.Timestamp, dt.date)):
        return value.isoformat()
    raise TypeError(f"Object of type {type(value).__name__} is not JSON serializable")


if __name__ == "__main__":
    run()
