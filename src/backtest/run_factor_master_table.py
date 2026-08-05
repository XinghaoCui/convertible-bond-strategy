"""Build the current unified factor master table.

Run from the repository root::

    python -B -m src.backtest.run_factor_master_table

The command writes research documents only. It never updates the dashboard,
main strategy configuration, or paper accounts. Dynamic balance is emitted as
WAIT_DATA and is not evaluated.
"""
from __future__ import annotations

import datetime as dt
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.backtest.calendar import rebalance_dates
from src.backtest.loader import aligned_wides
from src.backtest.metrics import anchored_nav_slice, compute_metrics
from src.backtest.portfolio import topn_target_builder
from src.backtest.recent_attribution import (
    build_opportunity_rows,
    complete_signal_windows,
)
from src.backtest.research_eligibility import observed_signal_day_mask
from src.backtest.run_factor_library_ic import (
    BUFFER,
    END_2024,
    FACTOR_META,
    N_HOLD,
    START_2023,
    START_2025,
    assert_research_inputs_unchanged,
    attach_factor,
    build_factor_signals,
    factor_diagnostic,
    file_manifest,
    research_input_manifest,
    source_tree_fingerprint,
    weekly_factor_statistics,
)
from src.backtest.runner import run_cb_backtest
from src.config import DATA_DIR, REPO_ROOT, REPORTS_DIR, ensure_dirs
from src.data.corporate_actions import FORMAL_EXIT_TYPES, load_history
from src.data.fetch_corporate_action_history import (
    EVENT_HISTORY_PATH,
    HISTORY_COVERAGE_PATH,
)
from src.strategy.filters import main_strategy_eligible

RUN_DATE = "2026-07-29"
COSTS_BPS = (10, 20, 50)
ARCHIVE_PATH = (
    REPO_ROOT / "docs" / "factor_library" / "03_因子原理全档案.md"
)
OUTPUT_MD = (
    REPO_ROOT / "docs" / "factor_library"
    / f"08_统一因子总表_{RUN_DATE}.md"
)
OUTPUT_CSV = (
    REPO_ROOT / "docs" / "factor_library"
    / f"factor_master_table_{RUN_DATE}.csv"
)
OUTPUT_JSON = REPORTS_DIR / f"factor_master_table_{RUN_DATE}.json"

PROTOCOL_PATHS = (
    REPO_ROOT / "docs" / "factor_library" / "01_研究协议_2026-07-27.md",
    REPO_ROOT / "docs" / "factor_library" / "02_微观结构与K线协议_2026-07-27.md",
    REPO_ROOT / "docs" / "factor_library" / "03_因子原理全档案.md",
    REPO_ROOT / "docs" / "factor_library" / "05_第二批收益与流动性协议_2026-07-27.md",
    REPO_ROOT / "docs" / "dynamic_balance_factor_prereg.md",
    REPO_ROOT / "docs" / "factor_experiment_registry.md",
)

_HEADER = re.compile(r"^###\s+\d+\.\s+(.+?)\s+`([^`]+)`\s*$")
_FIELD = re.compile(r"^-\s+(公式|原理|风险|状态)：\s*(.*)$")

HISTORICAL_CONCLUSIONS = {
    "double_low": "KEEP_CORE_MONITOR",
    "low_price": "DIAGNOSTIC_ONLY",
    "low_premium": "REGIME_COMPONENT_ONLY",
    "debt_floor_ratio": "COMPONENT_ONLY",
    "deep_value": "COMBINATION_CANDIDATE",
    "defensive_layer_score": "REJECTED_AS_STRATEGY",
    "downward_refined_score": "REJECTED_EVENT_PROXY",
    "cb_lowvol_60": "DEFENSIVE_COMPONENT",
    "cb_amplitude_20": "DEFENSIVE_CONTROL",
    "stock_minus_cb_amplitude_20": "REJECTED_ACCOUNT",
    "stock_price_to_high_60": "REJECTED_RECENT_STYLE",
    "cb_reversal_5": "REJECTED_BY_PREREG_GATE",
    "cb_amihud_120": "FREEZE_OBSERVE",
    "cb_dollar_volume_stability_60": "SECONDARY_CONTROL",
}

MIN_REPORTABLE_COVERAGE_PCT = 20.0
MIN_REPORTABLE_IC_WEEKS = 20
REQUIRED_TERMINAL_CATEGORIES = {
    "official_redemption",
    "maturity_redemption",
    "putback",
    "delisting",
    "default_recovery",
}
AVAILABLE_TERMINAL_CATEGORIES = {
    "official_redemption"
    if "OFFICIAL_REDEEM" in FORMAL_EXIT_TYPES else "",
    "maturity_redemption"
    if "OFFICIAL_MATURITY_REDEMPTION" in FORMAL_EXIT_TYPES else "",
} - {""}

PANEL_PRICE_FACTORS = {
    "double_low",
    "low_price",
    "low_premium",
    "zscore_double_low_cross_section",
    "weighted_double_low_k05",
    "weighted_double_low_k15",
    "weighted_double_low_k2",
    "weighted_double_low_k3",
    "weighted_double_low_k5",
    "double_low_smooth_5",
    "double_low_smooth_10",
    "double_low_smooth_20",
}
ISSUE_SIZE_FACTORS = {
    "issue_size",
    "size_tilt_20",
    "size_tilt_30",
    "size_tilt_50",
}
FLOOR_FACTORS = {
    "debt_floor_ratio",
    "deep_value",
    "defensive_layer_score",
    "downward_refined_score",
    "hard_value_residual",
    "parity_floor_zscore_126",
    "iv_realized_vol_gap_20",
    "bs_return_gamma",
}
CONVERSION_FACTORS = {
    "redeem_penalty_score",
    "aggressive_layer_score",
    "downward_conv_value",
    "downward_refined_score",
    "deep_value",
    "hard_value_residual",
    "parity_floor_zscore_126",
    "iv_realized_vol_gap_20",
    "bs_return_gamma",
}
CB_CLOSE_FACTORS = {
    "cb_reversal_20",
    "cb_momentum_60",
    "cb_lowvol_60",
    "cb_rsj_40",
    "cheap_option_proxy_40",
    "stock_cb_gap_10_premium_neutral",
    "premium_volume_confirmation",
    "stock_minus_cb_amplitude_20",
    "double_low_zscore_126",
    "premium_zscore_63",
    "parity_floor_zscore_126",
    "iv_realized_vol_gap_20",
    "bs_return_gamma",
    "cb_stock_corr_20",
    "cb_reversal_5",
    "cb_amihud_120",
    "cb_dollar_volume_stability_60",
}
CB_OHLC_FACTORS = {
    "cb_amplitude_20",
    "stock_minus_cb_amplitude_20",
    "cb_ideal_amplitude_20",
    "causal_kline_pattern_480_20_40",
}
CB_VOLUME_FACTORS = {
    "premium_volume_confirmation",
    "cb_amihud_120",
    "cb_dollar_volume_stability_60",
}
STOCK_CLOSE_FACTORS = {
    "stock_momentum_60",
    "stock_downside_vol_40",
    "stock_rsj_40",
    "cheap_option_proxy_40",
    "stock_cb_gap_10_premium_neutral",
    "stock_minus_cb_amplitude_20",
    "stock_price_to_high_60",
    "iv_realized_vol_gap_20",
    "bs_return_gamma",
    "cb_stock_corr_20",
    "stock_amihud_120",
}
STOCK_OHLC_FACTORS = {"stock_minus_cb_amplitude_20"}
STOCK_AMOUNT_FACTORS = {"stock_amihud_120"}
RATE_FACTORS = {"iv_realized_vol_gap_20", "bs_return_gamma"}
BENCHMARK_FACTORS = {"causal_kline_pattern_480_20_40"}
REVISION_FACTORS = {"downward_refined_score"}


def parse_factor_archive(path: Path = ARCHIVE_PATH) -> dict[str, dict[str, str]]:
    """Parse the deliberately structured factor archive without guessing fields."""
    records: dict[str, dict[str, str]] = {}
    current: dict[str, str] | None = None
    active_field: str | None = None
    for raw_line in Path(path).read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        header = _HEADER.match(line)
        if header:
            label, name = header.groups()
            current = {"name": name, "label": label}
            records[name] = current
            active_field = None
            continue
        if current is None:
            continue
        field = _FIELD.match(line)
        if field:
            key, value = field.groups()
            current[key] = value.strip()
            active_field = key
            continue
        if line.startswith("- ") or line.startswith("### ") or not line:
            active_field = None
            continue
        if active_field is not None:
            current[active_field] = (
                current.get(active_field, "") + " " + line
            ).strip()

    expected = set(FACTOR_META)
    found = set(records)
    if found != expected:
        raise ValueError(
            "factor archive/catalog mismatch: "
            f"archive_only={sorted(found - expected)}, "
            f"catalog_only={sorted(expected - found)}"
        )
    required = {"公式", "原理", "风险", "状态"}
    incomplete = {
        name: sorted(required - set(record))
        for name, record in records.items()
        if required - set(record)
    }
    if incomplete:
        raise ValueError(f"factor archive missing fields: {incomplete}")
    return records


def factor_data_requirements(name: str) -> str:
    """Return explicit coarse input groups for one reproducible factor."""
    groups = {
        "主面板价格/溢价率",
        "到期日",
        "正股收盘价（资格过滤）",
    }
    if name in ISSUE_SIZE_FACTORS:
        groups.add("发行规模快照")
    if name in FLOOR_FACTORS:
        groups.add("逐日债底")
    if name in CONVERSION_FACTORS:
        groups.add("逐日转股价值")
    if name in CB_CLOSE_FACTORS:
        groups.add("转债日收盘")
    if name in CB_OHLC_FACTORS:
        groups.add("转债日OHLC")
    if name in CB_VOLUME_FACTORS:
        groups.add("转债日成交量")
    if name in STOCK_CLOSE_FACTORS:
        groups.add("正股日收盘（未复权）")
    if name in STOCK_OHLC_FACTORS:
        groups.add("正股日OHLC（未复权）")
    if name in STOCK_AMOUNT_FACTORS:
        groups.add("正股日成交额")
    if name in RATE_FACTORS:
        groups.add("10年期国债收益率")
    if name in BENCHMARK_FACTORS:
        groups.add("中证转债指数")
    if name in REVISION_FACTORS:
        groups.add("逐时点下修记录")
    if name in PANEL_PRICE_FACTORS:
        groups.add("双低历史面板")
    return "；".join(sorted(groups))


def _verified_last_trade_dates() -> dict[str, pd.Timestamp]:
    path = DATA_DIR / "redemption" / "redemption_guard_latest.csv"
    if not path.exists():
        raise FileNotFoundError(f"missing verified redemption snapshot: {path}")
    raw = pd.read_csv(path, dtype={"bond_code": str})
    required = {"bond_code", "last_trade_date", "verification_state"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"redemption snapshot missing columns: {sorted(missing)}")
    dates = pd.to_datetime(raw["last_trade_date"], errors="coerce")
    official = raw["verification_state"].astype(str).eq("OFFICIAL") & dates.notna()
    return {
        str(code).zfill(6): pd.Timestamp(day).normalize()
        for code, day in zip(raw.loc[official, "bond_code"], dates[official])
    }


def account_terminal_data_gate(
    index: pd.DatetimeIndex,
) -> tuple[dict, pd.DataFrame | None, dict[str, pd.Timestamp] | None]:
    """Audit account terminal evidence before any performance is computed."""
    issues: list[str] = []
    events: pd.DataFrame | None = None
    last_trade_dates: dict[str, pd.Timestamp] | None = None
    try:
        events = load_history(
            require_complete=True,
            start=index.min(),
            through=index.max(),
        )
    except Exception as exc:  # a missing shared input blocks every account row
        issues.append(
            f"corporate_action_history:{type(exc).__name__}:{exc}"
        )
    try:
        last_trade_dates = _verified_last_trade_dates()
    except Exception as exc:
        issues.append(
            f"verified_last_trade_dates:{type(exc).__name__}:{exc}"
        )
    missing_categories = sorted(
        REQUIRED_TERMINAL_CATEGORIES - AVAILABLE_TERMINAL_CATEGORIES
    )
    if missing_categories:
        issues.append(
            "terminal_categories_not_fully_executable:"
            + ",".join(missing_categories)
        )
    return (
        {
            "status": "READY" if not issues else "BLOCKED_TERMINAL_DATA",
            "available_categories": sorted(AVAILABLE_TERMINAL_CATEGORIES),
            "required_categories": sorted(REQUIRED_TERMINAL_CATEGORIES),
            "issues": issues,
        },
        events,
        last_trade_dates,
    )


def factor_ic_data_status(ic: dict | None) -> dict:
    """Require minimum coverage and weekly observations in every frozen phase."""
    if ic is None:
        return {
            "status": "BLOCKED_IC",
            "issues": ["IC computation failed"],
        }
    issues: list[str] = []
    diagnostics = ic["diagnostics"]
    for phase in ("pre_2023", "years_2023_2024", "from_2025"):
        block = diagnostics[phase]
        coverage = block.get("coverage_pct")
        weeks = block.get("rank_ic_n")
        if coverage is None or float(coverage) < MIN_REPORTABLE_COVERAGE_PCT:
            issues.append(
                f"{phase}:coverage_below_{MIN_REPORTABLE_COVERAGE_PCT:g}"
            )
        if weeks is None or int(weeks) < MIN_REPORTABLE_IC_WEEKS:
            issues.append(
                f"{phase}:ic_weeks_below_{MIN_REPORTABLE_IC_WEEKS}"
            )
    return {
        "status": "READY" if not issues else "BLOCKED_DATA",
        "issues": issues,
    }


def opportunity_label_audit(base_rows: pd.DataFrame) -> dict:
    """Report complete next-open labels without manufacturing an exit value."""
    values = pd.to_numeric(
        base_rows.get("forward_return"), errors="coerce",
    ).replace([np.inf, -np.inf], np.nan)
    total = int(len(base_rows))
    complete = int(values.notna().sum())
    missing = total - complete
    return {
        "status": "READY" if missing == 0 else "DEGRADED_MISSING_EXIT_LABELS",
        "rows": total,
        "complete": complete,
        "missing": missing,
        "coverage_pct": (
            round(complete / total * 100.0, 6) if total else None
        ),
        "policy": "missing labels stay missing; no prior-close return proxy",
    }


def account_score_coverage(
    score: pd.DataFrame,
    eligible: pd.DataFrame,
) -> dict:
    """Require a full Top-N cross-section on every weekly signal date."""
    signal_dates = rebalance_dates(score.index, "W")
    values = score.reindex(signal_dates).apply(
        pd.to_numeric, errors="coerce",
    ).replace([np.inf, -np.inf], np.nan)
    mask = eligible.reindex(
        index=signal_dates,
        columns=values.columns,
    ).fillna(False).astype(bool)
    counts = values.where(mask).notna().sum(axis=1)
    insufficient = counts[counts < N_HOLD]
    return {
        "status": "READY" if insufficient.empty else "BLOCKED_FACTOR_COVERAGE",
        "minimum_required": N_HOLD,
        "minimum_available": int(counts.min()) if len(counts) else 0,
        "insufficient_signal_count": int(len(insufficient)),
        "first_insufficient_signal": (
            str(pd.Timestamp(insufficient.index[0]).date())
            if len(insufficient) else None
        ),
    }


def _corporate_action_manifest() -> dict:
    try:
        return file_manifest([
            EVENT_HISTORY_PATH,
            HISTORY_COVERAGE_PATH,
            DATA_DIR / "redemption" / "redemption_guard_latest.csv",
        ])
    except Exception as exc:
        return {
            "status": "BLOCKED",
            "error": f"{type(exc).__name__}:{exc}",
        }


def _master_fingerprint_bundle() -> dict:
    return {
        "source_tree_sha256": source_tree_fingerprint(),
        "input_data_manifest": research_input_manifest(),
        "corporate_action_manifest": _corporate_action_manifest(),
        "protocol_manifest": file_manifest(list(PROTOCOL_PATHS)),
    }


def _slice_metrics(
    nav: pd.Series,
    turnover: pd.Series,
    *,
    start: str | pd.Timestamp | None = None,
    end: str | pd.Timestamp | None = None,
) -> dict:
    sample = anchored_nav_slice(nav, start=start, end=end)
    sample_turnover = turnover.reindex(sample.index).fillna(0.0)
    return compute_metrics(sample, sample_turnover)


def account_segments(nav: pd.Series, turnover: pd.Series) -> dict[str, dict]:
    return {
        "full": _slice_metrics(nav, turnover),
        "development_2018_2022": _slice_metrics(
            nav,
            turnover,
            end="2022-12-30",
        ),
        "historical_validation_2023_2024": _slice_metrics(
            nav,
            turnover,
            start="2023-01-01",
            end="2024-12-31",
        ),
        "historical_holdout_2025_plus": _slice_metrics(
            nav,
            turnover,
            start="2025-01-01",
        ),
    }


def _terminal_audit(result) -> dict:
    issues = list(result.params.get("terminal_evidence_issues", []))
    unresolved = result.params.get("unresolved_terminal_positions", {})
    return {
        "status": result.params.get("terminal_evidence_status", "unknown"),
        "issues": issues,
        "issue_count": int(len(issues)),
        "unresolved_positions": unresolved,
    }


def _run_factor_accounts(
    raw: pd.DataFrame,
    open_wide: pd.DataFrame,
    close_wide: pd.DataFrame,
    eligible: pd.DataFrame,
    score: pd.DataFrame,
    corporate_actions: pd.DataFrame,
    last_trade_dates: dict[str, pd.Timestamp],
) -> dict:
    coverage = account_score_coverage(score, eligible)
    if coverage["status"] != "READY":
        return {
            "status": coverage["status"],
            "costs": {},
            "errors": [
                "factor_score_coverage:"
                f"{coverage['insufficient_signal_count']}_weekly_signals"
            ],
            "terminal_issues": [],
            "coverage_audit": coverage,
        }
    costs: dict[str, dict] = {}
    errors: list[str] = []
    for cost in COSTS_BPS:
        try:
            builder = topn_target_builder(
                score,
                eligible,
                n=N_HOLD,
                buffer_mult=BUFFER,
                coverage_floor=0.6,
            )
            result = run_cb_backtest(
                raw,
                open_wide,
                close_wide,
                n_hold=N_HOLD,
                freq="W",
                cost_bps=float(cost),
                eligible_wide=eligible,
                target_weight_builder=builder,
                freeze_targets=True,
                corporate_actions=corporate_actions,
                last_trade_date=last_trade_dates,
                terminal_value_policy="freeze",
                terminal_evidence_mode="degrade",
            )
            costs[f"{cost}bp"] = {
                "segments": account_segments(result.nav, result.turnover),
                "terminal_audit": _terminal_audit(result),
                "average_holdings": round(
                    float(result.holdings_count.mean()), 4,
                ),
                "maximum_holdings": int(result.holdings_count.max()),
            }
        except Exception as exc:  # one failed factor must remain in the ledger
            errors.append(f"{cost}bp:{type(exc).__name__}:{exc}")
    audit_status_issues = {
        f"{cost}:terminal_evidence_status:{result['terminal_audit']['status']}"
        for cost, result in costs.items()
        if result["terminal_audit"]["status"]
        != "verified_for_supplied_data"
    }
    terminal_issues = sorted({
        issue
        for result in costs.values()
        for issue in result["terminal_audit"]["issues"]
    } | audit_status_issues)
    if errors:
        status = "BLOCKED_BACKTEST"
    elif terminal_issues:
        status = "BLOCKED_TERMINAL"
    elif len(costs) != len(COSTS_BPS):
        status = "BLOCKED_BACKTEST"
    else:
        status = "TESTED"
    discarded_cost_results = 0
    if status != "TESTED":
        discarded_cost_results = len(costs)
        costs = {}
    return {
        "status": status,
        "costs": costs,
        "errors": errors,
        "terminal_issues": terminal_issues,
        "discarded_cost_results": discarded_cost_results,
        "coverage_audit": coverage,
    }


def _fallback_conclusion(prior_status: str) -> str:
    if "否决" in prior_status:
        return "REJECTED"
    if "历史" in prior_status:
        return "ARCHIVED"
    if "候选" in prior_status:
        return "RESEARCH_ONLY"
    return "NO_PROMOTION"


def current_conclusion(test_status: str, historical_conclusion: str) -> str:
    if test_status == "WAIT_DATA":
        return "尚未验证；禁止使用不完整数据"
    if test_status.startswith("BLOCKED"):
        return (
            f"{test_status}；本轮不发布账户层结论。"
            f"历史定位仅留档：{historical_conclusion}"
        )
    return (
        "本轮统一测试完成，但不自动晋级；"
        f"历史定位：{historical_conclusion}"
    )


def _compact_phase(diagnostics: dict, field: str, digits: int = 4) -> str:
    values = []
    for key in (
        "pre_2023",
        "years_2023_2024",
        "from_2025",
    ):
        value = diagnostics[key].get(field)
        values.append(
            "NA" if value is None or not np.isfinite(value)
            else f"{float(value):.{digits}f}"
        )
    return " / ".join(values)


def _backtest_summary(account: dict, cost: int) -> str:
    if account["status"] != "TESTED":
        reason = account["status"]
        terminal_issues = account.get("terminal_issues", [])
        if terminal_issues:
            reason += "(终值证据未通过)"
        return reason
    block = account["costs"][f"{cost}bp"]["segments"]
    full = block["full"]
    dev = block["development_2018_2022"]
    validation = block["historical_validation_2023_2024"]
    holdout = block["historical_holdout_2025_plus"]

    def show(values: dict, key: str) -> str:
        value = values.get(key)
        return (
            "NA"
            if value is None or not np.isfinite(value)
            else f"{float(value):.2f}"
        )

    return (
        f"全段 {show(full, 'cagr_pct')}%/"
        f"{show(full, 'max_drawdown_pct')}%/{show(full, 'sharpe')}；"
        f"开发S {show(dev, 'sharpe')}；"
        f"验证S {show(validation, 'sharpe')}；"
        f"留出S {show(holdout, 'sharpe')}"
    )


def _coverage_summary(diagnostics: dict) -> str:
    return _compact_phase(diagnostics, "coverage_pct", digits=2)


def _turnover_summary(account: dict) -> str:
    if account["status"] != "TESTED":
        return account["status"]
    value = account["costs"]["20bp"]["segments"]["full"].get(
        "annual_turnover_pct",
    )
    return "NA" if value is None else f"{float(value):.2f}%"


def _ic_payload(
    base_rows: pd.DataFrame,
    score: pd.DataFrame,
) -> dict:
    rows = attach_factor(base_rows, score)
    weekly = weekly_factor_statistics(rows)
    diagnostics = {
        "pre_2023": factor_diagnostic(
            rows,
            end=pd.Timestamp("2022-12-30"),
            weekly_stats=weekly,
        ),
        "years_2023_2024": factor_diagnostic(
            rows,
            START_2023,
            END_2024,
            weekly_stats=weekly,
        ),
        "from_2023": factor_diagnostic(
            rows,
            START_2023,
            weekly_stats=weekly,
        ),
        "from_2025": factor_diagnostic(
            rows,
            START_2025,
            weekly_stats=weekly,
        ),
    }
    return {"diagnostics": diagnostics}


def run() -> dict:
    ensure_dirs()
    start_fingerprints = _master_fingerprint_bundle()
    archive = parse_factor_archive()
    raw, open_wide, close_wide = aligned_wides()
    for frame in (raw, open_wide, close_wide):
        frame.columns = frame.columns.astype(str)
    eligible = main_strategy_eligible(raw) & observed_signal_day_mask(
        raw,
        close_wide,
    )
    signal_dates = rebalance_dates(close_wide.index, "W")
    signal_blocks: dict[str, str] = {}
    try:
        signals = build_factor_signals(
            raw,
            open_wide,
            close_wide,
            signal_dates,
            blocked_factors=signal_blocks,
        )
    except Exception as exc:
        shared_error = (
            f"shared_signal_build:{type(exc).__name__}:{exc}"
        )
        signal_blocks = {name: shared_error for name in FACTOR_META}
        signals = {
            name: pd.DataFrame(
                np.nan,
                index=raw.index,
                columns=raw.columns,
            )
            for name in FACTOR_META
        }
    if set(signals) != set(FACTOR_META):
        raise ValueError("factor signal/catalog mismatch")

    windows = complete_signal_windows(close_wide.index, freq="W")
    base_rows = build_opportunity_rows(
        raw,
        open_wide,
        close_wide,
        eligible,
        windows,
        n_hold=N_HOLD,
        buffer_mult=BUFFER,
        missing_exit_policy="drop",
    )
    label_audit = opportunity_label_audit(base_rows)
    account_gate, corporate_actions, last_trade_dates = (
        account_terminal_data_gate(raw.index)
    )

    factors: dict[str, dict] = {}
    from src.backtest.run_factor_library_ic import (
        factor_baseline_rank_correlation,
        ic_only_diagnostic,
        incremental_rank_ic_series,
        _segment_series,
    )

    for number, (name, meta) in enumerate(FACTOR_META.items(), start=1):
        print(f"[factor-master] {number:02d}/{len(FACTOR_META)} {name}")
        ic_error = None
        try:
            rows = attach_factor(base_rows, signals[name])
            ic = _ic_payload(base_rows, signals[name])
            incremental = incremental_rank_ic_series(rows)
            correlation = factor_baseline_rank_correlation(rows)
            incremental_2023 = ic_only_diagnostic(
                _segment_series(incremental, rows, START_2023, None),
            )["rank_ic_mean"]
            correlation_2023 = _segment_series(
                correlation,
                rows,
                START_2023,
                None,
            )
            correlation_value = (
                round(float(correlation_2023.mean()), 6)
                if len(correlation_2023) else None
            )
        except Exception as exc:
            ic_error = f"{type(exc).__name__}:{exc}"
            ic = None
            incremental_2023 = None
            correlation_value = None
        data_status = factor_ic_data_status(ic)
        historical_conclusion = HISTORICAL_CONCLUSIONS.get(
            name,
            _fallback_conclusion(meta[2]),
        )
        if name in signal_blocks:
            signal_status = (
                "BLOCKED_TERMINAL_LABEL"
                if "terminal" in signal_blocks[name].lower()
                else "BLOCKED_SIGNAL_BUILD"
            )
            account = {
                "status": signal_status,
                "costs": {},
                "errors": [signal_blocks[name]],
                "terminal_issues": [signal_blocks[name]],
            }
        elif data_status["status"] != "READY":
            account = {
                "status": data_status["status"],
                "costs": {},
                "errors": list(data_status["issues"]),
                "terminal_issues": [],
            }
        elif account_gate["status"] != "READY":
            account = {
                "status": account_gate["status"],
                "costs": {},
                "errors": list(account_gate["issues"]),
                "terminal_issues": list(account_gate["issues"]),
            }
        else:
            account = _run_factor_accounts(
                raw,
                open_wide,
                close_wide,
                eligible,
                signals[name],
                corporate_actions,
                last_trade_dates,
            )
        factors[name] = {
            "label": meta[0],
            "family": meta[1],
            "prior_status": meta[2],
            "formula": archive[name]["公式"],
            "principle": archive[name]["原理"],
            "required_data": factor_data_requirements(name),
            "sorting_direction": "score越小越优",
            "known_risk": archive[name]["风险"],
            "signal_build_block": signal_blocks.get(name),
            "ic_error": ic_error,
            "ic_data_status": data_status,
            "ic": ic,
            "incremental_ic_vs_double_low_2023_plus": incremental_2023,
            "rank_corr_with_double_low_2023_plus": correlation_value,
            "account": account,
            "test_status": account["status"],
            "historical_conclusion": historical_conclusion,
            "final_conclusion": current_conclusion(
                account["status"],
                historical_conclusion,
            ),
        }

    factors["balance_shock_20"] = {
        "label": "动态余额20日冲击",
        "family": "供给/转股",
        "prior_status": "WAIT_DATA",
        "formula": (
            "log(信号日最新已知余额 / "
            "20个交易日前最新已知余额)"
        ),
        "principle": (
            "余额收缩可能同时反映转股、供给减少和强赎临近；"
            "需逐时点公告版本才能避免未来函数。"
        ),
        "required_data": (
            "逐时点余额；首次公开时间；有效期；修订版本；"
            "公告ID；强赎状态"
        ),
        "sorting_direction": "数值越负越优（预注册，尚未验证）",
        "known_risk": (
            "旧历史余额覆盖和异常闸门未通过；可能只是强赎或"
            "正股动量代理。"
        ),
        "ic": None,
        "incremental_ic_vs_double_low_2023_plus": None,
        "rank_corr_with_double_low_2023_plus": None,
        "account": {"status": "WAIT_DATA", "costs": {}},
        "test_status": "WAIT_DATA",
        "historical_conclusion": "WAIT_DATA",
        "final_conclusion": "尚未验证；本轮禁止使用不完整余额数据",
    }

    end_fingerprints = _master_fingerprint_bundle()
    assert_research_inputs_unchanged(start_fingerprints, end_fingerprints)
    payload = {
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "data_cutoff": str(pd.Timestamp(raw.index.max()).date()),
        **start_fingerprints,
        "account_terminal_data_gate": account_gate,
        "protocol": {
            "candidate_filter": (
                "historically reproducible main-strategy core: known maturity "
                ">= 1 year and known stock close >= 2; missing maturity or "
                "stock close passes leniently; raw double-low score present"
            ),
            "frequency": "weekly",
            "signal": "last trading-day close",
            "ic_semantics": (
                "no Top20 target; signal-day base universe is fixed, then "
                "factor coverage and complete next-open labels are measured"
            ),
            "missing_label_boundary": (
                "missing next-open exits remain missing; IC is diagnostic on "
                "the observed-label subset and cannot by itself promote a factor"
            ),
            "account_target_semantics": "freeze signal-day Top20 list",
            "execution": "next trading-day open",
            "n_hold": N_HOLD,
            "buffer_mult": BUFFER,
            "cost_bps_one_way": list(COSTS_BPS),
            "development": "2018-2022",
            "historical_validation": "2023-2024",
            "historical_holdout": "2025+",
            "ic_missing_exit_policy": "drop; no exit-price proxy",
            "account_terminal_policy": (
                "global BLOCKED_TERMINAL_DATA until redemption, maturity, "
                "putback, delisting, and default recovery are all executable"
            ),
            "account_model": (
                "continuous target-weight research account; no lot, cash, "
                "capacity, or partial-fill simulation"
            ),
            "dynamic_balance": "WAIT_DATA; not evaluated",
            "no_window_direction_weight_scan": True,
        },
        "opportunity_rows": {
            "rows": int(len(base_rows)),
            "weeks": int(base_rows["signal_date"].nunique()),
            "complete_labels": int(base_rows["forward_return"].notna().sum()),
            "missing_labels": int(base_rows["forward_return"].isna().sum()),
            "label_audit": label_audit,
        },
        "factors": factors,
    }
    _write_outputs(payload)
    return payload


def _row_for_csv(name: str, factor: dict) -> dict:
    if factor["ic"] is None:
        diagnostics = None
    else:
        diagnostics = factor["ic"]["diagnostics"]
    missing_marker = factor.get("test_status", "BLOCKED_IC")
    row = {
        "factor_name": name,
        "factor_label": factor["label"],
        "factor_category": factor["family"],
        "principle_and_formula": (
            f"{factor['principle']} 公式：{factor['formula']}"
        ),
        "sorting_direction": factor["sorting_direction"],
        "required_data": factor["required_data"],
        "coverage_dev_val_holdout_pct": (
            missing_marker if diagnostics is None
            else _coverage_summary(diagnostics)
        ),
        "rank_ic_dev_val_holdout": (
            missing_marker if diagnostics is None
            else _compact_phase(diagnostics, "rank_ic_mean")
        ),
        "icir_dev_val_holdout": (
            missing_marker if diagnostics is None
            else _compact_phase(diagnostics, "rank_ic_ir")
        ),
        "q1_q5_dev_val_holdout_weekly_pct": (
            missing_marker if diagnostics is None
            else _compact_phase(
                diagnostics,
                "q1_minus_q5_weekly_pct",
            )
        ),
        "rank_corr_with_double_low_2023_plus": (
            factor["rank_corr_with_double_low_2023_plus"]
        ),
        "incremental_ic_after_double_low_2023_plus": (
            factor["incremental_ic_vs_double_low_2023_plus"]
        ),
        "annual_turnover_20bp_full": _turnover_summary(factor["account"]),
        "backtest_10bp": _backtest_summary(factor["account"], 10),
        "backtest_20bp": _backtest_summary(factor["account"], 20),
        "backtest_50bp": _backtest_summary(factor["account"], 50),
        "known_risk": factor["known_risk"],
        "test_status": factor["test_status"],
        "historical_conclusion": factor["historical_conclusion"],
        "final_conclusion": factor["final_conclusion"],
    }
    if factor["account"].get("errors"):
        row["error_detail"] = " | ".join(factor["account"]["errors"])
    else:
        row["error_detail"] = ""
    if factor["account"].get("terminal_issues"):
        row["terminal_issue_detail"] = " | ".join(
            factor["account"]["terminal_issues"],
        )
    else:
        row["terminal_issue_detail"] = ""
    return row


def json_safe(value):
    """Convert research payloads to strict RFC-compatible JSON values."""
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        numeric = float(value)
        return numeric if np.isfinite(numeric) else None
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (pd.Timestamp, dt.datetime, dt.date)):
        return value.isoformat()
    return value


def show_optional(value) -> str:
    if value is None:
        return "NA"
    if isinstance(value, (float, np.floating)) and not np.isfinite(value):
        return "NA"
    return str(value)


def _atomic_write_bundle(
    items: list[tuple[Path, str, str]],
) -> None:
    """Write each artifact completely before replacing the prior version."""
    pending: list[tuple[Path, Path]] = []
    try:
        for path, content, encoding in items:
            path.parent.mkdir(parents=True, exist_ok=True)
            temp = path.with_name(f".{path.name}.tmp")
            temp.write_text(content, encoding=encoding)
            pending.append((temp, path))
        for temp, path in pending:
            temp.replace(path)
    finally:
        for temp, _ in pending:
            temp.unlink(missing_ok=True)


def _write_outputs(payload: dict) -> None:
    rows = [
        _row_for_csv(name, factor)
        for name, factor in payload["factors"].items()
    ]
    table = pd.DataFrame(rows)
    csv_text = table.to_csv(index=False)
    json_text = json.dumps(
        json_safe(payload),
        ensure_ascii=False,
        indent=2,
        allow_nan=False,
    )

    counts = table["test_status"].value_counts().to_dict()
    lines = [
        "# 统一因子总表",
        "",
        f"> 生成日期：{RUN_DATE}；数据截止：{payload['data_cutoff']}。",
        "> 2023-2024 为历史验证，2025+ 为历史留出，均不是真正样本外。",
        "> 动态余额为 WAIT_DATA，本轮没有读取或使用不完整余额数据。",
        "",
        "## 统一口径",
        "",
        "```text",
        "资格过滤      历史可复现核心过滤；已知到期<1年或已知正股<2元才剔除",
        "缺失处理      到期日或正股价缺失从宽；另要求双低原始分存在",
        "IC            周频截面，无Top20名单；只对完整下一开盘标签计算",
        "账户          周频Top20、2倍缓冲、信号日冻结、下一交易日开盘",
        "成本          单边10/20/50bp",
        "阶段          2018-2022开发；2023-2024历史验证；2025+历史留出",
        "IC退出缺失    直接缺失，不使用旧收盘代理",
        "账户终值      回售、退市、违约未完整接线，三档账户结果统一BLOCKED",
        "账户性质      连续目标权重研究账户，不含整手、现金、容量和部分成交",
        "```",
        "",
        "这不是完整实时执行过滤：官方强赎守门只在实时链路可用；历史评级、逐时点强赎和",
        "成交额硬过滤并未完成，不能在历史表里写成已经实现。",
        "",
        "## 状态汇总",
        "",
    ]
    for status, count in sorted(counts.items()):
        lines.append(f"- `{status}`：{count} 项")
    lines.extend([
        "",
        "## 因子表",
        "",
        "三段数字顺序均为“开发 / 历史验证 / 历史留出”。回测单元格为",
        "“全段 CAGR/最大回撤/夏普；开发、验证、留出夏普”。",
        "",
        "| 因子 | 类别 | 覆盖率% | Rank IC | ICIR | Q1-Q5%/周 | 与双低相关 | 增量IC | 20bp换手 | 10bp | 20bp | 50bp | 测试状态 | 旧历史定位 | 本轮结论 |",
        "| --- | --- | --- | --- | --- | --- | ---: | ---: | --- | --- | --- | --- | --- | --- | --- |",
    ])
    for row in rows:
        label = f"{row['factor_label']} `{row['factor_name']}`"
        lines.append(
            f"| {label} | {row['factor_category']} | "
            f"{row['coverage_dev_val_holdout_pct']} | "
            f"{row['rank_ic_dev_val_holdout']} | "
            f"{row['icir_dev_val_holdout']} | "
            f"{row['q1_q5_dev_val_holdout_weekly_pct']} | "
            f"{show_optional(row['rank_corr_with_double_low_2023_plus'])} | "
            f"{show_optional(row['incremental_ic_after_double_low_2023_plus'])} | "
            f"{row['annual_turnover_20bp_full']} | "
            f"{row['backtest_10bp']} | {row['backtest_20bp']} | "
            f"{row['backtest_50bp']} | {row['test_status']} | "
            f"{row['historical_conclusion']} | {row['final_conclusion']} |"
        )
    lines.extend([
        "",
        "## 原理、公式和风险",
        "",
        "下面保留每个因子的研究定义。失败项不会删除。",
        "",
    ])
    for row in rows:
        lines.extend([
            f"### {row['factor_label']} `{row['factor_name']}`",
            "",
            f"- 原理与公式：{row['principle_and_formula']}",
            f"- 排序方向：{row['sorting_direction']}",
            f"- 所需数据：{row['required_data']}",
            f"- 已知风险：{row['known_risk']}",
            f"- 测试状态：`{row['test_status']}`",
            f"- 旧历史定位：{row['historical_conclusion']}",
            f"- 本轮结论：{row['final_conclusion']}",
            "",
        ])
        if row["error_detail"]:
            lines.append(f"- 错误详情：`{row['error_detail']}`")
            lines.append("")
        if row["terminal_issue_detail"]:
            lines.append(
                f"- 终值证据缺口：`{row['terminal_issue_detail']}`"
            )
            lines.append("")
    lines.extend([
        "## 诚实边界",
        "",
        "1. 本轮账户层被全局终值数据闸门阻断，没有任何10/20/50bp成绩可作为当前结果。",
        "2. 所有 `BLOCKED_*` 行均不在 CSV、Markdown 或 JSON 保留代理收益。",
        "3. 2023-2024、2025+ 已被查看，不能称真正样本外。",
        "4. 本轮不扫描窗口、方向或权重，不运行组合搜索或机器学习。",
        "5. 本轮不更新主策略、纸面账户或仪表盘。",
        "",
        "机器可读版本：`factor_master_table_2026-07-29.csv`；完整机器审计",
        "保存在本地 `reports/factor_master_table_2026-07-29.json`。",
        "",
    ])
    _atomic_write_bundle([
        (OUTPUT_CSV, csv_text, "utf-8-sig"),
        (OUTPUT_JSON, json_text, "utf-8"),
        (OUTPUT_MD, "\n".join(lines), "utf-8"),
    ])


if __name__ == "__main__":
    run()
