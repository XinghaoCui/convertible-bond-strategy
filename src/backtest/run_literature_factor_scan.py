"""Reproduce six pre-registered convertible-bond factors from public research.

Run from the repository root::

    python -B -m src.backtest.run_literature_factor_scan

The study writes a JSON result and a Markdown report.  It never changes the
dashboard, main strategy, or paper-trading configuration.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json

import numpy as np
import pandas as pd

from src.backtest.factor_statistics import moving_block_max_mean_test
from src.backtest.loader import aligned_wides
from src.backtest.recent_attribution import (
    build_opportunity_rows,
    complete_signal_windows,
)
from src.backtest.run_recent_factor_mining import (
    BOOT_SAMPLES,
    BUFFER,
    COSTS,
    END_2024,
    N_HOLD,
    START_2023,
    START_2025,
    _active_concentration,
    _active_weekly,
    _delta,
    _diagnostic,
    _gate,
    _json_default,
    _label_audit,
    _mean_overlap,
    _proxy_quintile_audit,
    _rank_ic_series,
    _run as _run_frozen_targets,
    _segments,
    _selected_sets,
    _weekly_corr,
)
from src.config import DATA_DIR, REPORTS_DIR, REPO_ROOT, ensure_dirs
from src.data.panel import load_all
from src.data.storage import load_latest_universe
from src.strategy.filters import main_strategy_eligible
from src.strategy.literature_ohlc_factors import (
    FACTOR_NAMES as OHLC_FACTOR_NAMES,
    build_literature_ohlc_signals,
)
from src.strategy.literature_timeseries_factors import (
    FACTOR_NAMES as TIMESERIES_FACTOR_NAMES,
    build_literature_timeseries_signals,
)
from src.strategy.signals import deep_value_signal

FACTOR_NAMES = OHLC_FACTOR_NAMES + TIMESERIES_FACTOR_NAMES
BOOT_SEED = 20_260_727
BOOT_BLOCKS = (4, 8, 13)

LABELS = {
    "stock_minus_cb_amplitude_20": "正股减转债振幅差（20日）",
    "cb_ideal_amplitude_20": "转债理想振幅（20日）",
    "stock_price_to_high_60": "正股 PriceToHigh（60日）",
    "double_low_zscore_126": "双低自身 ZScore（126日）",
    "premium_zscore_63": "溢价率自身 ZScore（63日）",
    "parity_floor_zscore_126": "平价/底价自身 ZScore（126日）",
}

GATE_LABELS = {
    "cagr_20bp_2023_plus": "20bp、2023+ CAGR 至少提高 1pp",
    "sharpe_20bp_2023_plus": "20bp、2023+ 夏普至少提高 0.10",
    "drawdown_20bp_2023_plus": "20bp、2023+ 回撤恶化不超过 1pp",
    "turnover_20bp_2023_plus": "20bp、2023+ 换手不超过主策略 110%",
    "cagr_50bp_2023_plus": "50bp、2023+ CAGR 不低于主策略",
    "recent_cagr_and_sharpe": "2025+ CAGR 与夏普均高于主策略",
    "ic_both_recent_slices": "2023-2024 与 2025+ Rank IC 均为正",
    "quintile_spread_both_slices": "两段 Q1-Q5 周收益差均为正",
    "coverage": "2023+ 因子覆盖率至少 80%",
    "single_year_concentration": "正主动收益单年集中度不超过 60%",
    "reality_check": "六候选主动收益校正 p 不高于 0.10",
}


def _run(
    score: pd.DataFrame,
    open_wide: pd.DataFrame,
    close_wide: pd.DataFrame,
    eligible: pd.DataFrame,
    cost: float,
):
    """Run literature candidates under the shared signal-date target freeze."""
    return _run_frozen_targets(score, open_wide, close_wide, eligible, cost)


def _normalise_code(series: pd.Series) -> pd.Series:
    return series.astype("string").str.extract(r"(\d+)", expand=False).str.zfill(6)


def _pivot_field(
    frame: pd.DataFrame,
    code_column: str,
    field: str,
    index: pd.Index,
) -> pd.DataFrame:
    required = {"date", code_column, field}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(f"Daily data missing columns: {sorted(missing)}")
    clean = frame.loc[:, ["date", code_column, field]].copy()
    clean["date"] = pd.to_datetime(clean["date"], errors="coerce")
    clean[code_column] = _normalise_code(clean[code_column])
    clean[field] = pd.to_numeric(clean[field], errors="coerce")
    clean = clean.dropna(subset=["date", code_column])
    clean = clean.sort_values(["date", code_column]).drop_duplicates(
        ["date", code_column],
        keep="last",
    )
    return clean.pivot(index="date", columns=code_column, values=field).reindex(
        index=index,
    )


def _map_stock_wide_to_bonds(
    stock_wide: pd.DataFrame,
    bond_to_stock: pd.Series,
    bond_columns: pd.Index,
) -> pd.DataFrame:
    """Duplicate stock columns where multiple bonds share one underlying."""
    mapping = bond_to_stock.reindex(bond_columns.astype(str))
    source_columns = pd.Index(mapping.astype("string"))
    mapped = stock_wide.reindex(columns=source_columns)
    mapped.columns = bond_columns
    missing_mapping = mapping.isna()
    if missing_mapping.any():
        mapped.loc[:, missing_mapping.to_numpy()] = np.nan
    return mapped


def _daily_ohlc_wides(
    index: pd.Index,
    columns: pd.Index,
) -> dict[str, pd.DataFrame]:
    cb = load_all("cb")
    stock = load_all("stock")
    if cb.empty or stock.empty:
        raise FileNotFoundError("CB or stock daily history is empty")

    universe = load_latest_universe().copy()
    universe["bond_code"] = _normalise_code(universe["bond_code"])
    universe["stock_code"] = _normalise_code(universe["stock_code"])
    mapping = (
        universe.dropna(subset=["bond_code"])
        .drop_duplicates("bond_code", keep="last")
        .set_index("bond_code")["stock_code"]
    )

    cb_wides = {
        f"cb_{field}": _pivot_field(cb, "bond_code", field, index).reindex(
            columns=columns,
        )
        for field in ("high", "low")
    }
    stock_by_code = {
        field: _pivot_field(stock, "stock_code", field, index)
        for field in ("high", "low", "close")
    }
    stock_wides = {
        f"stock_{field}": _map_stock_wide_to_bonds(
            wide,
            mapping,
            columns,
        )
        for field, wide in stock_by_code.items()
    }
    return {**cb_wides, **stock_wides}


def _panel_wides(
    fields: tuple[str, ...],
    index: pd.Index,
    columns: pd.Index,
) -> dict[str, pd.DataFrame]:
    panel = pd.read_csv(
        DATA_DIR / "daily" / "double_low_panel.csv",
        dtype={"bond_code": str},
        parse_dates=["date"],
    )
    missing = set(fields).difference(panel.columns)
    if missing:
        raise ValueError(f"Double-low panel missing fields: {sorted(missing)}")
    panel["bond_code"] = _normalise_code(panel["bond_code"])
    panel = panel.sort_values(["date", "bond_code"]).drop_duplicates(
        ["date", "bond_code"],
        keep="last",
    )
    return {
        field: panel.pivot(
            index="date",
            columns="bond_code",
            values=field,
        ).reindex(index=index, columns=columns)
        for field in fields
    }


def _research_provenance(data_end: pd.Timestamp) -> dict:
    protocols = [
        (
            REPO_ROOT / "docs" / "literature_ohlc_factor_scan_2026-07.md",
            "## 8. 运行结果",
        ),
        (
            REPO_ROOT / "docs" / "literature_timeseries_factor_scan_2026-07.md",
            "## 7. 运行结果",
        ),
    ]
    protocol_hashes = {}
    for path, marker in protocols:
        text = path.read_text(encoding="utf-8")
        frozen = text.split(marker, 1)[0]
        protocol_hashes[str(path.relative_to(REPO_ROOT)).replace("\\", "/")] = (
            hashlib.sha256(frozen.encode("utf-8")).hexdigest()
        )

    implementation_files = [
        REPO_ROOT / "src" / "strategy" / "literature_ohlc_factors.py",
        REPO_ROOT / "src" / "strategy" / "literature_timeseries_factors.py",
        REPO_ROOT / "src" / "backtest" / "run_literature_factor_scan.py",
        REPO_ROOT / "src" / "backtest" / "run_recent_factor_mining.py",
        REPO_ROOT / "src" / "backtest" / "recent_attribution.py",
        REPO_ROOT / "src" / "backtest" / "factor_statistics.py",
        REPO_ROOT / "src" / "backtest" / "runner.py",
        REPO_ROOT / "src" / "backtest" / "engine.py",
        REPO_ROOT / "src" / "strategy" / "filters.py",
    ]
    digest = hashlib.sha256()
    for path in implementation_files:
        digest.update(path.relative_to(REPO_ROOT).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(path.read_bytes())
        digest.update(b"\0")
    return {
        "protocol_frozen_sha256": protocol_hashes,
        "implementation_sha256": digest.hexdigest(),
        "implementation_files": [
            str(path.relative_to(REPO_ROOT)).replace("\\", "/")
            for path in implementation_files
        ],
        "data_cutoff": str(pd.Timestamp(data_end).date()),
        "freeze_note": (
            "Both protocols were committed before the first portfolio backtest "
            "for their respective candidate batch."
        ),
    }


def _coverage(
    signal: pd.DataFrame,
    base_eligible: pd.DataFrame,
    start: pd.Timestamp,
) -> dict:
    pool = base_eligible.loc[base_eligible.index >= start]
    observed = signal.reindex_like(pool).notna() & pool
    denominator = int(pool.sum().sum())
    numerator = int(observed.sum().sum())
    by_date = observed.sum(axis=1).where(pool.sum(axis=1).gt(0))
    pool_by_date = pool.sum(axis=1).where(pool.sum(axis=1).gt(0))
    daily = (by_date / pool_by_date * 100.0).dropna()
    return {
        "eligible_rows": denominator,
        "observed_rows": numerator,
        "row_coverage_pct": round(numerator / denominator * 100.0, 4)
        if denominator else None,
        "median_daily_coverage_pct": round(float(daily.median()), 4)
        if len(daily) else None,
        "minimum_daily_coverage_pct": round(float(daily.min()), 4)
        if len(daily) else None,
    }


def _reality_sensitivity(series: dict[str, pd.Series]) -> dict:
    frame = pd.DataFrame(series).sort_index()
    by_block = {
        str(block): moving_block_max_mean_test(
            frame,
            block_size=block,
            n_boot=BOOT_SAMPLES,
            seed=BOOT_SEED + block,
        )
        for block in BOOT_BLOCKS
    }
    worst = {}
    for name in frame.columns:
        values = [
            result["adjusted_pvalue"].get(name)
            for result in by_block.values()
        ]
        finite = [float(value) for value in values if value is not None]
        worst[name] = max(finite) if finite else None
    common = frame.dropna()
    return {
        "block_sizes_weeks": list(BOOT_BLOCKS),
        "by_block": by_block,
        "worst_adjusted_pvalue": worst,
        "sample_audit": {
            "individual_non_missing_weeks": {
                name: int(frame[name].notna().sum()) for name in frame.columns
            },
            "shared_complete_weeks": int(len(common)),
            "shared_start": (
                str(pd.Timestamp(common.index.min()).date()) if len(common) else None
            ),
            "shared_end": (
                str(pd.Timestamp(common.index.max()).date()) if len(common) else None
            ),
        },
    }


def run() -> dict:
    ensure_dirs()
    raw, open_wide, close_wide = aligned_wides()
    for frame in (raw, open_wide, close_wide):
        frame.columns = frame.columns.astype(str)
    base_eligible = main_strategy_eligible(raw) & raw.notna()

    print("[literature-factor] loading CB and stock OHLC...")
    ohlc = _daily_ohlc_wides(raw.index, raw.columns)
    panel = _panel_wides(
        ("premium_em_pct", "conv_value_em", "bond_floor"),
        raw.index,
        raw.columns,
    )
    signals = {
        **build_literature_ohlc_signals(
            ohlc["cb_high"],
            ohlc["cb_low"],
            close_wide,
            ohlc["stock_high"],
            ohlc["stock_low"],
            ohlc["stock_close"],
        ),
        **build_literature_timeseries_signals(
            raw,
            panel["premium_em_pct"],
            panel["conv_value_em"],
            panel["bond_floor"],
        ),
    }
    if tuple(signals) != FACTOR_NAMES:
        raise RuntimeError("Candidate registry order changed")
    eligible = {
        name: base_eligible & signal.notna() for name, signal in signals.items()
    }

    print("[literature-factor] baseline at 10/20/50bp...")
    baseline_runs = {
        cost: _run(raw, open_wide, close_wide, base_eligible, cost)
        for cost in COSTS
    }
    candidate_runs = {}
    paired_baseline_runs = {}
    for name in FACTOR_NAMES:
        print(f"[literature-factor] {name} at 10/20/50bp...")
        candidate_runs[name] = {
            cost: _run(
                signals[name],
                open_wide,
                close_wide,
                eligible[name],
                cost,
            )
            for cost in COSTS
        }
        print(f"[literature-factor] {name} paired-universe baseline at 20bp...")
        paired_baseline_runs[name] = _run(
            raw,
            open_wide,
            close_wide,
            eligible[name],
            20.0,
        )

    cb_lowvol = (
        close_wide.pct_change(fill_method=None)
        .rolling(60, min_periods=30)
        .std()
    )
    controls = {
        "cb_lowvol": cb_lowvol,
        "deep_value": deep_value_signal(raw.index, raw.columns),
    }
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

    print("[literature-factor] common-universe diagnostics...")
    windows = complete_signal_windows(close_wide.index, freq="W")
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
    diagnostics = {}
    ic_series = {}
    for name in FACTOR_NAMES:
        diagnostics[name] = {
            "years_2023_2024": _diagnostic(
                common_rows,
                name,
                START_2023,
                END_2024,
            ),
            "from_2023": _diagnostic(common_rows, name, START_2023),
            "from_2025": _diagnostic(common_rows, name, START_2025),
            "open_only_years_2023_2024": _diagnostic(
                common_rows[~common_rows["label_is_proxy"]],
                name,
                START_2023,
                END_2024,
            ),
            "open_only_from_2023": _diagnostic(
                common_rows[~common_rows["label_is_proxy"]],
                name,
                START_2023,
            ),
            "open_only_from_2025": _diagnostic(
                common_rows[~common_rows["label_is_proxy"]],
                name,
                START_2025,
            ),
            "proxy_quintiles_years_2023_2024": _proxy_quintile_audit(
                common_rows,
                name,
                START_2023,
                END_2024,
            ),
            "proxy_quintiles_from_2025": _proxy_quintile_audit(
                common_rows,
                name,
                START_2025,
            ),
        }
        ic_series[name] = _rank_ic_series(common_rows, name, START_2023)

    active_series = {
        name: _active_weekly(
            candidate_runs[name][20.0].nav,
            paired_baseline_runs[name].nav,
        )
        for name in FACTOR_NAMES
    }
    active_reality = _reality_sensitivity(active_series)
    ic_reality = _reality_sensitivity(ic_series)

    print("[literature-factor] overlap and redundancy diagnostics...")
    main_sets = _selected_sets(
        raw,
        open_wide,
        close_wide,
        base_eligible,
        windows,
    )
    deep_sets = _selected_sets(
        controls["deep_value"],
        open_wide,
        close_wide,
        base_eligible & controls["deep_value"].notna(),
        windows,
    )
    overlaps = {}
    correlations = {}
    for name in FACTOR_NAMES:
        candidate_sets = _selected_sets(
            signals[name],
            open_wide,
            close_wide,
            eligible[name],
            windows,
        )
        overlaps[name] = {
            "vs_main_2023_plus": _mean_overlap(candidate_sets, main_sets),
            "vs_deep_value_2023_plus": _mean_overlap(candidate_sets, deep_sets),
        }
        correlations[name] = {
            "vs_main_2023_plus": _weekly_corr(
                candidate_runs[name][20.0].nav,
                baseline_runs[20.0].nav,
            ),
            "vs_cb_lowvol_2023_plus": _weekly_corr(
                candidate_runs[name][20.0].nav,
                control_runs["cb_lowvol"].nav,
            ),
            "vs_deep_value_2023_plus": _weekly_corr(
                candidate_runs[name][20.0].nav,
                control_runs["deep_value"].nav,
            ),
        }

    baseline_segments = {
        cost: _segments(backtest)
        for cost, backtest in baseline_runs.items()
    }
    candidate_segments = {
        name: {
            cost: _segments(backtest)
            for cost, backtest in runs.items()
        }
        for name, runs in candidate_runs.items()
    }
    paired_baseline_segments = {
        name: _segments(backtest)
        for name, backtest in paired_baseline_runs.items()
    }
    concentrations = {
        name: _active_concentration(active_series[name])
        for name in FACTOR_NAMES
    }
    gates = {
        name: _gate(
            baseline_segments,
            candidate_segments[name],
            diagnostics[name],
            concentrations[name],
            active_reality["worst_adjusted_pvalue"].get(name),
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
        "interpretation": (
            "retrospective literature reproduction; not fresh out-of-sample evidence"
        ),
        "candidate_names": list(FACTOR_NAMES),
        "candidate_labels": LABELS,
        "cost_model": {
            "tested_bps_per_side": [float(cost) for cost in COSTS],
            "convention": "cost is charged separately on every buy and sell",
        },
        "provenance": _research_provenance(close_wide.index.max()),
        "coverage_from_2023": {
            name: _coverage(signal, base_eligible, START_2023)
            for name, signal in signals.items()
        },
        "baseline": baseline_segments,
        "paired_universe_baselines_20bp": paired_baseline_segments,
        "candidates": candidate_segments,
        "controls_20bp": {
            name: _segments(backtest)
            for name, backtest in control_runs.items()
        },
        "diagnostics": diagnostics,
        "label_audit": {
            "years_2023_2024": _label_audit(
                common_rows,
                START_2023,
                END_2024,
            ),
            "from_2023": _label_audit(common_rows, START_2023),
            "from_2025": _label_audit(common_rows, START_2025),
        },
        "reality_check": {
            "candidate_count": len(FACTOR_NAMES),
            "primary_endpoint": (
                "20bp weekly active return versus double-low run on the same "
                "factor-available universe"
            ),
            "economic_comparison": (
                "candidate portfolio versus the full-universe main strategy"
            ),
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
        "limitations": [
            "the historical interval was visible before this study",
            "all six candidates are one exploratory family; prior project scans "
            "make project-wide false-discovery risk larger than this local test",
            "stock OHLC is unadjusted and only jumps above 22% are suppressed",
            "latest bond-to-stock mapping is a static historical boundary",
            "panel valuation fields inherit reconstruction and source errors",
            "missing exit opens in diagnostics use a disclosed prior-close mark",
            "the local max-mean block test is conservative but is not full SPA/MCS",
            "the 2026-06-21 report has only about one month of post-publication data",
            "no dashboard, main strategy, or paper account is changed",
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
    lines = [
        "# 研报因子复现回测",
        "",
        f"> 运行日期：{result['run_date']}；数据截止："
        f"{result['provenance']['data_cutoff']}。这是回溯复现，不是新样本外证据；"
        "主策略、纸面盘和仪表盘均未修改。",
        "",
        "## 核心结果",
        "",
        "下表均为单边 20bp；单元格依次为 CAGR / 最大回撤 / 夏普 / 年化换手。",
        "",
        "| 策略 | 全历史 | 2023-2024 | 2023+ | 2025+ |",
        "| --- | ---: | ---: | ---: | ---: |",
        f"| 双低主策略 | {_metric_cell(result['baseline'][20.0]['full'])} | "
        f"{_metric_cell(result['baseline'][20.0]['years_2023_2024'])} | "
        f"{_metric_cell(result['baseline'][20.0]['from_2023'])} | "
        f"{_metric_cell(result['baseline'][20.0]['from_2025'])} |",
    ]
    for name in FACTOR_NAMES:
        row = result["candidates"][name][20.0]
        lines.append(
            f"| {LABELS[name]} | {_metric_cell(row['full'])} | "
            f"{_metric_cell(row['years_2023_2024'])} | "
            f"{_metric_cell(row['from_2023'])} | "
            f"{_metric_cell(row['from_2025'])} |"
        )

    lines.extend([
        "",
        "## 同池基准检查（20bp、2023+）",
        "",
        "候选因子缺失时会缩小可选池。下表把每个候选与使用完全相同可选池的双低"
        "基准配对；只有这组差异进入主动收益显著性检验。完整池主策略仍是实际替换"
        "效果的经济基准。",
        "",
        "| 因子 | 同池双低 CAGR/夏普 | 因子 CAGR/夏普 | 同池 CAGR差 | 同池夏普差 |",
        "| --- | ---: | ---: | ---: | ---: |",
    ])
    for name in FACTOR_NAMES:
        paired = result["paired_universe_baselines_20bp"][name]["from_2023"]
        candidate = result["candidates"][name][20.0]["from_2023"]
        delta = _delta(candidate, paired)
        lines.append(
            f"| {LABELS[name]} | {paired['cagr_pct']}% / {paired['sharpe']} | "
            f"{candidate['cagr_pct']}% / {candidate['sharpe']} | "
            f"{delta['cagr_pp']:+.2f}pp | {delta['sharpe']:+.2f} |"
        )

    lines.extend([
        "",
        "## 成本敏感性（2023+）",
        "",
        "| 因子 | 单边成本 | CAGR | 相对主策略 | 夏普差 | 回撤差 | 换手倍数 |",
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

    active_test = result["reality_check"]["active_weekly_return"]
    ic_test = result["reality_check"]["weekly_rank_ic"]
    lines.extend([
        "",
        "## 排序与多重检验",
        "",
        "Q1 是理论最优的低分组。六个候选一起做 4/8/13 周移动区块最大均值"
        "检验，表中采用三种设置里最不利的校正 p 值。IC 与五分位属于机制诊断，"
        "不是额外的独立显著性证明。",
        "",
        "| 因子 | 23-24 IC | 23-24 Q1-Q5 | 2025+ IC | 2025+ Q1-Q5 | "
        "覆盖率 | 主动收益校正p | IC校正p |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for name in FACTOR_NAMES:
        early = result["diagnostics"][name]["years_2023_2024"]
        recent = result["diagnostics"][name]["from_2025"]
        coverage = result["coverage_from_2023"][name]
        lines.append(
            f"| {LABELS[name]} | {_fmt(early['rank_ic_mean'], 4)} | "
            f"{_fmt(early['q1_minus_q5_weekly_pct'], 4)}% | "
            f"{_fmt(recent['rank_ic_mean'], 4)} | "
            f"{_fmt(recent['q1_minus_q5_weekly_pct'], 4)}% | "
            f"{_fmt(coverage['row_coverage_pct'])}% | "
            f"{_fmt(active_test['worst_adjusted_pvalue'].get(name), 4)} | "
            f"{_fmt(ic_test['worst_adjusted_pvalue'].get(name), 4)} |"
        )

    lines.extend([
        "",
        "## 冻结闸门",
        "",
        "| 因子 | 通过项 | 失败项 | 分类 |",
        "| --- | ---: | --- | --- |",
    ])
    for name in FACTOR_NAMES:
        checks = result["gates"][name]["checks"]
        failed = [GATE_LABELS[key] for key, ok in checks.items() if not ok]
        lines.append(
            f"| {LABELS[name]} | {sum(checks.values())}/{len(checks)} | "
            f"{'；'.join(failed) if failed else '-'} | "
            f"{result['classification'][name]} |"
        )

    lines.extend([
        "",
        "## 重复性诊断（2023+）",
        "",
        "| 因子 | 与主策略相关 | 与低波相关 | 与深度价值相关 | 主策略持仓重叠 |",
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

    passed = result["passed_candidates"]
    lines.extend(["", "## 结论", ""])
    if passed:
        labels = "、".join(LABELS[name] for name in passed)
        lines.append(
            f"{labels}通过了预先冻结的全部闸门，但仍只能进入滚动验证，"
            "不能直接接入主策略。"
        )
    else:
        lines.append(
            "六项候选均未同时通过收益、风险、成本、分段排序和多重检验闸门。"
            "这批研报因子在本项目现实口径下没有形成足以替换或增强主策略的可信证据。"
        )
    lines.extend([
        "",
        "统计解释：主统计终点只有“20bp、同池双低基准下的周主动收益”；CAGR、"
        "夏普、回撤、换手、IC 和五分位是经济意义与机制闸门，不能把“通过11项”"
        "解释成11份独立统计证据。整个项目此前已测试过其他候选，本轮局部校正不"
        "消除跨批次数据挖掘风险。",
        "",
        "已知边界：正股使用不复权 OHLC；债股映射是最新静态快照；历史估值字段"
        "继承重建误差；诊断中的缺失退出开盘只以明确标注的前收盘盯市，不冒充成交。",
        "",
        "复现哈希：实现 `" + result["provenance"]["implementation_sha256"] + "`。",
    ])
    return "\n".join(lines) + "\n"


def _write(result: dict) -> None:
    stamp = result["run_date"]
    json_path = REPORTS_DIR / f"literature_factor_scan_{stamp}.json"
    report_path = REPORTS_DIR / f"literature_factor_scan_{stamp}.md"
    json_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=_json_default),
        encoding="utf-8",
    )
    report_path.write_text(_report(result), encoding="utf-8")
    print(f"[literature-factor] JSON: {json_path}")
    print(f"[literature-factor] report: {report_path}")


if __name__ == "__main__":
    run()
