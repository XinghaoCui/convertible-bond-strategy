"""Run the frozen literature-led convertible-bond alpha scan.

Usage from the repository root::

    python -B -m src.backtest.run_external_alpha_scan

The script writes research artifacts only.  It never changes the dashboard,
paper account, or production strategy configuration.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json

import numpy as np
import pandas as pd

from src.backtest.factor_statistics import moving_block_max_mean_test
from src.backtest.loader import aligned_wides
from src.backtest.recent_attribution import build_opportunity_rows, complete_signal_windows
from src.backtest.run_recent_factor_mining import (
    BOOT_BLOCK,
    BOOT_SAMPLES,
    BOOT_SEED,
    COSTS,
    END_2024,
    FACTOR_NAMES as PRIOR_FACTOR_NAMES,
    GATE_LABELS,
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
    _panel_wide,
    _proxy_quintile_audit,
    _rank_ic_series,
    _run,
    _segments,
    _selected_sets,
    _weekly_corr,
)
from src.config import DATA_DIR, REPORTS_DIR, REPO_ROOT, ensure_dirs
from src.data.panel import load_all
from src.strategy.external_alpha import FACTOR_NAMES, build_external_alpha_signals
from src.strategy.filters import _stock_close_wide, main_strategy_eligible

LABELS = {
    "main": "双低主策略",
    "stock_cb_gap_10_premium_neutral": "正股拉动-转债滞后",
    "premium_volume_confirmation": "低溢价+成交活跃确认",
}


def _volume_wide(index: pd.Index, columns: pd.Index) -> pd.DataFrame:
    cb = load_all("cb")
    if cb.empty or "volume" not in cb.columns:
        raise FileNotFoundError("Convertible-bond daily volume is unavailable")
    cb["bond_code"] = cb["bond_code"].astype(str).str.zfill(6)
    volume = cb.pivot_table(index="date", columns="bond_code", values="volume")
    return volume.reindex(index=index, columns=columns)


def _research_provenance(data_end: pd.Timestamp) -> dict:
    protocol = REPO_ROOT / "docs" / "external_alpha_scan_2026-07.md"
    protocol_text = protocol.read_text(encoding="utf-8")
    frozen_text = protocol_text.split("## 7. 运行结果", 1)[0]
    implementation_files = [
        REPO_ROOT / "src" / "strategy" / "external_alpha.py",
        REPO_ROOT / "src" / "backtest" / "run_external_alpha_scan.py",
        REPO_ROOT / "src" / "backtest" / "run_recent_factor_mining.py",
        REPO_ROOT / "src" / "backtest" / "factor_statistics.py",
        REPO_ROOT / "src" / "backtest" / "recent_attribution.py",
        REPO_ROOT / "src" / "backtest" / "engine.py",
        REPO_ROOT / "src" / "backtest" / "runner.py",
        REPO_ROOT / "src" / "backtest" / "metrics.py",
        REPO_ROOT / "src" / "backtest" / "loader.py",
        REPO_ROOT / "src" / "strategy" / "filters.py",
        REPO_ROOT / "src" / "strategy" / "recent_factors.py",
    ]
    implementation = hashlib.sha256()
    for path in implementation_files:
        implementation.update(path.relative_to(REPO_ROOT).as_posix().encode("utf-8"))
        implementation.update(b"\0")
        implementation.update(path.read_bytes())
        implementation.update(b"\0")
    return {
        "protocol_path": str(protocol.relative_to(REPO_ROOT)).replace("\\", "/"),
        "protocol_frozen_sections_sha256": hashlib.sha256(
            frozen_text.encode("utf-8"),
        ).hexdigest(),
        "implementation_sha256": implementation.hexdigest(),
        "implementation_files": [
            str(path.relative_to(REPO_ROOT)).replace("\\", "/")
            for path in implementation_files
        ],
        "data_cutoff": str(pd.Timestamp(data_end).date()),
        "precommit_status": (
            "Formulas and gates were written before local results were viewed, "
            "but the protocol had no external timestamp or clean pre-run commit."
        ),
    }


def run() -> dict:
    ensure_dirs()
    raw, open_wide, close_wide = aligned_wides()
    raw.columns = raw.columns.astype(str)
    open_wide.columns = open_wide.columns.astype(str)
    close_wide.columns = close_wide.columns.astype(str)
    base_eligible = main_strategy_eligible(raw) & raw.notna()
    premium = _panel_wide("premium_pct", raw.index, raw.columns)
    stock_close = _stock_close_wide(raw.index, raw.columns)
    volume = _volume_wide(raw.index, raw.columns)
    signals = build_external_alpha_signals(
        stock_close,
        close_wide,
        premium,
        volume,
    )
    eligible = {
        name: base_eligible & score.notna() for name, score in signals.items()
    }

    print("[external-alpha] baseline at 10/20/50bp...")
    baseline_runs = {
        cost: _run(raw, open_wide, close_wide, base_eligible, cost) for cost in COSTS
    }
    candidate_runs = {}
    for name in FACTOR_NAMES:
        print(f"[external-alpha] {name} at 10/20/50bp...")
        candidate_runs[name] = {
            cost: _run(signals[name], open_wide, close_wide, eligible[name], cost)
            for cost in COSTS
        }

    print("[external-alpha] post-run audit control: low premium at 20bp...")
    low_premium_control = _run(
        premium,
        open_wide,
        close_wide,
        base_eligible & premium.notna(),
        20.0,
    )

    windows = complete_signal_windows(close_wide.index, freq="W")
    print("[external-alpha] common-universe diagnostics...")
    common_rows = build_opportunity_rows(
        raw,
        open_wide,
        close_wide,
        base_eligible,
        windows,
        features=signals,
        missing_exit_policy="prior_close_mark",
    )
    diagnostics = {}
    ic_series = {}
    for name in FACTOR_NAMES:
        diagnostics[name] = {
            "years_2023_2024": _diagnostic(common_rows, name, START_2023, END_2024),
            "from_2023": _diagnostic(common_rows, name, START_2023),
            "from_2025": _diagnostic(common_rows, name, START_2025),
            "open_only_years_2023_2024": _diagnostic(
                common_rows[~common_rows["label_is_proxy"]],
                name,
                START_2023,
                END_2024,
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
            baseline_runs[20.0].nav,
        )
        for name in FACTOR_NAMES
    }
    active_reality = moving_block_max_mean_test(
        pd.DataFrame(active_series).sort_index(),
        block_size=BOOT_BLOCK,
        n_boot=BOOT_SAMPLES,
        seed=BOOT_SEED + 4,
    )
    ic_reality = moving_block_max_mean_test(
        pd.DataFrame(ic_series).sort_index(),
        block_size=BOOT_BLOCK,
        n_boot=BOOT_SAMPLES,
        seed=BOOT_SEED + 4,
    )

    print("[external-alpha] overlap and gate checks...")
    main_sets = _selected_sets(raw, open_wide, close_wide, base_eligible, windows)
    overlaps = {}
    correlations = {}
    for name in FACTOR_NAMES:
        candidate_sets = _selected_sets(
            signals[name], open_wide, close_wide, eligible[name], windows,
        )
        overlaps[name] = _mean_overlap(candidate_sets, main_sets)
        correlations[name] = _weekly_corr(
            candidate_runs[name][20.0].nav,
            baseline_runs[20.0].nav,
        )

    baseline_segments = {
        cost: _segments(backtest) for cost, backtest in baseline_runs.items()
    }
    candidate_segments = {
        name: {cost: _segments(backtest) for cost, backtest in runs.items()}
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
    passed = [name for name in FACTOR_NAMES if gates[name]["overall_pass"]]
    result = {
        "run_date": dt.date.today().isoformat(),
        "frozen_protocol": "docs/external_alpha_scan_2026-07.md",
        "interpretation": "retrospective literature-led scan; not fresh OOS evidence",
        "candidate_names": list(FACTOR_NAMES),
        "prior_family_candidates_count": len(PRIOR_FACTOR_NAMES),
        "cost_model": {
            "tested_bps_per_side": [float(cost) for cost in COSTS],
            "convention": "single-side cost charged separately on every buy and sell",
        },
        "provenance": _research_provenance(close_wide.index.max()),
        "baseline": baseline_segments,
        "candidates": candidate_segments,
        "post_run_audit_controls_20bp": {
            "low_premium": _segments(low_premium_control),
            "note": (
                "Added after the first frozen-candidate run to determine whether "
                "the volume-confirmation result was merely low-premium exposure; "
                "not included in candidate selection or the Reality Check family."
            ),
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
        "correlations_vs_main_2023_plus": correlations,
        "overlap_vs_main_2023_plus": overlaps,
        "active_year_concentration": concentrations,
        "gates": gates,
        "passed_candidates": passed,
        "boundaries": [
            "recent periods were already observed and are not true out-of-sample tests",
            "volume acceleration is not order imbalance or float-adjusted turnover",
            "stock daily prices are unadjusted; a 22% return guard removes only obvious mechanics",
            "historical redemption cashflows and all clause probabilities are not modeled here",
            "dashboard, paper account, and production strategy remain unchanged",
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
        "# 外部研报 Alpha 本地复核",
        "",
        f"> 运行日期：{result['run_date']}；数据截止：{result['provenance']['data_cutoff']}。"
        f"冻结闸门结论：**{status}**。这是回溯验证，不是新的样本外证据；仪表盘、主策略和纸面盘均未改变。",
        "",
        "## 正式账户结果",
        "",
        "单元格依次为 CAGR / 最大回撤 / 夏普 / 年化换手，单边成本20bp。",
        "",
        "| 策略 | 全历史 | 截至2022 | 2023-2024 | 2023+ | 2025+ |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    baseline = result["baseline"][20.0]
    lines.append(
        f"| {LABELS['main']} | {_metric_cell(baseline['full'])} | "
        f"{_metric_cell(baseline['pre_2023'])} | "
        f"{_metric_cell(baseline['years_2023_2024'])} | "
        f"{_metric_cell(baseline['from_2023'])} | {_metric_cell(baseline['from_2025'])} |"
    )
    for name in FACTOR_NAMES:
        row = result["candidates"][name][20.0]
        lines.append(
            f"| {LABELS[name]} | {_metric_cell(row['full'])} | "
            f"{_metric_cell(row['pre_2023'])} | "
            f"{_metric_cell(row['years_2023_2024'])} | "
            f"{_metric_cell(row['from_2023'])} | {_metric_cell(row['from_2025'])} |"
        )

    low_premium = result["post_run_audit_controls_20bp"]["low_premium"]
    lines.extend([
        "",
        "## 低溢价归因审计",
        "",
        "首轮结果出来后追加纯低溢价对照，用来判断成交活跃确认是否提供独立信息。"
        "它不参与冻结候选、多重检验或通过判定。",
        "",
        "| 20bp策略 | 全历史 | 2023-2024 | 2023+ | 2025+ |",
        "| --- | ---: | ---: | ---: | ---: |",
        f"| 纯低溢价对照 | {_metric_cell(low_premium['full'])} | "
        f"{_metric_cell(low_premium['years_2023_2024'])} | "
        f"{_metric_cell(low_premium['from_2023'])} | {_metric_cell(low_premium['from_2025'])} |",
        f"| 低溢价+成交活跃确认 | "
        f"{_metric_cell(result['candidates']['premium_volume_confirmation'][20.0]['full'])} | "
        f"{_metric_cell(result['candidates']['premium_volume_confirmation'][20.0]['years_2023_2024'])} | "
        f"{_metric_cell(result['candidates']['premium_volume_confirmation'][20.0]['from_2023'])} | "
        f"{_metric_cell(result['candidates']['premium_volume_confirmation'][20.0]['from_2025'])} |",
    ])

    lines.extend([
        "",
        "## 成本、排序与兑现",
        "",
        "| 因子 | 成本 | 2023+ CAGR | 相对主策略 | 夏普差 | 回撤差 | 换手倍数 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for name in FACTOR_NAMES:
        for cost in COSTS:
            metrics = result["candidates"][name][cost]["from_2023"]
            delta = _delta(metrics, result["baseline"][cost]["from_2023"])
            lines.append(
                f"| {LABELS[name]} | {int(cost)}bp | {metrics['cagr_pct']}% | "
                f"{delta['cagr_pp']:+.2f}pp | {delta['sharpe']:+.2f} | "
                f"{delta['max_drawdown_pp']:+.2f}pp | {_fmt(delta['annual_turnover_ratio'], 3)} |"
            )

    active_rc = result["reality_check"]["active_weekly_return"]
    ic_rc = result["reality_check"]["weekly_rank_ic"]
    lines.extend([
        "",
        "| 因子 | 23-24 IC | 23-24 Q1-Q5 | 2025+ IC | 2025+ Q1-Q5 | 覆盖 | 与主策略相关 | 持仓重叠 | 主动收益校正p | IC校正p |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ])
    for name in FACTOR_NAMES:
        early = result["diagnostics"][name]["years_2023_2024"]
        recent = result["diagnostics"][name]["from_2025"]
        whole = result["diagnostics"][name]["from_2023"]
        lines.append(
            f"| {LABELS[name]} | {_fmt(early['rank_ic_mean'], 4)} | "
            f"{_fmt(early['q1_minus_q5_weekly_pct'], 4)}% | "
            f"{_fmt(recent['rank_ic_mean'], 4)} | "
            f"{_fmt(recent['q1_minus_q5_weekly_pct'], 4)}% | "
            f"{_fmt(whole['coverage_pct'])}% | "
            f"{_fmt(result['correlations_vs_main_2023_plus'][name], 4)} | "
            f"{_fmt(result['overlap_vs_main_2023_plus'][name]['mean_pct'])}% | "
            f"{_fmt(active_rc['adjusted_pvalue'].get(name), 4)} | "
            f"{_fmt(ic_rc['adjusted_pvalue'].get(name), 4)} |"
        )

    lines.extend([
        "",
        "## 冻结闸门",
        "",
        "| 因子 | 通过项 | 失败项 | 决定 |",
        "| --- | ---: | --- | --- |",
    ])
    for name in FACTOR_NAMES:
        checks = result["gates"][name]["checks"]
        failed = [
            GATE_LABELS[key].replace("四候选", "两候选")
            for key, ok in checks.items() if not ok
        ]
        decision = "保留为下一轮候选" if result["gates"][name]["overall_pass"] else "否决，不接策略"
        lines.append(
            f"| {LABELS[name]} | {sum(checks.values())}/{len(checks)} | "
            f"{'；'.join(failed) if failed else '-'} | {decision} |"
        )

    lines.extend(["", "## 结论", ""])
    if passed:
        names = "、".join(LABELS[name] for name in passed)
        lines.append(
            f"{names}通过冻结闸门，只进入滚动验证与现实执行观察；本轮仍不改正式策略。"
        )
    else:
        lines.append(
            "两个研报线索都没有穿过统一账户、成本、分段稳定性与多重检验的全部闸门。"
            "局部 IC 或局部年份好看，只能说明机制值得理解，不能称为当前可执行 Alpha。"
        )
    lines.extend([
        "",
        "下一批真正可能增加信息量的方向是完整定价残差、动态剩余余额、逐笔订单不平衡和条款事件时间线；"
        "这些方向先补逐时点数据，不用当前日线代理硬猜。",
        "",
        "复现元数据：冻结章节 SHA-256 `"
        + result["provenance"]["protocol_frozen_sections_sha256"]
        + "`；实现 SHA-256 `"
        + result["provenance"]["implementation_sha256"]
        + "`。公式虽在查看本地结果前写定，但没有外部时间戳或干净的运行前提交，哈希只用于复现。",
    ])
    return "\n".join(lines) + "\n"


def _write(result: dict) -> None:
    stamp = result["run_date"]
    json_path = REPORTS_DIR / f"external_alpha_scan_{stamp}.json"
    md_path = REPORTS_DIR / f"external_alpha_scan_{stamp}.md"
    json_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2, default=_json_default),
        encoding="utf-8",
    )
    md_path.write_text(_report(result), encoding="utf-8")
    print(f"[external-alpha] JSON: {json_path}")
    print(f"[external-alpha] report: {md_path}")


if __name__ == "__main__":
    run()
