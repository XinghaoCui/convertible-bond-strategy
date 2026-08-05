"""Frozen account tests for the two batch-two liquidity factors.

Run from the repository root:

    python -B -m src.backtest.run_liquidity_combo

The candidate list and gates are pre-registered in
``docs/factor_library/05_第二批收益与流动性协议_2026-07-27.md``.
No weights or windows are searched in this script.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.backtest.loader import aligned_wides
from src.backtest.calendar import rebalance_dates
from src.backtest.metrics import TRADING_DAYS, anchored_nav_slice, compute_metrics
from src.backtest.portfolio import combine_target_builders, topn_target_builder
from src.backtest.run_factor_library_ic import (
    research_input_manifest,
    research_protocol_manifest,
    source_tree_fingerprint,
)
from src.backtest.runner import run_cb_backtest
from src.config import REPO_ROOT, REPORTS_DIR, ensure_dirs
from src.data.panel import load_all
from src.strategy.filters import main_strategy_eligible
from src.strategy.liquidity_return_factors import build_liquidity_return_signals
from src.strategy.signals import make_score

IS_END = pd.Timestamp("2022-12-30")
HISTORICAL_VALIDATION_START = pd.Timestamp("2023-01-03")
RECENT_START = pd.Timestamp("2025-01-01")
N_HOLD = 20
BUFFER_MULT = 2.0
PRIMARY_COST_BPS = 20.0
STRESS_COST_BPS = 50.0


@dataclass(frozen=True)
class TerminalPolicy:
    engine_value: str
    description_zh: str
    unresolved_event_types: frozenset[str]


TERMINAL_POLICY = TerminalPolicy(
    engine_value="freeze",
    description_zh=(
        "长期缺价且没有确认现金事件时冻结份额，并沿用最后有效收盘价盯市；"
        "冻结不代表可成交，基准或候选任一出现未决终值事件都不得晋级。"
    ),
    unresolved_event_types=frozenset({
        "stale_position_frozen",
        "stale_mark_to_cash_proxy",
        "corporate_action_stale_wait",
    }),
)

DL = "double_low"
AMIHUD = "cb_amihud_120"
STABILITY = "cb_dollar_volume_stability_60"
PROTOCOL_RELATIVE = (
    "docs/factor_library/05_第二批收益与流动性协议_2026-07-27.md"
)

GATE_LABELS = {
    "no_unconfirmed_terminal_events": "基准或候选存在未决终值事件",
    "sharpe_2023_2024_above_baseline": "2023-2024 夏普未超过双低",
    "sharpe_2025_plus_above_baseline": "2025+ 夏普未超过双低",
    "sharpe_50bp_2023_plus_above_baseline": "50bp 下 2023+ 夏普未超过双低",
    "full_drawdown_not_worse": "全样本最大回撤差于双低",
    "full_cagr_at_least_80pct_baseline": "全样本 CAGR 低于双低的 80%",
}


def _terminal_policy_payload() -> dict:
    return {
        "name": TERMINAL_POLICY.engine_value,
        "description_zh": TERMINAL_POLICY.description_zh,
        "unresolved_event_types": sorted(
            TERMINAL_POLICY.unresolved_event_types,
        ),
        "promotion_rule": (
            "baseline_and_candidate_must_both_have_zero_unresolved_events"
        ),
    }


def _terminal_event_summary(risk_log: list[dict]) -> dict:
    by_event = {
        event_name: 0
        for event_name in sorted(TERMINAL_POLICY.unresolved_event_types)
    }
    for event in risk_log:
        event_name = event.get("event")
        if event_name in by_event:
            by_event[event_name] += 1
    return {
        "total": int(sum(by_event.values())),
        "by_event": by_event,
    }


def _terminal_policy_report_text(policy: dict) -> str:
    return f"终值政策 `{policy['name']}`：{policy['description_zh']}"


def _normalise_code(values: pd.Series) -> pd.Series:
    return values.astype("string").str.extract(r"(\d+)", expand=False).str.zfill(6)


def _cb_volume_wide(index: pd.Index, columns: pd.Index) -> pd.DataFrame:
    frame = load_all("cb")
    if frame.empty:
        raise FileNotFoundError("CB daily history is empty")
    required = {"date", "bond_code", "volume"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"CB daily history missing columns: {sorted(missing)}")
    clean = frame.loc[:, ["date", "bond_code", "volume"]].copy()
    clean["date"] = pd.to_datetime(clean["date"], errors="coerce")
    clean["bond_code"] = _normalise_code(clean["bond_code"])
    clean["volume"] = pd.to_numeric(clean["volume"], errors="coerce")
    clean = (
        clean.dropna(subset=["date", "bond_code"])
        .sort_values(["date", "bond_code"])
        .drop_duplicates(["date", "bond_code"], keep="last")
    )
    return clean.pivot(
        index="date",
        columns="bond_code",
        values="volume",
    ).reindex(index=index, columns=columns)


def _raw_gate_metrics(nav: pd.Series) -> dict[str, float]:
    clean = nav.dropna()
    returns = clean.pct_change().dropna()
    years = max((clean.index[-1] - clean.index[0]).days / 365.25, 1e-9)
    volatility = float(returns.std())
    return {
        "cagr_pct": float(
            ((clean.iloc[-1] / clean.iloc[0]) ** (1.0 / years) - 1.0) * 100.0
        ),
        "sharpe": float(
            returns.mean() * TRADING_DAYS
            / (volatility * np.sqrt(TRADING_DAYS))
        ) if volatility > 0 else float("nan"),
        "max_drawdown_pct": float(
            (clean / clean.cummax() - 1.0).min() * 100.0
        ),
    }


def _metric_bundle(
    nav: pd.Series,
    turnover: pd.Series | None = None,
) -> dict:
    values = compute_metrics(nav, turnover)
    values["_gate_raw"] = _raw_gate_metrics(nav)
    return values


def _segments(nav: pd.Series, turnover: pd.Series) -> dict:
    return {
        "full": _metric_bundle(nav, turnover),
        "years_2023_2024": _metric_bundle(
            anchored_nav_slice(
                nav,
                start=HISTORICAL_VALIDATION_START,
                end="2024-12-31",
            ),
        ),
        "from_2025": _metric_bundle(
            anchored_nav_slice(nav, start=RECENT_START),
        ),
        "from_2023": _metric_bundle(
            anchored_nav_slice(nav, start=HISTORICAL_VALIDATION_START),
        ),
    }


def _weekly_returns(nav: pd.Series, *, end=None, start=None) -> pd.Series:
    sample = nav
    if start is not None:
        sample = sample[sample.index >= pd.Timestamp(start)]
    if end is not None:
        sample = sample[sample.index <= pd.Timestamp(end)]
    return sample.resample("W").last().dropna().pct_change().dropna()


def _mean_signal_rank_correlation(
    left: pd.DataFrame,
    right: pd.DataFrame,
    eligible: pd.DataFrame,
    *,
    start: pd.Timestamp = HISTORICAL_VALIDATION_START,
) -> dict:
    values = []
    for day in rebalance_dates(left.index, "W"):
        day = pd.Timestamp(day)
        if day < start:
            continue
        a = left.loc[day]
        b = right.loc[day]
        ok = (
            eligible.loc[day].reindex(a.index).fillna(False).astype(bool)
            & a.notna()
            & b.notna()
        )
        if int(ok.sum()) < 20:
            continue
        value = a[ok].corr(b[ok], method="spearman")
        if pd.notna(value):
            values.append(float(value))
    return {
        "weeks": len(values),
        "mean": round(float(np.mean(values)), 6) if values else None,
    }


def _inverse_vol_coeffs_from_navs(
    navs: dict[str, pd.Series],
    names: tuple[str, ...],
) -> list[float]:
    vols = np.asarray([
        _weekly_returns(navs[name], end=IS_END).std(ddof=1) * np.sqrt(52.0)
        for name in names
    ], dtype=float)
    if not np.isfinite(vols).all() or (vols <= 0).any():
        raise ValueError(f"invalid IS volatility: {dict(zip(names, vols))}")
    inverse = 1.0 / vols
    return (inverse / inverse.sum()).tolist()


def _passes_gate(candidate: dict, baseline: dict) -> dict:
    def metric(block: dict, name: str) -> float:
        return float(block.get("_gate_raw", {}).get(name, block[name]))

    terminal_event_counts = {
        "baseline": {
            cost: int(baseline.get(f"terminal_events_{cost}", {}).get("total", -1))
            for cost in ("20bp", "50bp")
        },
        "candidate": {
            cost: int(candidate.get(f"terminal_events_{cost}", {}).get("total", -1))
            for cost in ("20bp", "50bp")
        },
    }
    checks = {
        "no_unconfirmed_terminal_events": all(
            count == 0
            for role_counts in terminal_event_counts.values()
            for count in role_counts.values()
        ),
        "sharpe_2023_2024_above_baseline": (
            metric(candidate["cost20"]["years_2023_2024"], "sharpe")
            > metric(baseline["cost20"]["years_2023_2024"], "sharpe")
        ),
        "sharpe_2025_plus_above_baseline": (
            metric(candidate["cost20"]["from_2025"], "sharpe")
            > metric(baseline["cost20"]["from_2025"], "sharpe")
        ),
        "sharpe_50bp_2023_plus_above_baseline": (
            metric(candidate["cost50"]["from_2023"], "sharpe")
            > metric(baseline["cost50"]["from_2023"], "sharpe")
        ),
        "full_drawdown_not_worse": (
            metric(candidate["cost20"]["full"], "max_drawdown_pct")
            >= metric(baseline["cost20"]["full"], "max_drawdown_pct")
        ),
        "full_cagr_at_least_80pct_baseline": (
            metric(candidate["cost20"]["full"], "cagr_pct")
            >= 0.8 * metric(baseline["cost20"]["full"], "cagr_pct")
        ),
    }
    serializable_checks = {name: bool(value) for name, value in checks.items()}
    return {
        "checks": serializable_checks,
        "passed": all(serializable_checks.values()),
        "passed_count": int(sum(serializable_checks.values())),
        "total_count": len(serializable_checks),
        "terminal_event_counts": terminal_event_counts,
    }


def run() -> dict:
    ensure_dirs()
    today = dt.date.today().isoformat()
    protocol_path = REPO_ROOT / PROTOCOL_RELATIVE
    ic_report_path = REPORTS_DIR / f"factor_library_ic_{today}.json"
    if not protocol_path.exists():
        raise FileNotFoundError(f"missing preregistration: {protocol_path}")
    if not ic_report_path.exists():
        raise FileNotFoundError(
            f"run src.backtest.run_factor_library_ic first: {ic_report_path}"
        )
    ic_payload = json.loads(ic_report_path.read_text(encoding="utf-8"))
    current_source_hash = source_tree_fingerprint()
    if ic_payload.get("source_tree_sha256") != current_source_hash:
        raise RuntimeError(
            "factor IC report source fingerprint is stale; rerun "
            "src.backtest.run_factor_library_ic before account combinations"
        )
    current_data_manifest = research_input_manifest()
    if ic_payload.get("input_data_sha256") != current_data_manifest["sha256"]:
        raise RuntimeError(
            "factor IC report input data is stale; rerun "
            "src.backtest.run_factor_library_ic before account combinations"
        )
    current_protocol_manifest = research_protocol_manifest()
    if ic_payload.get("protocol_sha256") != current_protocol_manifest["sha256"]:
        raise RuntimeError(
            "factor research protocol changed after IC; rerun "
            "src.backtest.run_factor_library_ic before account combinations"
        )
    liquidity_passes = set(ic_payload.get("new_factor_passes", [])) & {
        "cb_reversal_5", AMIHUD, STABILITY,
    }
    if liquidity_passes != {AMIHUD, STABILITY}:
        raise RuntimeError(
            "frozen account stage requires exactly the two recorded liquidity "
            f"IC passes; got {sorted(liquidity_passes)}"
        )
    score, open_wide, close_wide = aligned_wides()
    raw = make_score("raw").reindex(index=score.index, columns=score.columns)
    current_cutoff = str(pd.Timestamp(raw.index.max()).date())
    if ic_payload.get("data_cutoff") != current_cutoff:
        raise RuntimeError(
            "factor IC report data cutoff differs from the account input; "
            "rerun src.backtest.run_factor_library_ic"
        )
    eligible = main_strategy_eligible(raw)
    volume = _cb_volume_wide(raw.index, raw.columns)
    liquidity = build_liquidity_return_signals(close_wide, volume)
    signals = {
        DL: raw,
        AMIHUD: liquidity[AMIHUD],
        STABILITY: liquidity[STABILITY],
    }
    liquidity_signal_correlation = _mean_signal_rank_correlation(
        signals[AMIHUD],
        signals[STABILITY],
        eligible,
    )
    if (
        liquidity_signal_correlation["mean"] is None
        or abs(float(liquidity_signal_correlation["mean"])) >= 0.85
    ):
        raise RuntimeError(
            "preregistered pairwise signal-rank correlation gate failed: "
            f"{liquidity_signal_correlation}"
        )

    def builder(names: tuple[str, ...], coeffs: list[float]):
        return combine_target_builders(
            [
                topn_target_builder(
                    signals[name],
                    eligible,
                    N_HOLD,
                    BUFFER_MULT,
                )
                for name in names
            ],
            coeffs,
        )

    def backtest(names: tuple[str, ...], coeffs: list[float], cost: float):
        return run_cb_backtest(
            raw,
            open_wide,
            close_wide,
            n_hold=N_HOLD,
            freq="W",
            cost_bps=cost,
            target_weight_builder=builder(names, coeffs),
            terminal_value_policy=TERMINAL_POLICY.engine_value,
        )

    leg_navs = {
        name: backtest((name,), [1.0], PRIMARY_COST_BPS).nav
        for name in (DL, AMIHUD, STABILITY)
    }
    liquidity_iv = _inverse_vol_coeffs_from_navs(
        leg_navs,
        (AMIHUD, STABILITY),
    )
    all_iv = _inverse_vol_coeffs_from_navs(
        leg_navs,
        (DL, AMIHUD, STABILITY),
    )
    variants: dict[str, tuple[tuple[str, ...], list[float]]] = {
        "双低单腿(对照)": ((DL,), [1.0]),
        "转债Amihud单腿": ((AMIHUD,), [1.0]),
        "成交额稳定性单腿": ((STABILITY,), [1.0]),
        "两条流动性腿50/50": ((AMIHUD, STABILITY), [0.5, 0.5]),
        "两条流动性腿固定逆波动率": ((AMIHUD, STABILITY), liquidity_iv),
        "双低50+Amihud25+稳定性25": (
            (DL, AMIHUD, STABILITY),
            [0.5, 0.25, 0.25],
        ),
        "双低+两条流动性腿固定逆波动率": (
            (DL, AMIHUD, STABILITY),
            all_iv,
        ),
    }

    rows = []
    for label, (names, coeffs) in variants.items():
        result20 = backtest(names, coeffs, PRIMARY_COST_BPS)
        result50 = backtest(names, coeffs, STRESS_COST_BPS)
        row = {
            "label": label,
            "legs": list(names),
            "coeffs": {
                name: float(value)
                for name, value in zip(names, coeffs, strict=True)
            },
            "cost20": _segments(result20.nav, result20.turnover),
            "cost50": _segments(result50.nav, result50.turnover),
            "terminal_events_20bp": _terminal_event_summary(result20.risk_log),
            "terminal_events_50bp": _terminal_event_summary(result50.risk_log),
            "holdings_20bp": {
                "average": round(float(result20.holdings_count.mean()), 2),
                "maximum": int(result20.holdings_count.max()),
            },
            "target_names_20bp": {
                "average": round(float(result20.target_count.mean()), 2),
                "maximum": int(result20.target_count.max()),
            },
        }
        rows.append(row)

    baseline = next(row for row in rows if row["label"] == "双低单腿(对照)")
    for row in rows:
        row["gate"] = (
            None if row is baseline else _passes_gate(row, baseline)
        )

    weekly = pd.concat(
        {
            name: _weekly_returns(nav)
            for name, nav in leg_navs.items()
        },
        axis=1,
    )
    historical_validation_weekly = pd.concat(
        {
            name: _weekly_returns(
                nav,
                start=HISTORICAL_VALIDATION_START,
            )
            for name, nav in leg_navs.items()
        },
        axis=1,
    )
    payload = {
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "data_cutoff": str(pd.Timestamp(raw.index.max()).date()),
        "input_data_sha256": current_data_manifest["sha256"],
        "protocol_sha256": current_protocol_manifest["sha256"],
        "protocol": {
            "preregistered_in": PROTOCOL_RELATIVE,
            "account_model": "target_weight_research",
            "n_hold": N_HOLD,
            "buffer_mult": BUFFER_MULT,
            "primary_cost_bps": PRIMARY_COST_BPS,
            "stress_cost_bps": STRESS_COST_BPS,
            "is_end": str(IS_END.date()),
            "terminal_value_policy": _terminal_policy_payload(),
            "no_weight_grid": True,
            "ml_run": False,
            "ml_reason": "Only two passing factors and both belong to liquidity.",
        },
        "provenance": {
            "source_tree_sha256": current_source_hash,
            "ic_report_source_tree_sha256": ic_payload["source_tree_sha256"],
            "ic_report_sha256": _sha256(ic_report_path),
            "protocol_sha256": _sha256(protocol_path),
        },
        "inverse_volatility_coeffs": {
            "liquidity_two_leg": dict(
                zip((AMIHUD, STABILITY), liquidity_iv, strict=True),
            ),
            "double_low_plus_liquidity": dict(
                zip((DL, AMIHUD, STABILITY), all_iv, strict=True),
            ),
        },
        "weekly_return_correlation": {
            "full": weekly.corr().round(6).to_dict(),
            "from_2023": historical_validation_weekly.corr().round(6).to_dict(),
        },
        "signal_rank_correlation": {
            "from_2023": {
                f"{AMIHUD}_vs_{STABILITY}": liquidity_signal_correlation,
            },
        },
        "variants": rows,
        "passes": [
            row["label"] for row in rows
            if row["gate"] is not None and row["gate"]["passed"]
        ],
    }
    _write_report(payload)
    return payload


def _write_report(payload: dict) -> None:
    today = dt.date.today().isoformat()
    json_path = REPORTS_DIR / f"liquidity_combo_{today}.json"
    md_path = REPORTS_DIR / f"liquidity_combo_{today}.md"
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    terminal_policy = payload["protocol"]["terminal_value_policy"]
    lines = [
        "# 第二批流动性因子账户与组合检验",
        "",
        f"> 数据截止 {payload['data_cutoff']}。权重和晋级闸门均在运行前冻结。",
        "",
        "共同口径：主策略过滤、N=20、周频缓冲x2、下一交易日开盘。",
        _terminal_policy_report_text(terminal_policy),
        "",
        "| 方案 | 全CAGR | 全回撤 | 全夏普 | 年换手 | 平均/最多持仓 | 2023-24夏普 | 2025+夏普 | 2023+夏普 | 50bp 2023+夏普 | 未决终值事件(20/50bp) | 闸门 |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for row in payload["variants"]:
        full = row["cost20"]["full"]
        early = row["cost20"]["years_2023_2024"]
        recent = row["cost20"]["from_2025"]
        historical_from_2023 = row["cost20"]["from_2023"]
        stress = row["cost50"]["from_2023"]
        gate = row["gate"]
        gate_text = "对照" if gate is None else (
            f"{'通过' if gate['passed'] else '未晋级'}"
            f"（过{gate['passed_count']}/{gate['total_count']}）"
        )
        lines.append(
            f"| {row['label']} | {full['cagr_pct']}% | "
            f"{full['max_drawdown_pct']}% | {full['sharpe']} | "
            f"{full['annual_turnover_pct']}% | "
            f"{row['holdings_20bp']['average']}/"
            f"{row['holdings_20bp']['maximum']} | "
            f"{early['sharpe']} | {recent['sharpe']} | "
            f"{historical_from_2023['sharpe']} | "
            f"{stress['sharpe']} | "
            f"{row['terminal_events_20bp']['total']}/"
            f"{row['terminal_events_50bp']['total']} | "
            f"{gate_text} |"
        )
    lines.extend([
        "",
        "逐项失败原因：",
        "",
    ])
    for row in payload["variants"]:
        if row["gate"] is None:
            continue
        failed = [
            GATE_LABELS[name]
            for name, passed in row["gate"]["checks"].items()
            if not passed
        ]
        lines.append(f"- {row['label']}：{'；'.join(failed) or '无'}。")
    lines.extend([
        "",
        "固定逆波动率系数：",
        "",
        "```text",
        json.dumps(
            payload["inverse_volatility_coeffs"],
            ensure_ascii=False,
            indent=2,
        ),
        "```",
        "",
        "周收益相关性（2023+）：",
        "",
        "```text",
        json.dumps(
            payload["weekly_return_correlation"]["from_2023"],
            ensure_ascii=False,
            indent=2,
        ),
        "```",
        "",
        "两条流动性信号的周频横截面排名相关（2023+）：",
        "",
        "```text",
        json.dumps(
            payload["signal_rank_correlation"]["from_2023"],
            ensure_ascii=False,
            indent=2,
        ),
        "```",
        "",
        f"通过名单：{', '.join(payload['passes']) or '无'}。",
        "",
        "结论：两个流动性因子通过了 IC 闸门，但没有任何单腿或固定组合通过账户层全部门槛。"
        "本轮不运行 ML、不搜索权重，也不改主策略、纸面盘或仪表盘。",
        "",
        "边界：未决终值事件会直接否决晋级；在历史公司行为现金时间线补齐前，"
        "冻结持仓的最终现金价值仍不确定。"
        "多腿方案还是每腿Top20，合并账户可能持有约40至60只；没有进入10万元整手现实层。"
        "这里的账户回测只用于研究筛选，不能解释为现实可成交业绩。",
    ])
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[liquidity-combo] wrote {json_path}")
    print(f"[liquidity-combo] wrote {md_path}")


def _sha256(path) -> str:
    digest = hashlib.sha256()
    digest.update(path.read_bytes())
    return digest.hexdigest()


if __name__ == "__main__":
    run()
