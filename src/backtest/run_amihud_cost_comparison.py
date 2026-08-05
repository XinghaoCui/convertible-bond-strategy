"""Build the frozen Amihud cost and benchmark comparison for the meeting report.

This is a historical research sensitivity, not a promotable account result.
It deliberately reproduces the 2026-07-27 ``stale_mark_to_cash`` proxy so the
10/20/50bp comparison is internally consistent with the archived liquidity
study. The current terminal-data gate remains closed.

Run from the repository root:

    py -3.14 -B -m src.backtest.run_amihud_cost_comparison
"""
from __future__ import annotations

import datetime as dt
import json
from collections import Counter
from pathlib import Path

import pandas as pd

from src.backtest.loader import aligned_wides
from src.backtest.metrics import compute_metrics
from src.backtest.portfolio import topn_target_builder
from src.backtest.research_eligibility import observed_signal_day_mask
from src.backtest.run_factor_library_ic import (
    assert_research_inputs_unchanged,
    research_fingerprint_bundle,
)
from src.backtest.run_liquidity_combo import _cb_volume_wide
from src.backtest.runner import run_cb_backtest
from src.config import DATA_DIR, REPORTS_DIR, ensure_dirs
from src.strategy.filters import main_strategy_eligible
from src.strategy.liquidity_return_factors import build_liquidity_return_signals
from src.strategy.signals import make_score


REPORT_DATE = "2026-07-29"
COSTS_BPS = (10.0, 20.0, 50.0)
N_HOLD = 20
BUFFER_MULT = 2.0
TERMINAL_VALUE_POLICY = "stale_mark_to_cash"


def redemption_filter_audit() -> list[dict[str, str]]:
    """Describe the exact redemption treatment of these historical curves."""

    return [
        {
            "rule": "距到期不少于1年",
            "included": "是",
            "detail": "由main_strategy_eligible中的maturity过滤执行。",
        },
        {
            "rule": "正股收盘价不低于2元",
            "included": "是",
            "detail": "主策略正股质量筛；缺少正股价格时从宽保留。",
        },
        {
            "rule": "逐时点官方强赎公告禁买/退出",
            "included": "否",
            "detail": (
                "历史公告时间线尚不完整；当前纸面账户的官方强赎守门不能倒填历史。"
            ),
        },
        {
            "rule": "接近强赎触发线的约10%缓冲过滤",
            "included": "否",
            "detail": (
                "本实验未启用转股价值阈值代理，避免把近似触发条件冒充正式公告。"
            ),
        },
        {
            "rule": "强赎、到期等终止现金",
            "included": "部分",
            "detail": (
                "正式强赎和到期仅在已有可靠证据时处理；回售、退市和违约回收不完整。"
            ),
        },
        {
            "rule": "长期缺价处理",
            "included": "研究代理",
            "detail": (
                "使用stale_mark_to_cash作横向敏感性；不是成交价或已确认兑付金额。"
            ),
        },
    ]


def _metric_row(nav: pd.Series, turnover: pd.Series | None = None) -> dict:
    metrics = compute_metrics(nav, turnover)
    return {
        key: metrics[key]
        for key in (
            "start",
            "end",
            "years",
            "total_return_pct",
            "cagr_pct",
            "vol_pct",
            "sharpe",
            "max_drawdown_pct",
            "calmar",
            "annual_turnover_pct",
        )
        if key in metrics
    }


def _normalise_nav(nav: pd.Series) -> pd.Series:
    clean = pd.to_numeric(nav, errors="coerce").dropna()
    if clean.empty or clean.iloc[0] <= 0:
        raise ValueError("NAV must start with a positive finite value")
    return clean / float(clean.iloc[0])


def _load_benchmark(index: pd.DatetimeIndex) -> pd.Series:
    path = DATA_DIR / "benchmark_cbond_index.csv"
    frame = pd.read_csv(path)
    required = {"date", "close"}
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"benchmark missing columns: {sorted(missing)}")
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame["close"] = pd.to_numeric(frame["close"], errors="coerce")
    close = (
        frame.dropna(subset=["date", "close"])
        .sort_values("date")
        .drop_duplicates("date", keep="last")
        .set_index("date")["close"]
    )
    aligned = close.reindex(index).ffill().dropna()
    if aligned.empty or aligned.index[0] != index[0] or aligned.index[-1] != index[-1]:
        raise ValueError("benchmark does not cover the full backtest interval")
    return aligned


def _atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


def _atomic_write_csv(path: Path, frame: pd.DataFrame) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(tmp, index=False, encoding="utf-8-sig")
    tmp.replace(path)


def run(*, report_date: str = REPORT_DATE) -> dict:
    """Run the fixed comparison and write JSON plus normalized NAV data."""

    ensure_dirs()
    before = research_fingerprint_bundle()

    score, open_wide, close_wide = aligned_wides()
    raw = make_score("raw").reindex(index=score.index, columns=score.columns)
    eligible = main_strategy_eligible(raw) & observed_signal_day_mask(
        raw,
        close_wide,
    )
    volume = _cb_volume_wide(raw.index, raw.columns)
    amihud = build_liquidity_return_signals(close_wide, volume)[
        "cb_amihud_120"
    ]
    signals = {"double_low": raw, "amihud": amihud}

    metrics: dict[str, dict[str, dict]] = {
        name: {} for name in signals
    }
    normalized_navs: dict[str, pd.Series] = {}
    risk_events: dict[str, dict[str, int]] = {}
    common_index: pd.DatetimeIndex | None = None

    for name, signal in signals.items():
        for cost in COSTS_BPS:
            result = run_cb_backtest(
                raw,
                open_wide,
                close_wide,
                n_hold=N_HOLD,
                freq="W",
                cost_bps=cost,
                target_weight_builder=topn_target_builder(
                    signal,
                    eligible,
                    N_HOLD,
                    BUFFER_MULT,
                ),
                terminal_value_policy=TERMINAL_VALUE_POLICY,
            )
            cost_label = f"{int(cost)}bp"
            metrics[name][cost_label] = _metric_row(
                result.nav,
                result.turnover,
            )
            normalized_navs[f"{name}_{cost_label}"] = _normalise_nav(result.nav)
            risk_events[f"{name}_{cost_label}"] = dict(
                Counter(
                    str(event.get("event", "unknown"))
                    for event in result.risk_log
                )
            )
            if common_index is None:
                common_index = pd.DatetimeIndex(result.nav.index)
            elif not common_index.equals(pd.DatetimeIndex(result.nav.index)):
                raise RuntimeError("strategy NAV calendars differ")

    if common_index is None:
        raise RuntimeError("no strategy NAV was produced")
    benchmark = _load_benchmark(common_index)
    normalized_navs["benchmark"] = _normalise_nav(benchmark)
    benchmark_metrics = _metric_row(benchmark)

    nav_frame = pd.DataFrame(normalized_navs, index=common_index)
    if nav_frame.isna().any().any():
        raise ValueError("normalized comparison NAV contains missing values")
    nav_frame.index.name = "date"
    nav_output = nav_frame.reset_index()
    nav_output["date"] = nav_output["date"].dt.strftime("%Y-%m-%d")

    after = research_fingerprint_bundle()
    assert_research_inputs_unchanged(before, after)

    payload = {
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "data_cutoff": str(common_index[-1].date()),
        "protocol": {
            "research_status": "HISTORICAL_PROXY_BLOCKED_TERMINAL_DATA",
            "signal": "weekly_last_trading_day_close",
            "target_list": "frozen_on_signal_date",
            "execution": "next_trading_day_open",
            "n_hold": N_HOLD,
            "buffer_mult": BUFFER_MULT,
            "costs_bps": [int(value) for value in COSTS_BPS],
            "terminal_value_policy": TERMINAL_VALUE_POLICY,
            "benchmark_cost_bps": 0,
            "benchmark_note": "中证转债指数收盘序列，仅作市场基准，不是可交易账户。",
        },
        "fingerprints": before,
        "metrics": {
            **metrics,
            "benchmark": benchmark_metrics,
        },
        "risk_events": risk_events,
        "redemption_filter_audit": redemption_filter_audit(),
        "nav_csv": f"amihud_cost_comparison_nav_{report_date}.csv",
        "conclusion": (
            "Amihud换手较低，对固定bp成本较不敏感；全样本10/20/50bp的"
            "CAGR和夏普仍未超过同成本双低。两者均高于中证转债指数，"
            "但账户终值和历史强赎公告过滤不完整，不能称为可实现业绩。"
        ),
    }

    json_path = REPORTS_DIR / f"amihud_cost_comparison_{report_date}.json"
    csv_path = REPORTS_DIR / f"amihud_cost_comparison_nav_{report_date}.csv"
    _atomic_write_csv(csv_path, nav_output)
    _atomic_write_text(
        json_path,
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
    )
    print(f"[amihud-cost] wrote {json_path}")
    print(f"[amihud-cost] wrote {csv_path}")
    return payload


def main() -> int:
    run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
