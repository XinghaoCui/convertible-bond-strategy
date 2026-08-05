"""Plot every factor that still has an active research role on one chart.

The comparison is deliberately narrow and frozen:

* the same main-strategy eligibility filter;
* weekly signals and a signal-date-frozen target list;
* next-trading-day open execution;
* Top 20 with the existing 2x holding buffer;
* 20bp one-way costs for every factor account;
* the historical ``stale_mark_to_cash`` terminal proxy.

This is a research comparison only. It does not update the dashboard, paper
accounts, or production strategy configuration.
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

from src.backtest.loader import aligned_wides
from src.backtest.metrics import compute_metrics
from src.backtest.portfolio import topn_target_builder
from src.backtest.research_eligibility import observed_signal_day_mask
from src.backtest.run_amihud_cost_comparison import (
    _atomic_write_csv,
    _atomic_write_text,
    _load_benchmark,
    _normalise_nav,
)
from src.backtest.run_factor_library_ic import (
    _load_wides,
    assert_research_inputs_unchanged,
    research_fingerprint_bundle,
)
from src.backtest.runner import run_cb_backtest
from src.config import REPO_ROOT, REPORTS_DIR, ensure_dirs
from src.strategy.filters import main_strategy_eligible
from src.strategy.liquidity_return_factors import (
    build_liquidity_return_signals,
)
from src.strategy.recent_factors import simple_returns
from src.strategy.signals import make_score


REPORT_DATE = "2026-07-30"
COST_BPS = 20.0
N_HOLD = 20
BUFFER_MULT = 2.0
TERMINAL_VALUE_POLICY = "stale_mark_to_cash"

FACTOR_SELECTION = {
    "double_low": {
        "label": "双低",
        "role": "主策略基准",
        "status": "KEEP_CORE_MONITOR",
    },
    "cb_amihud_120": {
        "label": "转债 Amihud 120日",
        "role": "冻结观察",
        "status": "FREEZE_OBSERVE",
    },
    "deep_value": {
        "label": "深度价值",
        "role": "组合候选",
        "status": "COMBINATION_CANDIDATE",
    },
    "debt_floor_ratio": {
        "label": "债底溢价",
        "role": "债性组件",
        "status": "COMPONENT_ONLY",
    },
    "cb_lowvol_60": {
        "label": "转债 60日低波",
        "role": "防御组件",
        "status": "DEFENSIVE_COMPONENT",
    },
    "cb_amplitude_20": {
        "label": "转债 20日低振幅",
        "role": "防御对照",
        "status": "DEFENSIVE_CONTROL",
    },
    "low_premium": {
        "label": "低转股溢价",
        "role": "风格组件",
        "status": "REGIME_COMPONENT_ONLY",
    },
    "cb_dollar_volume_stability_60": {
        "label": "成交额稳定性 60日",
        "role": "次级对照",
        "status": "SECONDARY_CONTROL",
    },
}

COLORS = {
    "double_low": "#D1495B",
    "cb_amihud_120": "#00798C",
    "deep_value": "#2A9D8F",
    "debt_floor_ratio": "#5B5F97",
    "cb_lowvol_60": "#F4A261",
    "cb_amplitude_20": "#8AB17D",
    "low_premium": "#E76F51",
    "cb_dollar_volume_stability_60": "#6C757D",
    "benchmark": "#111827",
}


def _validate_selection() -> None:
    """Fail if the chart's research-status policy drifts from the ledger."""

    path = (
        REPO_ROOT
        / "docs"
        / "factor_library"
        / "factor_master_table_2026-07-29.csv"
    )
    ledger = pd.read_csv(path, dtype=str).set_index("factor_name")
    for name, metadata in FACTOR_SELECTION.items():
        if name not in ledger.index:
            raise ValueError(f"factor missing from master ledger: {name}")
        actual = str(ledger.at[name, "historical_conclusion"])
        expected = str(metadata["status"])
        if actual != expected:
            raise ValueError(
                f"research status drift for {name}: {actual!r} != {expected!r}"
            )
    dynamic_status = str(
        ledger.at["balance_shock_20", "historical_conclusion"]
    )
    if dynamic_status != "WAIT_DATA":
        raise ValueError(
            "dynamic balance may only be excluded while its status is WAIT_DATA"
        )


def build_selected_signals(
    raw: pd.DataFrame,
    close_wide: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """Build only the eight frozen, still-researchable factor scores."""

    (
        fields,
        _stock_high,
        _stock_low,
        _stock_close,
        _stock_amount,
        cb_volume,
        _maturity,
        _issue_size,
    ) = _load_wides(raw.index, raw.columns)
    price = fields["bond_price"]
    premium = fields["premium_em_pct"]
    floor = fields["bond_floor"].where(fields["bond_floor"] > 0)
    conversion = fields["conv_value_em"]
    returns = simple_returns(close_wide)
    amplitude = (
        ((fields["cb_high"] - fields["cb_low"]) / close_wide)
        .where(fields["cb_high"].ge(fields["cb_low"]) & close_wide.gt(0))
        .rolling(20, min_periods=10)
        .mean()
    )
    liquidity = build_liquidity_return_signals(close_wide, cb_volume)
    candidates = {
        "double_low": raw,
        "low_premium": premium,
        "debt_floor_ratio": price / floor,
        "deep_value": (
            0.5 * conversion.rank(axis=1, pct=True)
            + 0.5 * (price / floor).rank(axis=1, pct=True)
        ).where(conversion.notna() & floor.notna()),
        "cb_lowvol_60": returns.rolling(60, min_periods=30).std(),
        "cb_amplitude_20": amplitude,
        "cb_amihud_120": liquidity["cb_amihud_120"],
        "cb_dollar_volume_stability_60": liquidity[
            "cb_dollar_volume_stability_60"
        ],
    }
    return {name: candidates[name] for name in FACTOR_SELECTION}


def _metric_row(
    nav: pd.Series,
    turnover: pd.Series | None = None,
) -> dict[str, float | str]:
    values = compute_metrics(nav, turnover)
    return {
        key: values[key]
        for key in (
            "start",
            "end",
            "total_return_pct",
            "cagr_pct",
            "sharpe",
            "max_drawdown_pct",
            "annual_turnover_pct",
        )
        if key in values
    }


def _plot_comparison(
    navs: pd.DataFrame,
    metrics: dict[str, dict],
    output_path: Path,
) -> None:
    """Write a presentation-ready PNG with curves and a compact metric table."""

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt

    matplotlib.rcParams["font.sans-serif"] = [
        "Microsoft YaHei",
        "SimHei",
        "Arial Unicode MS",
        "DejaVu Sans",
    ]
    matplotlib.rcParams["axes.unicode_minus"] = False

    fig = plt.figure(figsize=(17.5, 9.8), facecolor="#F7F7F4")
    grid = fig.add_gridspec(
        1,
        2,
        width_ratios=(3.45, 1.55),
        left=0.055,
        right=0.975,
        top=0.855,
        bottom=0.17,
        wspace=0.08,
    )
    ax = fig.add_subplot(grid[0, 0], facecolor="#FFFFFF")
    table_ax = fig.add_subplot(grid[0, 1], facecolor="#F7F7F4")

    for name in FACTOR_SELECTION:
        metadata = FACTOR_SELECTION[name]
        width = 2.7 if name in {"double_low", "cb_amihud_120"} else 1.55
        alpha = 1.0 if width > 2 else 0.84
        ax.plot(
            navs.index,
            navs[name],
            color=COLORS[name],
            linewidth=width,
            alpha=alpha,
            label=f"{metadata['label']} · {metadata['role']}",
        )
    ax.plot(
        navs.index,
        navs["benchmark"],
        color=COLORS["benchmark"],
        linewidth=1.9,
        linestyle=(0, (5, 3)),
        alpha=0.88,
        label="中证转债指数 · 市场参照",
    )

    ax.axvspan(
        pd.Timestamp("2023-01-01"),
        pd.Timestamp("2024-12-31"),
        color="#B8D8D8",
        alpha=0.12,
        linewidth=0,
    )
    ax.axvspan(
        pd.Timestamp("2025-01-01"),
        navs.index.max(),
        color="#E9C46A",
        alpha=0.10,
        linewidth=0,
    )
    ymax = float(navs.max().max())
    ax.text(
        pd.Timestamp("2023-01-12"),
        ymax * 0.985,
        "2023–2024 历史验证",
        fontsize=9.5,
        color="#476566",
        va="top",
    )
    ax.text(
        pd.Timestamp("2025-01-10"),
        ymax * 0.985,
        "2025+ 历史留出",
        fontsize=9.5,
        color="#8A6A16",
        va="top",
    )

    ax.set_ylabel("累计净值（起点 = 1）", fontsize=11, color="#374151")
    ax.set_xlim(navs.index.min(), navs.index.max())
    ax.set_ylim(bottom=max(0.78, float(navs.min().min()) * 0.96))
    ax.xaxis.set_major_locator(mdates.YearLocator())
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.grid(axis="y", color="#D1D5DB", linewidth=0.7, alpha=0.65)
    ax.grid(axis="x", color="#E5E7EB", linewidth=0.45, alpha=0.45)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["left", "bottom"]].set_color("#9CA3AF")
    ax.tick_params(colors="#4B5563", labelsize=9.5)
    table_ax.axis("off")
    table_ax.text(
        0.0,
        1.0,
        "20bp 统一口径",
        fontsize=13,
        fontweight="bold",
        color="#111827",
        va="top",
    )
    table_ax.text(
        0.0,
        0.958,
        "年化 / 夏普 / 最大回撤 / 年换手",
        fontsize=9.5,
        color="#6B7280",
        va="top",
    )
    rows = list(FACTOR_SELECTION) + ["benchmark"]
    row_y = np.linspace(0.895, 0.12, len(rows))
    for y, name in zip(row_y, rows, strict=True):
        if name == "benchmark":
            label = "中证转债指数"
            role = "市场参照"
        else:
            label = str(FACTOR_SELECTION[name]["label"])
            role = str(FACTOR_SELECTION[name]["role"])
        metric = metrics[name]
        turnover = metric.get("annual_turnover_pct")
        turnover_text = "—" if turnover is None else f"{float(turnover):.0f}%"
        table_ax.plot(
            [0.0, 0.042],
            [y, y],
            transform=table_ax.transAxes,
            color=COLORS[name],
            linewidth=3.2 if name in {"double_low", "cb_amihud_120"} else 2.2,
            solid_capstyle="round",
        )
        table_ax.text(
            0.06,
            y + 0.019,
            label,
            transform=table_ax.transAxes,
            fontsize=10.2,
            fontweight="bold" if name in {"double_low", "cb_amihud_120"} else "normal",
            color="#111827",
            va="center",
        )
        table_ax.text(
            0.06,
            y - 0.017,
            (
                f"{float(metric['cagr_pct']):.1f}%  /  "
                f"{float(metric['sharpe']):.2f}  /  "
                f"{float(metric['max_drawdown_pct']):.1f}%  /  "
                f"{turnover_text}"
            ),
            transform=table_ax.transAxes,
            fontsize=9.25,
            color="#4B5563",
            va="center",
        )
        table_ax.text(
            0.98,
            y + 0.019,
            role,
            transform=table_ax.transAxes,
            fontsize=8.7,
            color="#6B7280",
            va="center",
            ha="right",
        )
        if y > row_y[-1]:
            table_ax.plot(
                [0.0, 1.0],
                [y - 0.055, y - 0.055],
                transform=table_ax.transAxes,
                color="#E5E7EB",
                linewidth=0.7,
            )

    fig.suptitle(
        "值得继续研究的可转债因子：统一回测曲线",
        x=0.055,
        y=0.95,
        ha="left",
        fontsize=22,
        fontweight="bold",
        color="#111827",
    )
    fig.text(
        0.055,
        0.905,
        (
            "共同口径：主策略资格过滤 · 周频信号 · 信号日冻结名单 · "
            "下一交易日开盘 · Top20 + 2倍缓冲带 · 单边20bp"
        ),
        fontsize=10.8,
        color="#4B5563",
    )
    fig.text(
        0.055,
        0.035,
        (
            "研究边界：终值现金与历史强赎公告仍不完整，曲线采用 stale_mark_to_cash "
            "历史代理，不代表可执行实盘业绩。动态余额因子处于 WAIT_DATA，未生成曲线。"
        ),
        fontsize=9.5,
        color="#6B7280",
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_suffix(".tmp.png")
    fig.savefig(tmp, dpi=170, facecolor=fig.get_facecolor())
    plt.close(fig)
    tmp.replace(output_path)


def _write_visualization_fragment(png_path: Path, output_path: Path) -> None:
    encoded = base64.b64encode(png_path.read_bytes()).decode("ascii")
    fragment = f"""<div id="factor-research-curves-20260730">
  <style>
    #factor-research-curves-20260730 {{
      width: 100%;
      padding: 12px;
      box-sizing: border-box;
      background: var(--color-background-primary);
      color: var(--color-text-primary);
    }}
    #factor-research-curves-20260730 img {{
      display: block;
      width: 100%;
      height: auto;
      border: 1px solid var(--color-border-secondary);
    }}
  </style>
  <img
    src="data:image/png;base64,{encoded}"
    alt="八个值得继续研究的可转债因子与中证转债指数，在统一20bp历史代理口径下的累计净值曲线和指标对比"
  />
</div>
"""
    _atomic_write_text(output_path, fragment)


def run(
    *,
    report_date: str = REPORT_DATE,
    visualization_path: Path | None = None,
) -> dict:
    """Run the eight fixed accounts, write data, and render one comparison."""

    ensure_dirs()
    _validate_selection()
    before = research_fingerprint_bundle()

    _score, open_wide, close_wide = aligned_wides()
    raw = make_score("raw").reindex(index=close_wide.index, columns=close_wide.columns)
    eligible = main_strategy_eligible(raw) & observed_signal_day_mask(
        raw,
        close_wide,
    )
    signals = build_selected_signals(raw, close_wide)

    navs: dict[str, pd.Series] = {}
    metrics: dict[str, dict] = {}
    risk_events: dict[str, dict[str, int]] = {}
    common_index: pd.DatetimeIndex | None = None

    for name, signal in signals.items():
        result = run_cb_backtest(
            raw,
            open_wide,
            close_wide,
            n_hold=N_HOLD,
            freq="W",
            cost_bps=COST_BPS,
            target_weight_builder=topn_target_builder(
                signal,
                eligible,
                N_HOLD,
                BUFFER_MULT,
            ),
            terminal_value_policy=TERMINAL_VALUE_POLICY,
        )
        index = pd.DatetimeIndex(result.nav.index)
        if common_index is None:
            common_index = index
        elif not common_index.equals(index):
            raise RuntimeError(f"NAV calendar differs for {name}")
        navs[name] = _normalise_nav(result.nav)
        metrics[name] = _metric_row(result.nav, result.turnover)
        risk_events[name] = dict(
            Counter(
                str(event.get("event", "unknown"))
                for event in result.risk_log
            )
        )

    if common_index is None:
        raise RuntimeError("no factor NAV was produced")
    benchmark = _load_benchmark(common_index)
    navs["benchmark"] = _normalise_nav(benchmark)
    metrics["benchmark"] = _metric_row(benchmark)
    frame = pd.DataFrame(navs, index=common_index)
    if frame.isna().any().any():
        raise ValueError("factor comparison NAV contains missing values")

    after = research_fingerprint_bundle()
    assert_research_inputs_unchanged(before, after)

    private_root = REPO_ROOT.parent / "00_私人学习"
    image_path = (
        private_root
        / "assets"
        / f"factor_curves_{report_date}"
        / "值得研究因子回测曲线.png"
    )
    _plot_comparison(frame, metrics, image_path)

    nav_output = frame.copy()
    nav_output.index.name = "date"
    nav_output = nav_output.reset_index()
    nav_output["date"] = nav_output["date"].dt.strftime("%Y-%m-%d")
    csv_path = REPORTS_DIR / f"research_factor_curves_nav_{report_date}.csv"
    _atomic_write_csv(csv_path, nav_output)

    payload = {
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "data_cutoff": str(common_index[-1].date()),
        "selection_policy": {
            "included_statuses": [
                metadata["status"] for metadata in FACTOR_SELECTION.values()
            ],
            "excluded": (
                "rejected, archived, diagnostic-only, generic research-only, "
                "and blocked factors"
            ),
            "dynamic_balance": "WAIT_DATA_NO_CURVE",
        },
        "protocol": {
            "eligibility": "main_strategy_eligible",
            "frequency": "weekly",
            "target_list": "frozen_on_signal_date",
            "execution": "next_trading_day_open",
            "n_hold": N_HOLD,
            "buffer_mult": BUFFER_MULT,
            "cost_bps": int(COST_BPS),
            "terminal_value_policy": TERMINAL_VALUE_POLICY,
            "research_status": "HISTORICAL_PROXY_BLOCKED_TERMINAL_DATA",
        },
        "factors": FACTOR_SELECTION,
        "metrics": metrics,
        "risk_events": risk_events,
        "input_fingerprints": before,
        "nav_csv": str(csv_path),
        "image": str(image_path),
    }
    json_path = REPORTS_DIR / f"research_factor_curves_{report_date}.json"
    _atomic_write_text(
        json_path,
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
    )

    if visualization_path is not None:
        _write_visualization_fragment(image_path, visualization_path)

    print(f"[factor-curves] wrote {image_path}")
    print(f"[factor-curves] wrote {csv_path}")
    print(f"[factor-curves] wrote {json_path}")
    if visualization_path is not None:
        print(f"[factor-curves] wrote {visualization_path}")
    return payload


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--report-date", default=REPORT_DATE)
    parser.add_argument("--visualization-path", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    run(
        report_date=args.report_date,
        visualization_path=args.visualization_path,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
