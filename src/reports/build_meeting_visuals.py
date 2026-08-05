"""Build the 2026-07-29 meeting data page and report-ready PNG charts.

The page is deliberately separate from the formal strategy dashboard. It
summarizes already documented research results and keeps blocked account
results blocked.

Run from the repository root:

    py -3.14 -B -m src.reports.build_meeting_visuals
"""
from __future__ import annotations

import argparse
import csv
import html
import json
from collections import Counter
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
from plotly.subplots import make_subplots  # noqa: E402

from src.config import REPO_ROOT  # noqa: E402
from src.reports.fonts import setup_chinese_font  # noqa: E402


REPORT_DATE = "2026-07-29"
PRIVATE_DIR = REPO_ROOT.parent / "00_私人学习"
DEFAULT_ASSETS_DIR = PRIVATE_DIR / "assets" / f"meeting_report_{REPORT_DATE}"
DEFAULT_HTML_PATH = PRIVATE_DIR / f"组会数据可视化_{REPORT_DATE}.html"

COLORS = {
    "blue": "#255f85",
    "teal": "#2f7f78",
    "amber": "#b47b1b",
    "red": "#b04a4a",
    "coral": "#b7644b",
    "olive": "#71834a",
    "gray": "#7a858d",
    "dark": "#283137",
    "grid": "#d9dee2",
    "light": "#eef2f4",
}


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _parse_triplet(value: str) -> list[float | None]:
    parts = [part.strip() for part in value.split("/")]
    parsed: list[float | None] = []
    for part in parts:
        if not part or part.upper() in {"NA", "WAIT_DATA"}:
            parsed.append(None)
        else:
            parsed.append(float(part))
    if len(parsed) != 3:
        raise ValueError(f"Expected three phase values, got {value!r}")
    return parsed


def _load_factor_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _load_nav_rows(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    numeric_columns = {
        "double_low_10bp",
        "double_low_20bp",
        "double_low_50bp",
        "amihud_10bp",
        "amihud_20bp",
        "amihud_50bp",
        "benchmark",
    }
    for row in rows:
        for column in numeric_columns:
            row[column] = float(row[column])
    return rows


def load_meeting_data(repo_root: Path = REPO_ROOT) -> dict[str, Any]:
    """Load and normalize the data used by the page and static charts."""

    reports = repo_root / "reports"
    balance_dir = repo_root / "data" / "balance_history"

    rate = _read_json(reports / "rate_attribution_2026-07-27.json")
    low_premium = _read_json(reports / "low_premium_ablation_2026-07-17.json")
    # The 2026-07-29 meeting deck is a dated artifact.  Its input must not point
    # at a report path that the daily monitor can overwrite with a newer evidence
    # policy.  Keep the originally reported window values in a frozen snapshot;
    # current decisions use reports/main_strategy_monitor_<latest>.json instead.
    monitor = _read_json(
        repo_root / "docs" / "factor_library"
        / "meeting_monitor_snapshot_2026-07-24.json"
    )
    liquidity = _read_json(reports / "liquidity_combo_2026-07-27.json")
    amihud_cost = _read_json(
        reports / "amihud_cost_comparison_2026-07-29.json"
    )
    amihud_nav = _load_nav_rows(
        reports / "amihud_cost_comparison_nav_2026-07-29.csv"
    )
    master = _read_json(reports / "factor_master_table_2026-07-29.json")
    factor_rows = _load_factor_rows(
        repo_root / "docs" / "factor_library" / "factor_master_table_2026-07-29.csv"
    )
    balance = _read_json(balance_dir / "cninfo_balance_coverage.json")
    legacy = _read_json(balance_dir / "szse_legacy_balance_audit.json")

    models = rate["models"]["full"]
    attribution = {
        "naive_rate_effect_pp_per_10bp": (
            models["cb_rate_only"]["terms"]["yield_change_bp"]["coefficient"] * 1000
        ),
        "controlled_rate_effect_pp_per_10bp": (
            models["cb_rate_equity"]["terms"]["yield_change_bp"]["coefficient"] * 1000
        ),
        "controlled_rate_t": models["cb_rate_equity"]["terms"]["yield_change_bp"]["hac_t"],
        "equity_beta": models["cb_rate_equity"]["terms"]["equity_return"]["coefficient"],
        "strategy_cb_beta": models["strategy_cb_only"]["terms"]["cb_return"]["coefficient"],
        "strategy_active_rate_t": models["active_style"]["terms"]["yield_change_bp"]["hac_t"],
        "weeks": rate["coverage"]["weeks"],
        "cutoff": rate["coverage"]["weekly_end"],
    }

    monitor_windows = []
    for key in ("13", "26", "52"):
        row = monitor["windows"][key]
        monitor_windows.append(
            {
                "label": f"{key}周",
                "strategy_return_pct": row["strategy_return_pct"],
                "benchmark_return_pct": row["benchmark_return_pct"],
                "excess_pct": row["geometric_excess_pct"],
                "sharpe": row["sharpe"],
            }
        )

    periods = (("全样本", "full"), ("2023+", "from_2023"), ("2025+", "from_2025"))
    low_premium_rows = []
    for label, key in periods:
        baseline = low_premium["runs"]["double_low"]["cost_10bp"][key]
        candidate = low_premium["runs"]["low_premium"]["cost_10bp"][key]
        low_premium_rows.append(
            {
                "period": label,
                "double_low": {
                    "cagr_pct": baseline["cagr_pct"],
                    "max_drawdown_pct": baseline["max_drawdown_pct"],
                    "sharpe": baseline["sharpe"],
                    "annual_turnover_pct": baseline["annual_turnover_pct"],
                },
                "low_premium": {
                    "cagr_pct": candidate["cagr_pct"],
                    "max_drawdown_pct": candidate["max_drawdown_pct"],
                    "sharpe": candidate["sharpe"],
                    "annual_turnover_pct": candidate["annual_turnover_pct"],
                },
            }
        )

    preview = low_premium["event_preview"]["runs"]
    event_preview = {
        "double_low": {
            "plain": preview["double_low"]["plain"]["from_2025"]["cagr_pct"],
            "event_aware": preview["double_low"]["event_aware"]["from_2025"]["cagr_pct"],
        },
        "low_premium": {
            "plain": preview["low_premium"]["plain"]["from_2025"]["cagr_pct"],
            "event_aware": preview["low_premium"]["event_aware"]["from_2025"]["cagr_pct"],
        },
        "cutoff": low_premium["event_preview"]["cutoff"],
    }

    selected_names = [
        "double_low",
        "deep_value",
        "cb_lowvol_60",
        "cb_amplitude_20",
        "cb_amihud_120",
        "cb_dollar_volume_stability_60",
    ]
    factor_by_name = {row["factor_name"]: row for row in factor_rows}
    selected_factors = []
    for name in selected_names:
        row = factor_by_name[name]
        ic = _parse_triplet(row["rank_ic_dev_val_holdout"])
        selected_factors.append(
            {
                "name": name,
                "label": row["factor_label"].split(" `", maxsplit=1)[0],
                "validation_ic": ic[1],
                "holdout_ic": ic[2],
                "status": row["test_status"],
            }
        )

    short_labels = {
        "双低单腿(对照)": "双低对照",
        "转债Amihud单腿": "Amihud",
        "成交额稳定性单腿": "成交稳定",
        "两条流动性腿50/50": "流动性50/50",
        "两条流动性腿固定逆波动率": "流动性逆波",
        "双低50+Amihud25+稳定性25": "双低50/25/25",
        "双低+两条流动性腿固定逆波动率": "双低+流动性逆波",
    }
    liquidity_rows = []
    for item in liquidity["variants"]:
        metrics = item["cost20"]["full"]
        liquidity_rows.append(
            {
                "label": item["label"],
                "short_label": short_labels[item["label"]],
                "cagr_pct": metrics["cagr_pct"],
                "max_drawdown_pct": metrics["max_drawdown_pct"],
                "sharpe": metrics["sharpe"],
                "validation_sharpe": item["cost20"]["years_2023_2024"]["sharpe"],
                "holdout_sharpe": item["cost20"]["from_2025"]["sharpe"],
            }
        )

    coverage = balance["coverage"]
    balance_coverage = [
        {
            "label": "历史券覆盖",
            "value_pct": coverage["historical_unique_bond_coverage"] * 100,
        },
        {
            "label": "退市券覆盖",
            "value_pct": coverage["delisted_bond_coverage"] * 100,
        },
        {
            "label": "最低季度覆盖",
            "value_pct": coverage["minimum_quarterly_fresh_coverage"] * 100,
        },
        {
            "label": "深交所旧版交易日",
            "value_pct": legacy["snapshot_count"] / legacy["expected_snapshot_count"] * 100,
        },
    ]

    status_counts = Counter(row["test_status"] for row in factor_rows)
    if sum(status_counts.values()) != 50:
        raise ValueError(f"Expected 50 master-table rows, got {sum(status_counts.values())}")
    if master["data_cutoff"] != "2026-07-24":
        raise ValueError(f"Unexpected master-table cutoff: {master['data_cutoff']}")

    return {
        "attribution": attribution,
        "monitor": {
            "status": monitor["monitor_status"]["status"],
            "label": monitor["monitor_status"]["label"],
            "cutoff": monitor["common_as_of"],
            "windows": monitor_windows,
            "full_history": monitor["full_history"],
        },
        "low_premium": {
            "rows": low_premium_rows,
            "event_preview": event_preview,
        },
        "factor_pipeline": [
            {"label": "统一登记", "value": 49},
            {"label": "本轮新增", "value": 8},
            {"label": "IC层通过", "value": 2},
            {"label": "账户层通过", "value": 0},
        ],
        "selected_factors": selected_factors,
        "liquidity": {
            "rows": liquidity_rows,
            "weekly_return_correlation": liquidity["weekly_return_correlation"],
            "terminal_policy": liquidity["protocol"]["terminal_value_policy"],
        },
        "amihud_cost": {
            "metrics": amihud_cost["metrics"],
            "nav": amihud_nav,
            "protocol": amihud_cost["protocol"],
            "redemption_filter_audit": amihud_cost["redemption_filter_audit"],
        },
        "balance": {
            "coverage": balance_coverage,
            "announcement_count": coverage["source_observation_count"],
            "eligible_rows": coverage["research_eligible_observation_count"],
            "covered_bonds": coverage["historical_covered_bond_count"],
            "legacy_missing_dates": legacy["missing_snapshot_dates"],
            "status": "WAIT_DATA",
        },
        "master": {
            "cutoff": master["data_cutoff"],
            "status_counts": dict(status_counts),
            "total": sum(status_counts.values()),
        },
    }


def _style_axes(ax: plt.Axes) -> None:
    ax.set_facecolor("white")
    ax.grid(axis="y", color=COLORS["grid"], linewidth=0.8, alpha=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.spines["left"].set_color(COLORS["grid"])
    ax.spines["bottom"].set_color(COLORS["grid"])
    ax.tick_params(colors=COLORS["dark"])


def _save_figure(fig: plt.Figure, path: Path) -> Path:
    fig.savefig(path, dpi=170, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return path


def render_static_charts(data: dict[str, Any], output_dir: Path) -> dict[str, Path]:
    """Render report-ready PNG charts."""

    output_dir.mkdir(parents=True, exist_ok=True)
    setup_chinese_font()
    plt.rcParams.update(
        {
            "axes.titleweight": "normal",
            "font.size": 10,
            "axes.labelcolor": COLORS["dark"],
            "text.color": COLORS["dark"],
        }
    )
    outputs: dict[str, Path] = {}

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.2))
    a = data["attribution"]
    bars = axes[0].bar(
        ["未控制沪深300", "控制沪深300"],
        [
            a["naive_rate_effect_pp_per_10bp"],
            a["controlled_rate_effect_pp_per_10bp"],
        ],
        color=[COLORS["amber"], COLORS["blue"]],
        width=0.58,
    )
    axes[0].axhline(0, color=COLORS["gray"], linewidth=1)
    axes[0].bar_label(bars, fmt="%+.3f", padding=4)
    axes[0].set_ylabel("转债指数收益变化（百分点 / 利率上行10bp）")
    axes[0].set_title("控制权益后，利率影响由正转负")
    _style_axes(axes[0])

    windows = data["monitor"]["windows"]
    x = np.arange(len(windows))
    width = 0.34
    strategy_bars = axes[1].bar(
        x - width / 2,
        [row["strategy_return_pct"] for row in windows],
        width,
        label="主策略",
        color=COLORS["blue"],
    )
    benchmark_bars = axes[1].bar(
        x + width / 2,
        [row["benchmark_return_pct"] for row in windows],
        width,
        label="中证转债指数",
        color=COLORS["gray"],
    )
    axes[1].axhline(0, color=COLORS["gray"], linewidth=1)
    axes[1].set_xticks(x, [row["label"] for row in windows])
    axes[1].set_ylabel("区间收益（%）")
    axes[1].set_title("固定窗口显示：26周和52周需要继续观察")
    axes[1].legend(frameon=False, loc="lower left")
    axes[1].bar_label(strategy_bars, fmt="%+.2f", padding=3, fontsize=9)
    axes[1].bar_label(benchmark_bars, fmt="%+.2f", padding=3, fontsize=9)
    _style_axes(axes[1])
    fig.suptitle("归因与主策略监控", fontsize=15, y=1.01)
    fig.text(
        0.5,
        -0.01,
        "数据截止2026-07-24。利率系数为周频HAC回归；固定窗口状态为WATCH / YELLOW。",
        ha="center",
        color=COLORS["gray"],
        fontsize=9,
    )
    outputs["attribution_monitor"] = _save_figure(
        fig, output_dir / "01_归因与主策略监控.png"
    )

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 5.2))
    rows = data["low_premium"]["rows"]
    periods = [row["period"] for row in rows]
    x = np.arange(len(rows))
    specs = [
        ("cagr_pct", "CAGR（%）", "低溢价提高近期收益"),
        ("max_drawdown_pct", "最大回撤（%）", "回撤同时明显加深"),
        ("annual_turnover_pct", "年换手（%）", "真实执行压力更大"),
    ]
    for ax, (metric, ylabel, title) in zip(axes, specs, strict=True):
        baseline = [row["double_low"][metric] for row in rows]
        candidate = [row["low_premium"][metric] for row in rows]
        first = ax.bar(
            x - width / 2, baseline, width, label="双低", color=COLORS["blue"]
        )
        second = ax.bar(
            x + width / 2,
            candidate,
            width,
            label="纯低溢价",
            color=COLORS["coral"],
        )
        ax.axhline(0, color=COLORS["gray"], linewidth=1)
        ax.set_xticks(x, periods)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.bar_label(first, fmt="%.1f", padding=3, fontsize=8)
        ax.bar_label(second, fmt="%.1f", padding=3, fontsize=8)
        _style_axes(ax)
    handles, legend_labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        legend_labels,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.94),
        ncol=2,
    )
    fig.subplots_adjust(top=0.79)
    fig.suptitle("纯低溢价的收益、回撤与换手", fontsize=15, y=1.01)
    fig.text(
        0.5,
        -0.01,
        "10bp历史研究口径。低溢价近期收益更高，但不是无代价的主策略替代。",
        ha="center",
        color=COLORS["gray"],
        fontsize=9,
    )
    outputs["low_premium"] = _save_figure(
        fig, output_dir / "02_纯低溢价取舍.png"
    )

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))
    pipeline = data["factor_pipeline"]
    y = np.arange(len(pipeline))
    values = [row["value"] for row in pipeline]
    pipe_bars = axes[0].barh(
        y,
        values,
        color=[COLORS["blue"], COLORS["teal"], COLORS["amber"], COLORS["red"]],
        height=0.58,
    )
    axes[0].set_yticks(y, [row["label"] for row in pipeline])
    axes[0].invert_yaxis()
    axes[0].set_xlabel("因子数量")
    axes[0].set_title("49项统一登记，最终没有新账户晋级")
    axes[0].bar_label(pipe_bars, labels=[str(v) for v in values], padding=4)
    _style_axes(axes[0])
    axes[0].grid(axis="x", color=COLORS["grid"], linewidth=0.8)
    axes[0].grid(axis="y", visible=False)

    selected = data["selected_factors"]
    labels = [row["label"] for row in selected]
    y = np.arange(len(selected))
    val = [row["validation_ic"] for row in selected]
    holdout = [row["holdout_ic"] for row in selected]
    axes[1].barh(
        y - 0.17,
        val,
        0.34,
        label="2023至2024历史验证",
        color=COLORS["teal"],
    )
    axes[1].barh(
        y + 0.17,
        holdout,
        0.34,
        label="2025+历史留出",
        color=COLORS["amber"],
    )
    axes[1].axvline(0, color=COLORS["gray"], linewidth=1)
    axes[1].set_yticks(y, labels)
    axes[1].invert_yaxis()
    axes[1].set_xlabel("平均Rank IC")
    axes[1].set_title("重点因子的分阶段排序信息")
    axes[1].legend(frameon=False, loc="lower right", fontsize=8)
    _style_axes(axes[1])
    axes[1].grid(axis="x", color=COLORS["grid"], linewidth=0.8)
    axes[1].grid(axis="y", visible=False)
    fig.suptitle("因子研究漏斗与重点IC", fontsize=15, y=1.01)
    fig.text(
        0.5,
        -0.01,
        "IC来自已终验统一研究账本；账户层因终止券现金不完整而阻断，不能据此发布新业绩。",
        ha="center",
        color=COLORS["gray"],
        fontsize=9,
    )
    outputs["factor_pipeline"] = _save_figure(
        fig, output_dir / "03_因子漏斗与重点IC.png"
    )

    fig, ax = plt.subplots(figsize=(10.5, 6.2))
    liquidity_rows = data["liquidity"]["rows"]
    for index, row in enumerate(liquidity_rows):
        is_baseline = index == 0
        ax.scatter(
            abs(row["max_drawdown_pct"]),
            row["cagr_pct"],
            s=115 if is_baseline else 85,
            color=COLORS["blue"] if is_baseline else COLORS["teal"],
            marker="D" if is_baseline else "o",
            edgecolor="white",
            linewidth=0.8,
            zorder=3,
        )
        ax.annotate(
            row["short_label"],
            (abs(row["max_drawdown_pct"]), row["cagr_pct"]),
            xytext=(6, 5 if index % 2 == 0 else -11),
            textcoords="offset points",
            fontsize=9,
        )
    ax.set_xlabel("最大回撤绝对值（%，越左越浅）")
    ax.set_ylabel("全样本CAGR（%）")
    ax.set_title("流动性方案降低部分回撤，但没有稳定抬高账户收益")
    _style_axes(ax)
    fig.text(
        0.5,
        0.01,
        "20bp历史研究代理口径，使用stale_mark_to_cash；不代表现实可成交业绩。",
        ha="center",
        color=COLORS["gray"],
        fontsize=9,
    )
    outputs["liquidity"] = _save_figure(
        fig, output_dir / "04_流动性组合风险收益.png"
    )

    comparison = data["amihud_cost"]
    metrics = comparison["metrics"]
    nav_rows = comparison["nav"]
    dates = np.asarray(
        [np.datetime64(row["date"]) for row in nav_rows],
        dtype="datetime64[D]",
    )
    fig = plt.figure(figsize=(14.5, 7.6))
    grid = fig.add_gridspec(2, 2, width_ratios=(1.55, 1.0), hspace=0.36, wspace=0.28)
    nav_ax = fig.add_subplot(grid[:, 0])
    nav_specs = [
        ("amihud_10bp", "Amihud 10bp", COLORS["teal"], "-", 1.7),
        ("amihud_20bp", "Amihud 20bp", COLORS["amber"], "-", 2.0),
        ("amihud_50bp", "Amihud 50bp", COLORS["coral"], "--", 1.7),
        ("double_low_20bp", "双低 20bp", COLORS["blue"], "-", 2.0),
        ("benchmark", "中证转债指数", COLORS["gray"], ":", 2.1),
    ]
    for column, label, color, linestyle, linewidth in nav_specs:
        nav_ax.plot(
            dates,
            [row[column] for row in nav_rows],
            label=label,
            color=color,
            linestyle=linestyle,
            linewidth=linewidth,
        )
    nav_ax.set_ylabel("归一化净值（起点=1）")
    nav_ax.set_title("净值路径：成本越高，Amihud曲线下移较少")
    nav_ax.legend(frameon=False, fontsize=8, ncol=2, loc="upper left")
    _style_axes(nav_ax)

    costs = ("10bp", "20bp", "50bp")
    x = np.arange(len(costs))
    width = 0.34
    for ax, metric_name, ylabel, title in (
        (fig.add_subplot(grid[0, 1]), "cagr_pct", "CAGR（%）", "全样本年化收益"),
        (fig.add_subplot(grid[1, 1]), "sharpe", "夏普", "全样本风险调整收益"),
    ):
        dl_values = [metrics["double_low"][cost][metric_name] for cost in costs]
        amihud_values = [metrics["amihud"][cost][metric_name] for cost in costs]
        dl_bars = ax.bar(
            x - width / 2,
            dl_values,
            width,
            label="双低",
            color=COLORS["blue"],
        )
        amihud_bars = ax.bar(
            x + width / 2,
            amihud_values,
            width,
            label="Amihud",
            color=COLORS["teal"],
        )
        benchmark_value = metrics["benchmark"][metric_name]
        ax.axhline(
            benchmark_value,
            color=COLORS["gray"],
            linewidth=1.5,
            linestyle=":",
            label=f"中证转债指数 {benchmark_value:.2f}",
        )
        ax.set_xticks(x, costs)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.bar_label(dl_bars, fmt="%.2f", padding=3, fontsize=8)
        ax.bar_label(amihud_bars, fmt="%.2f", padding=3, fontsize=8)
        ax.legend(frameon=False, fontsize=8, loc="lower left")
        _style_axes(ax)
    fig.suptitle("转债Amihud：交易成本、双低与中证转债指数对比", fontsize=15, y=0.99)
    fig.text(
        0.5,
        0.012,
        "2018-09-04至2026-07-24。策略为历史缺价现金代理；指数不扣成本。"
        "逐时点官方强赎公告过滤未接入本图，正式账户结果仍为BLOCKED。",
        ha="center",
        color=COLORS["gray"],
        fontsize=9,
    )
    outputs["amihud_cost"] = _save_figure(
        fig, output_dir / "06_Amihud成本与基准对比.png"
    )

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 5.4))
    coverage_rows = data["balance"]["coverage"]
    y = np.arange(len(coverage_rows))
    cov_bars = axes[0].barh(
        y,
        [row["value_pct"] for row in coverage_rows],
        color=[COLORS["blue"], COLORS["teal"], COLORS["olive"], COLORS["amber"]],
        height=0.58,
    )
    axes[0].set_yticks(y, [row["label"] for row in coverage_rows])
    axes[0].invert_yaxis()
    axes[0].set_xlim(75, 101.5)
    axes[0].axvline(80, color=COLORS["red"], linewidth=1, linestyle="--")
    axes[0].set_xlabel("覆盖率（%）")
    axes[0].set_title("覆盖率较高，但完整数据闸门仍未通过")
    axes[0].bar_label(cov_bars, fmt="%.2f%%", padding=4)
    _style_axes(axes[0])
    axes[0].grid(axis="x", color=COLORS["grid"], linewidth=0.8)
    axes[0].grid(axis="y", visible=False)

    status_order = [
        "BLOCKED_TERMINAL_DATA",
        "BLOCKED_DATA",
        "BLOCKED_TERMINAL_LABEL",
        "WAIT_DATA",
    ]
    status_colors = [
        COLORS["red"],
        COLORS["amber"],
        COLORS["gray"],
        COLORS["blue"],
    ]
    left = 0
    for status, color in zip(status_order, status_colors, strict=True):
        value = data["master"]["status_counts"].get(status, 0)
        axes[1].barh(["统一总表"], [value], left=left, color=color, label=status)
        if value:
            axes[1].text(
                left + value / 2,
                0,
                str(value),
                ha="center",
                va="center",
                color="white" if value >= 2 else COLORS["dark"],
                fontsize=10,
            )
        left += value
    axes[1].set_xlim(0, data["master"]["total"])
    axes[1].set_xlabel(
        "因子数量\n红：终值阻断46 ｜ 橙：数据阻断2 ｜ 灰：标签阻断1 ｜ 蓝：WAIT_DATA 1",
        labelpad=8,
    )
    axes[1].set_title("50项统一总表：账户层没有发布新结果")
    fig.subplots_adjust(bottom=0.16)
    _style_axes(axes[1])
    axes[1].grid(axis="x", color=COLORS["grid"], linewidth=0.8)
    axes[1].grid(axis="y", visible=False)
    fig.suptitle("动态余额数据与统一因子状态", fontsize=15, y=1.01)
    fig.text(
        0.5,
        0.015,
        "动态余额保持WAIT_DATA；46项因回售、退市和违约回收未完整接线而阻断账户结果。",
        ha="center",
        color=COLORS["gray"],
        fontsize=9,
    )
    outputs["balance_status"] = _save_figure(
        fig, output_dir / "05_余额覆盖与因子状态.png"
    )

    return outputs


def _plotly_layout(fig: go.Figure, *, height: int = 360) -> None:
    fig.update_layout(
        height=height,
        margin=dict(l=55, r=30, t=45, b=55),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(
            family='"Microsoft YaHei", "PingFang SC", Arial, sans-serif',
            size=12,
            color=COLORS["dark"],
        ),
        hoverlabel=dict(font_size=12),
        legend=dict(orientation="h", yanchor="bottom", y=1.01, x=0),
    )
    fig.update_xaxes(gridcolor=COLORS["grid"], zerolinecolor=COLORS["gray"])
    fig.update_yaxes(gridcolor=COLORS["grid"], zerolinecolor=COLORS["gray"])


def _plotly_html(fig: go.Figure, div_id: str, include_js: bool) -> str:
    return fig.to_html(
        full_html=False,
        include_plotlyjs="inline" if include_js else False,
        config={
            "displayModeBar": False,
            "responsive": True,
            "scrollZoom": False,
        },
        div_id=div_id,
    )


def _build_plotly_figures(data: dict[str, Any]) -> list[tuple[str, str, go.Figure, str]]:
    a = data["attribution"]
    rate_fig = go.Figure(
        go.Bar(
            x=["未控制沪深300", "控制沪深300"],
            y=[
                a["naive_rate_effect_pp_per_10bp"],
                a["controlled_rate_effect_pp_per_10bp"],
            ],
            marker_color=[COLORS["amber"], COLORS["blue"]],
            text=[
                f"{a['naive_rate_effect_pp_per_10bp']:+.3f}",
                f"{a['controlled_rate_effect_pp_per_10bp']:+.3f}",
            ],
            textposition="outside",
            hovertemplate="%{x}<br>%{y:+.3f}个百分点 / 10bp<extra></extra>",
        )
    )
    rate_fig.update_layout(yaxis_title="转债指数收益变化（百分点 / 利率上行10bp）")
    _plotly_layout(rate_fig)

    monitor_rows = data["monitor"]["windows"]
    monitor_fig = go.Figure()
    monitor_fig.add_bar(
        name="主策略",
        x=[row["label"] for row in monitor_rows],
        y=[row["strategy_return_pct"] for row in monitor_rows],
        marker_color=COLORS["blue"],
        text=[f"{row['strategy_return_pct']:+.2f}%" for row in monitor_rows],
        textposition="outside",
    )
    monitor_fig.add_bar(
        name="中证转债指数",
        x=[row["label"] for row in monitor_rows],
        y=[row["benchmark_return_pct"] for row in monitor_rows],
        marker_color=COLORS["gray"],
        text=[f"{row['benchmark_return_pct']:+.2f}%" for row in monitor_rows],
        textposition="outside",
    )
    monitor_fig.add_scatter(
        name="几何超额",
        x=[row["label"] for row in monitor_rows],
        y=[row["excess_pct"] for row in monitor_rows],
        mode="lines+markers",
        line=dict(color=COLORS["coral"], width=2),
        marker=dict(size=8, symbol="diamond"),
        hovertemplate="%{x}<br>几何超额 %{y:+.2f}%<extra></extra>",
    )
    monitor_fig.update_layout(barmode="group", yaxis_title="区间收益（%）")
    _plotly_layout(monitor_fig)

    low_rows = data["low_premium"]["rows"]
    low_fig = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=("CAGR", "最大回撤", "年换手"),
        horizontal_spacing=0.12,
    )
    metrics = [
        ("cagr_pct", 1),
        ("max_drawdown_pct", 2),
        ("annual_turnover_pct", 3),
    ]
    for metric, col in metrics:
        low_fig.add_bar(
            x=[row["period"] for row in low_rows],
            y=[row["double_low"][metric] for row in low_rows],
            name="双低",
            marker_color=COLORS["blue"],
            legendgroup="baseline",
            showlegend=col == 1,
            hovertemplate="%{x}<br>双低 %{y:.2f}<extra></extra>",
            row=1,
            col=col,
        )
        low_fig.add_bar(
            x=[row["period"] for row in low_rows],
            y=[row["low_premium"][metric] for row in low_rows],
            name="纯低溢价",
            marker_color=COLORS["coral"],
            legendgroup="candidate",
            showlegend=col == 1,
            hovertemplate="%{x}<br>纯低溢价 %{y:.2f}<extra></extra>",
            row=1,
            col=col,
        )
    low_fig.update_layout(barmode="group")
    _plotly_layout(low_fig, height=390)

    selected = data["selected_factors"]
    ic_fig = go.Figure()
    ic_fig.add_bar(
        name="2023至2024历史验证",
        y=[row["label"] for row in selected],
        x=[row["validation_ic"] for row in selected],
        orientation="h",
        marker_color=COLORS["teal"],
        hovertemplate="%{y}<br>历史验证 IC %{x:.4f}<extra></extra>",
    )
    ic_fig.add_bar(
        name="2025+历史留出",
        y=[row["label"] for row in selected],
        x=[row["holdout_ic"] for row in selected],
        orientation="h",
        marker_color=COLORS["amber"],
        hovertemplate="%{y}<br>历史留出 IC %{x:.4f}<extra></extra>",
    )
    ic_fig.update_layout(
        barmode="group",
        xaxis_title="平均Rank IC",
        yaxis=dict(categoryorder="array", categoryarray=[row["label"] for row in selected][::-1]),
    )
    _plotly_layout(ic_fig, height=420)

    liquidity_fig = go.Figure()
    for index, row in enumerate(data["liquidity"]["rows"]):
        baseline = index == 0
        liquidity_fig.add_scatter(
            x=[abs(row["max_drawdown_pct"])],
            y=[row["cagr_pct"]],
            mode="markers+text",
            text=[row["short_label"]],
            textposition="top center",
            name=row["short_label"],
            marker=dict(
                size=15 if baseline else 11,
                color=COLORS["blue"] if baseline else COLORS["teal"],
                symbol="diamond" if baseline else "circle",
                line=dict(color="white", width=1),
            ),
            customdata=[
                [
                    row["sharpe"],
                    row["validation_sharpe"],
                    row["holdout_sharpe"],
                ]
            ],
            hovertemplate=(
                "%{text}<br>CAGR %{y:.2f}%<br>最大回撤 -%{x:.2f}%"
                "<br>全样本夏普 %{customdata[0]:.2f}"
                "<br>2023至2024夏普 %{customdata[1]:.2f}"
                "<br>2025+夏普 %{customdata[2]:.2f}<extra></extra>"
            ),
            showlegend=False,
        )
    liquidity_fig.update_layout(
        xaxis_title="最大回撤绝对值（%，越左越浅）",
        yaxis_title="全样本CAGR（%）",
    )
    _plotly_layout(liquidity_fig, height=430)

    coverage_rows = data["balance"]["coverage"]
    balance_fig = go.Figure(
        go.Bar(
            y=[row["label"] for row in coverage_rows],
            x=[row["value_pct"] for row in coverage_rows],
            orientation="h",
            marker_color=[
                COLORS["blue"],
                COLORS["teal"],
                COLORS["olive"],
                COLORS["amber"],
            ],
            text=[f"{row['value_pct']:.2f}%" for row in coverage_rows],
            textposition="outside",
            hovertemplate="%{y}<br>%{x:.2f}%<extra></extra>",
        )
    )
    balance_fig.add_vline(
        x=80,
        line_width=1,
        line_dash="dash",
        line_color=COLORS["red"],
        annotation_text="最低覆盖门槛80%",
        annotation_position="top right",
    )
    balance_fig.update_layout(
        xaxis_title="覆盖率（%）",
        xaxis_range=[75, 102],
        yaxis=dict(categoryorder="array", categoryarray=[row["label"] for row in coverage_rows][::-1]),
    )
    _plotly_layout(balance_fig)

    status_order = [
        "BLOCKED_TERMINAL_DATA",
        "BLOCKED_DATA",
        "BLOCKED_TERMINAL_LABEL",
        "WAIT_DATA",
    ]
    status_colors = [
        COLORS["red"],
        COLORS["amber"],
        COLORS["gray"],
        COLORS["blue"],
    ]
    status_fig = go.Figure()
    for status, color in zip(status_order, status_colors, strict=True):
        value = data["master"]["status_counts"].get(status, 0)
        status_fig.add_bar(
            y=["统一因子总表"],
            x=[value],
            orientation="h",
            name=status,
            marker_color=color,
            text=[str(value)],
            textposition="inside" if value > 1 else "outside",
            hovertemplate=f"{status}<br>{value}项<extra></extra>",
        )
    status_fig.update_layout(
        barmode="stack",
        xaxis_title="因子数量",
        xaxis_range=[0, data["master"]["total"] + 2],
    )
    _plotly_layout(status_fig, height=300)

    return [
        (
            "利率归因",
            "控制沪深300后，利率上行对转债指数的估计影响由正转负。",
            rate_fig,
            "rate-chart",
        ),
        (
            "固定窗口监控",
            "26周同时亏损和跑输，当前为WATCH / YELLOW；52周仍为正收益。",
            monitor_fig,
            "monitor-chart",
        ),
        (
            "纯低溢价的取舍",
            "近期收益更高，同时带来更深回撤和更高换手。图中为10bp历史研究口径。",
            low_fig,
            "low-premium-chart",
        ),
        (
            "重点因子的分阶段IC",
            "这是统一总表草稿中的横截面诊断，不是账户收益。2023至2024和2025+均非真正样本外。",
            ic_fig,
            "ic-chart",
        ),
        (
            "流动性组合的风险收益",
            "20bp历史研究代理口径。没有方案通过全部账户门槛。",
            liquidity_fig,
            "liquidity-chart",
        ),
        (
            "动态余额数据覆盖",
            "覆盖率达到基础门槛不等于数据可用。跨源冲突、异常区间和终值问题仍使因子保持WAIT_DATA。",
            balance_fig,
            "balance-chart",
        ),
        (
            "统一因子总表状态",
            "46项因终止券现金数据不完整而阻断账户结果；总表当前只能作为研究地图。",
            status_fig,
            "status-chart",
        ),
    ]


def render_html(data: dict[str, Any], output_path: Path) -> Path:
    """Render a standalone interactive meeting page."""

    output_path.parent.mkdir(parents=True, exist_ok=True)
    figures = _build_plotly_figures(data)
    sections = []
    for index, (title, note, figure, div_id) in enumerate(figures):
        plot = _plotly_html(figure, div_id, include_js=index == 0)
        sections.append(
            f"""
            <article class="chart-panel" role="img" aria-label="{html.escape(title)}">
              <div class="chart-heading">
                <h3>{html.escape(title)}</h3>
                <p>{html.escape(note)}</p>
              </div>
              {plot}
            </article>
            """
        )

    page = f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>可转债研究进度数据页 | {REPORT_DATE}</title>
  <style>
    :root {{
      --background: #f5f7f8;
      --surface: #ffffff;
      --foreground: #263238;
      --muted: #64727a;
      --border: #d9e0e4;
      --blue: {COLORS["blue"]};
      --teal: {COLORS["teal"]};
      --amber: {COLORS["amber"]};
      --red: {COLORS["red"]};
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      background: var(--background);
      color: var(--foreground);
      font-family: "Microsoft YaHei", "PingFang SC", Arial, sans-serif;
      letter-spacing: 0;
    }}
    .page {{
      width: min(1280px, calc(100% - 32px));
      margin: 0 auto;
      padding: 24px 0 40px;
    }}
    header {{
      padding: 4px 0 18px;
      border-bottom: 1px solid var(--border);
    }}
    h1 {{
      margin: 0 0 8px;
      font-size: 28px;
      font-weight: 500;
    }}
    header p, .source-note {{
      margin: 0;
      color: var(--muted);
      font-size: 13px;
    }}
    .status-grid {{
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 12px;
      margin: 18px 0 24px;
    }}
    .status-card {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 14px 16px;
      min-height: 104px;
    }}
    .status-label {{
      margin: 0 0 8px;
      color: var(--muted);
      font-size: 12px;
    }}
    .status-value {{
      margin: 0 0 6px;
      font-size: 24px;
      font-weight: 500;
    }}
    .status-detail {{
      margin: 0;
      color: var(--muted);
      font-size: 13px;
    }}
    .status-value.watch {{ color: var(--amber); }}
    .status-value.blocked {{ color: var(--red); }}
    .status-value.wait {{ color: var(--blue); }}
    .section-heading {{
      margin: 30px 0 10px;
    }}
    .section-heading h2 {{
      margin: 0 0 5px;
      font-size: 19px;
      font-weight: 500;
    }}
    .section-heading p {{
      margin: 0;
      color: var(--muted);
      font-size: 13px;
    }}
    .chart-grid {{
      display: grid;
      grid-template-columns: repeat(2, minmax(0, 1fr));
      gap: 14px;
    }}
    .chart-grid .wide {{
      grid-column: 1 / -1;
    }}
    .chart-panel {{
      background: var(--surface);
      border: 1px solid var(--border);
      border-radius: 6px;
      padding: 14px 12px 4px;
      min-width: 0;
    }}
    .chart-heading {{
      padding: 0 8px 2px;
    }}
    .chart-heading h3 {{
      margin: 0 0 5px;
      font-size: 15px;
      font-weight: 500;
    }}
    .chart-heading p {{
      margin: 0;
      color: var(--muted);
      font-size: 12px;
      min-height: 34px;
    }}
    .boundary {{
      margin-top: 24px;
      border-top: 1px solid var(--border);
      padding-top: 16px;
    }}
    .boundary h2 {{
      margin: 0 0 8px;
      font-size: 17px;
      font-weight: 500;
    }}
    .boundary ul {{
      margin: 0;
      padding-left: 20px;
      color: var(--muted);
      font-size: 13px;
    }}
    .boundary li {{ margin: 5px 0; }}
    footer {{
      margin-top: 24px;
      padding-top: 14px;
      border-top: 1px solid var(--border);
      color: var(--muted);
      font-size: 12px;
    }}
    @media (max-width: 860px) {{
      .page {{ width: min(100% - 20px, 760px); padding-top: 16px; }}
      h1 {{ font-size: 23px; }}
      .status-grid, .chart-grid {{ grid-template-columns: 1fr; }}
      .chart-grid .wide {{ grid-column: auto; }}
      .chart-heading p {{ min-height: 0; }}
    }}
  </style>
</head>
<body>
  <main class="page">
    <header>
      <h1>可转债策略研究进度</h1>
      <p>组会数据页 · 数据截止2026-07-24 · 生成日期{REPORT_DATE}</p>
    </header>

    <section class="status-grid" aria-label="当前研究状态">
      <article class="status-card">
        <p class="status-label">主策略固定窗口</p>
        <p class="status-value watch">WATCH / YELLOW</p>
        <p class="status-detail">26周亏损并小幅跑输，规则保持冻结。</p>
      </article>
      <article class="status-card">
        <p class="status-label">新因子账户晋级</p>
        <p class="status-value blocked">0 / 6</p>
        <p class="status-detail">两项通过IC，六个固定账户方案均未完全过关。</p>
      </article>
      <article class="status-card">
        <p class="status-label">动态余额因子</p>
        <p class="status-value wait">WAIT_DATA</p>
        <p class="status-detail">不使用不完整余额数据，不发布正式IC或回测。</p>
      </article>
    </section>

    <section>
      <div class="section-heading">
        <h2>主策略为什么变弱</h2>
        <p>利率不是主要解释，近期核心问题是上涨捕捉不足。</p>
      </div>
      <div class="chart-grid">
        {sections[0]}
        {sections[1]}
      </div>
    </section>

    <section>
      <div class="section-heading">
        <h2>替代方案为什么没有直接采用</h2>
        <p>纯低溢价补到了近期收益，但风险和真实执行成本同时上升。</p>
      </div>
      <div class="chart-grid">
        <div class="wide">{sections[2]}</div>
      </div>
    </section>

    <section>
      <div class="section-heading">
        <h2>因子研究做到哪里</h2>
        <p>IC只回答排序信息，不能替代含终值、成本和成交约束的账户检验。</p>
      </div>
      <div class="chart-grid">
        {sections[3]}
        {sections[4]}
      </div>
    </section>

    <section>
      <div class="section-heading">
        <h2>当前真正的阻塞项</h2>
        <p>覆盖率并不是唯一门槛，数据异常和终止券现金仍需要完成核验。</p>
      </div>
      <div class="chart-grid">
        {sections[5]}
        {sections[6]}
      </div>
    </section>

    <section class="boundary">
      <h2>阅读边界</h2>
      <ul>
        <li>20bp流动性组合为历史缺价敏感性代理，不是现实可成交业绩。</li>
        <li>统一总表中的账户结果因回售、退市和违约回收不完整而阻断。</li>
        <li>2023至2024为历史验证，2025+为历史留出，都不是真正样本外。</li>
        <li>动态余额保持WAIT_DATA，没有使用暂停中的异常审计产物计算因子。</li>
      </ul>
    </section>

    <footer>
      来源：利率归因、主策略固定窗口、纯低溢价消融、流动性组合、统一因子总表及余额覆盖审计的本地结构化报告。
    </footer>
  </main>
</body>
</html>
"""
    output_path.write_text(page, encoding="utf-8")
    return output_path


def run(
    *,
    repo_root: Path = REPO_ROOT,
    assets_dir: Path = DEFAULT_ASSETS_DIR,
    html_path: Path = DEFAULT_HTML_PATH,
) -> dict[str, Path]:
    data = load_meeting_data(repo_root)
    outputs = render_static_charts(data, assets_dir)
    outputs["html"] = render_html(data, html_path)
    return outputs


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--assets-dir", type=Path, default=DEFAULT_ASSETS_DIR)
    parser.add_argument("--html", type=Path, default=DEFAULT_HTML_PATH)
    args = parser.parse_args()
    outputs = run(assets_dir=args.assets_dir, html_path=args.html)
    for name, path in outputs.items():
        print(f"{name}: {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
