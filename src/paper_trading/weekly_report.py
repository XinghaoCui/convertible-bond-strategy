"""纸面模拟周报生成器。

用法（仓库根）：
    python -m src.paper_trading.weekly_report
    python -m src.paper_trading.weekly_report --start 2026-06-03 --end 2026-06-07

周报只汇总本地 data/paper 台账，不连接券商、不真实下单。
"""
from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.config import REPORTS_DIR, ensure_dirs
from src.paper_trading.generate_signals import PAPER_DIR, TRADES_PATH
from src.paper_trading.run_daily import DEFAULT_STRATEGIES

FILLED_STATUSES = {"FILLED", "PARTIAL"}
SKIPPED_STATUSES = {"SKIPPED", "CANCELLED", "FAILED"}


def run(start: str | None = None, end: str | None = None, last_days: int = 7,
        strategies: list[str] | None = None) -> dict[str, Path]:
    ensure_dirs()
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    strategies = strategies or list(DEFAULT_STRATEGIES)
    available = _available_dates()
    if not available:
        raise FileNotFoundError("data/paper 下没有日期目录，请先运行每日模拟流程。")

    end_date = pd.Timestamp(end).date() if end else available[-1]
    start_date = pd.Timestamp(start).date() if start else end_date - dt.timedelta(days=last_days - 1)
    trade_log = _load_trade_log()
    rows = []
    status_rows = []

    for day in available:
        if day < start_date or day > end_date:
            continue
        for strategy in strategies:
            order_path = PAPER_DIR / day.isoformat() / strategy / "orders.csv"
            if not order_path.exists():
                continue
            row, statuses = _strategy_day(day, strategy, order_path, trade_log)
            rows.append(row)
            status_rows.extend(statuses)

    if not rows:
        raise FileNotFoundError(f"{start_date} 至 {end_date} 没有可汇总的模拟盘订单。")

    out_dir = PAPER_DIR / "weekly" / f"{start_date}_{end_date}"
    out_dir.mkdir(parents=True, exist_ok=True)
    charts = _plot_weekly(rows, status_rows, out_dir)
    report = _render_report(start_date, end_date, strategies, rows, status_rows, charts)
    report_path = out_dir / "weekly_report.md"
    mirror_path = REPORTS_DIR / f"paper_weekly_{start_date}_{end_date}.md"
    report_path.write_text(report, encoding="utf-8")
    mirror_path.write_text(report, encoding="utf-8")
    print(f"[paper_weekly] report: {report_path}")
    print(f"[paper_weekly] mirror: {mirror_path}")
    return {"report": report_path, "mirror": mirror_path, **charts}


def _available_dates() -> list[dt.date]:
    out = []
    if not PAPER_DIR.exists():
        return out
    for path in PAPER_DIR.iterdir():
        if not path.is_dir():
            continue
        try:
            out.append(pd.Timestamp(path.name).date())
        except ValueError:
            continue
    return sorted(out)


def _load_trade_log() -> pd.DataFrame:
    if not TRADES_PATH.exists():
        return pd.DataFrame()
    df = pd.read_csv(TRADES_PATH, dtype={"bond_code": str, "order_id": str})
    if df.empty:
        return df
    df["signal_date"] = df["signal_date"].astype(str)
    df["strategy"] = df["strategy"].astype(str)
    return df


def _strategy_day(day: dt.date, strategy: str, order_path: Path,
                  trade_log: pd.DataFrame) -> tuple[dict, list[dict]]:
    orders = pd.read_csv(order_path, dtype={"bond_code": str})
    actions = orders["action"].astype(str).str.upper()
    trade_weight = pd.to_numeric(orders.get("trade_weight"), errors="coerce").fillna(0.0)
    planned_amount = pd.to_numeric(orders.get("planned_amount"), errors="coerce").fillna(0.0)
    target_weight = pd.to_numeric(orders.get("target_weight"), errors="coerce").fillna(0.0)
    actionable = actions.isin(["BUY", "SELL"])
    trades = _trades_for_day(trade_log, day, strategy)
    status_counts = _status_counts(day, strategy, trades, int(actionable.sum()), order_path)
    slip = _slippage_series(trades)
    status_note = _status_note(status_counts)
    row = {
        "signal_date": day.isoformat(),
        "strategy": strategy,
        "order_count": int(len(orders)),
        "buy_count": int((actions == "BUY").sum()),
        "sell_count": int((actions == "SELL").sum()),
        "hold_count": int((actions == "HOLD").sum()),
        "planned_turnover": float(trade_weight.abs().sum()),
        "buy_amount": float(planned_amount[actions == "BUY"].sum()),
        "sell_amount": float(planned_amount[actions == "SELL"].sum()),
        "target_exposure": float(target_weight[target_weight > 0].sum()),
        "filled_count": int(status_counts.get("FILLED", 0) + status_counts.get("PARTIAL", 0)),
        "skipped_count": int(sum(status_counts.get(s, 0) for s in SKIPPED_STATUSES)),
        "avg_slippage_bp": float(slip.mean()) if len(slip) else pd.NA,
        "median_slippage_bp": float(slip.median()) if len(slip) else pd.NA,
        "worst_slippage_bp": float(slip.max()) if len(slip) else pd.NA,
        "status_note": status_note,
        "orders": order_path,
    }
    status_rows = [
        {"signal_date": day.isoformat(), "strategy": strategy, "status": status, "count": count}
        for status, count in status_counts.items()
    ]
    return row, status_rows


def _trades_for_day(trade_log: pd.DataFrame, day: dt.date, strategy: str) -> pd.DataFrame:
    if trade_log.empty:
        return pd.DataFrame()
    return trade_log[
        (trade_log["signal_date"] == day.isoformat())
        & (trade_log["strategy"] == strategy)
    ].copy()


def _status_counts(day: dt.date, strategy: str, trades: pd.DataFrame,
                   actionable_count: int, order_path: Path) -> dict[str, int]:
    if not trades.empty and "status" in trades.columns:
        return trades["status"].fillna("PLANNED").astype(str).str.upper().value_counts().to_dict()
    review_path = order_path.parent / "review.md"
    if review_path.exists() and actionable_count:
        return {"REVIEW_ONLY": actionable_count}
    if actionable_count:
        return {"NO_TRADE_LOG": actionable_count}
    return {"NO_ACTION": 1}


def _slippage_series(trades: pd.DataFrame) -> pd.Series:
    if trades.empty:
        return pd.Series(dtype=float)
    if "status" in trades:
        status = trades["status"].fillna("").astype(str).str.upper()
        trades = trades[status.eq("") | status.isin(["FILLED", "PARTIAL"])].copy()
    if trades.empty:
        return pd.Series(dtype=float)
    manual = pd.to_numeric(trades.get("slippage_bp"), errors="coerce")
    calc = trades.apply(_calc_slippage_bp, axis=1) if len(trades) else pd.Series(dtype=float)
    return manual.fillna(calc).dropna()


def _calc_slippage_bp(row: pd.Series) -> float | None:
    planned = _to_float(row.get("planned_price"))
    actual = _to_float(row.get("actual_price"))
    if planned is None or actual is None or planned <= 0:
        return None
    if str(row.get("action", "")).upper() == "SELL":
        return round((planned - actual) / planned * 10000, 2)
    return round((actual - planned) / planned * 10000, 2)


def _to_float(value) -> float | None:
    if value is None or pd.isna(value) or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _status_note(status_counts: dict[str, int]) -> str:
    if "NO_TRADE_LOG" in status_counts:
        return "待补成交日志"
    if "REVIEW_ONLY" in status_counts:
        return "已复盘，未写入成交总账"
    if "NO_ACTION" in status_counts:
        return "无调仓"
    return ", ".join(f"{k}:{v}" for k, v in sorted(status_counts.items()))


def _plot_weekly(rows: list[dict], status_rows: list[dict], out_dir: Path) -> dict[str, Path]:
    df = pd.DataFrame(rows)
    charts: dict[str, Path] = {}

    pivot = df.pivot_table(index="signal_date", columns="strategy", values="planned_turnover", aggfunc="sum")
    fig, ax = plt.subplots(figsize=(8.0, 4.4))
    (pivot * 100).plot(kind="bar", ax=ax)
    ax.set_title("Weekly Planned Turnover")
    ax.set_ylabel("turnover %")
    ax.set_xlabel("")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path = out_dir / "weekly_turnover.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    charts["weekly_turnover"] = path

    amount = df.groupby("strategy")[["buy_amount", "sell_amount"]].sum()
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    amount.plot(kind="bar", ax=ax, color=["#3b82f6", "#ef4444"])
    ax.set_title("Weekly Planned Trade Amount")
    ax.set_ylabel("amount")
    ax.set_xlabel("")
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path = out_dir / "weekly_trade_amount.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    charts["weekly_trade_amount"] = path

    if status_rows:
        status_df = pd.DataFrame(status_rows)
        status_pivot = status_df.pivot_table(index="strategy", columns="status", values="count",
                                             aggfunc="sum", fill_value=0)
        fig, ax = plt.subplots(figsize=(8.0, 4.4))
        status_pivot.plot(kind="bar", stacked=True, ax=ax)
        ax.set_title("Weekly Order Status")
        ax.set_ylabel("count")
        ax.set_xlabel("")
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        path = out_dir / "weekly_order_status.png"
        fig.savefig(path, dpi=140)
        plt.close(fig)
        charts["weekly_order_status"] = path

    slip_df = df.dropna(subset=["avg_slippage_bp"])
    if not slip_df.empty:
        slip_pivot = slip_df.pivot_table(index="signal_date", columns="strategy",
                                         values="avg_slippage_bp", aggfunc="mean")
        fig, ax = plt.subplots(figsize=(8.0, 4.4))
        slip_pivot.plot(kind="line", marker="o", ax=ax)
        ax.set_title("Weekly Average Slippage")
        ax.set_ylabel("bp")
        ax.set_xlabel("")
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        path = out_dir / "weekly_slippage.png"
        fig.savefig(path, dpi=140)
        plt.close(fig)
        charts["weekly_slippage"] = path

    return charts


def _render_report(start_date: dt.date, end_date: dt.date, strategies: list[str],
                   rows: list[dict], status_rows: list[dict],
                   charts: dict[str, Path]) -> str:
    df = pd.DataFrame(rows)
    display = df[[
        "signal_date", "strategy", "order_count", "buy_count", "sell_count",
        "planned_turnover", "target_exposure", "filled_count", "skipped_count",
        "median_slippage_bp", "avg_slippage_bp", "worst_slippage_bp", "status_note",
    ]].copy()
    display["planned_turnover"] = display["planned_turnover"].map(lambda x: f"{x:.2%}")
    display["target_exposure"] = display["target_exposure"].map(lambda x: f"{x:.2%}")
    display["median_slippage_bp"] = display["median_slippage_bp"].map(_format_optional_bp)
    display["avg_slippage_bp"] = display["avg_slippage_bp"].map(_format_optional_bp)
    display["worst_slippage_bp"] = display["worst_slippage_bp"].map(_format_optional_bp)

    lines = [f"# 纸面模拟周报：{start_date} 至 {end_date}\n"]
    lines.append("本报告由 `src.paper_trading.weekly_report` 生成，用于实盘前执行验证，不代表实盘结论。")
    lines.append(f"跟踪策略：{', '.join(strategies)}")
    lines.append(f"覆盖信号日：{df['signal_date'].nunique()} 个")
    lines.append(f"记录行数：{len(df)}\n")

    lines.append("## 本周观察")
    total_turnover = df.groupby("strategy")["planned_turnover"].sum()
    for strategy, value in total_turnover.items():
        lines.append(f"- {strategy}：累计计划换手（买+卖合计） {value:.2%}")
    no_log = sum(1 for r in status_rows if r["status"] == "NO_TRADE_LOG")
    review_only = sum(1 for r in status_rows if r["status"] == "REVIEW_ONLY")
    if no_log:
        lines.append(f"- 有 {no_log} 组策略日仍待补成交总账。")
    if review_only:
        lines.append(f"- 有 {review_only} 组策略日已复盘，但成交没有写入 `data/paper/trades.csv`。")
    lines.append("")

    lines.append("## 策略日汇总")
    lines.append(display.to_markdown(index=False))
    lines.append("")

    if charts:
        lines.append("## 图表")
        for name, chart_path in charts.items():
            lines.append(f"- {name}: `{chart_path}`")
        lines.append("")

    lines.append("## 口径提醒")
    lines.append("- `NO_TRADE_LOG` 表示有调仓订单，但还没有在成交总账中记录处理结果。")
    lines.append("- `REVIEW_ONLY` 表示已经生成日终复盘，但复盘使用的可能是纸面成交口径。")
    lines.append("- 周报重点看换手、滑点、未成交和执行记录完整性，不用于单独判断策略优劣。")
    return "\n".join(lines)


def _format_optional_bp(value) -> str:
    if pd.isna(value):
        return ""
    return f"{float(value):.2f}"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", default=None)
    parser.add_argument("--end", default=None)
    parser.add_argument("--last-days", default=7, type=int)
    parser.add_argument("--strategies", nargs="+", default=list(DEFAULT_STRATEGIES),
                        choices=["baseline_buffer", "layered_ma60", "layered_vol18_floor70",
                                 "rp_three", "dl_dv_blend"])
    args = parser.parse_args()
    run(start=args.start, end=args.end, last_days=args.last_days, strategies=args.strategies)


if __name__ == "__main__":
    main()
