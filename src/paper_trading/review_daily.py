"""模拟盘日终复盘与持仓更新。

用法（仓库根）：
    python -m src.paper_trading.review_daily --date 2026-06-03 --strategy baseline_buffer
    python -m src.paper_trading.review_daily --date 2026-06-03 --strategy layered_vol18_floor70
    python -m src.paper_trading.review_daily --date 2026-06-03 --strategy baseline_buffer --assume-paper-filled

真实模拟盘时，把成交记录追加到 data/paper/trades.csv；没有真实成交时，
--assume-paper-filled 会按计划价做纸面成交，用于验证复盘链路。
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
from src.paper_trading.generate_signals import (
    PAPER_DIR,
    POSITION_COLUMNS,
    POSITIONS_PATH,
    TRADE_COLUMNS,
    TRADES_PATH,
    _ensure_journals,
)

FILLED_STATUSES = {"FILLED", "PARTIAL"}
SKIPPED_STATUSES = {"SKIPPED", "CANCELLED", "FAILED"}


def run(strategy: str, date: str | None = None, assume_paper_filled: bool = False,
        update_positions: bool = False) -> dict[str, Path]:
    ensure_dirs()
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    _ensure_journals()

    signal_date = _choose_date(date)
    day_dir = PAPER_DIR / signal_date / strategy
    orders_path = day_dir / "orders.csv"
    if not orders_path.exists():
        raise FileNotFoundError(f"未找到订单文件：{orders_path}，请先运行 generate_signals。")

    orders = pd.read_csv(orders_path, dtype={"bond_code": str})
    trades = _load_trades(signal_date, strategy, orders, assume_paper_filled)
    review = _merge_orders_trades(orders, trades)
    positions_after = _positions_after(orders, review)
    charts = _plot_review(signal_date, strategy, review, day_dir)

    day_dir.mkdir(parents=True, exist_ok=True)
    review_path = day_dir / "review.md"
    positions_after_path = day_dir / "positions_after.csv"
    report_path = REPORTS_DIR / f"paper_daily_{signal_date}_{strategy}.md"
    positions_after.to_csv(positions_after_path, index=False, encoding="utf-8-sig")

    if update_positions:
        _save_positions(strategy, positions_after)

    report = _render_report(signal_date, strategy, orders, review, positions_after,
                            assume_paper_filled, update_positions, positions_after_path, charts)
    review_path.write_text(report, encoding="utf-8")
    report_path.write_text(report, encoding="utf-8")
    print(f"[paper_review] review: {review_path}")
    print(f"[paper_review] report: {report_path}")
    if update_positions:
        print(f"[paper_review] positions updated: {POSITIONS_PATH}")
    return {"review": review_path, "report": report_path, "positions_after": positions_after_path}


def _save_positions(strategy: str, positions_after: pd.DataFrame) -> None:
    current = pd.read_csv(POSITIONS_PATH, dtype={"bond_code": str})
    if not current.empty and "strategy" in current.columns:
        current = current[current["strategy"].astype(str) != strategy]
    merged = pd.concat([current, positions_after], ignore_index=True)
    merged = merged.reindex(columns=POSITION_COLUMNS)
    # 先写临时文件再原子替换：写入中途崩溃不会留下半截的 positions.csv
    tmp = POSITIONS_PATH.with_suffix(".tmp")
    merged.to_csv(tmp, index=False, encoding="utf-8-sig")
    tmp.replace(POSITIONS_PATH)


def _choose_date(date: str | None) -> str:
    if date:
        return pd.Timestamp(date).date().isoformat()
    # 只认能解析成日期的目录：data/paper 下还有 weekly/ 等非日期目录，
    # 'weekly' 按字典序排在所有 '2026-*' 之后，裸排序会恒选中它然后报错
    days = []
    for p in PAPER_DIR.iterdir():
        if not p.is_dir():
            continue
        try:
            days.append(pd.Timestamp(p.name).date().isoformat())
        except ValueError:
            continue
    if not days:
        raise FileNotFoundError("data/paper 下没有信号目录，请先运行 generate_signals。")
    return sorted(days)[-1]


def _load_trades(signal_date: str, strategy: str, orders: pd.DataFrame,
                 assume_paper_filled: bool) -> pd.DataFrame:
    if assume_paper_filled:
        rows = []
        for _, r in orders[orders["action"].isin(["BUY", "SELL"])].iterrows():
            rows.append({
                "order_id": r["order_id"],
                "signal_date": signal_date,
                "execution_date": signal_date,
                "strategy": strategy,
                "bond_code": r["bond_code"],
                "bond_name": r.get("bond_name", ""),
                "action": r["action"],
                "planned_price": r.get("planned_price", ""),
                "actual_price": r.get("planned_price", ""),
                "planned_amount": r.get("planned_amount", ""),
                "actual_amount": r.get("planned_amount", ""),
                "status": "FILLED",
                "reason": "paper_fill",
                "slippage_bp": 0.0,
                "notes": "",
            })
        return pd.DataFrame(rows, columns=TRADE_COLUMNS)

    trades = pd.read_csv(TRADES_PATH, dtype={"bond_code": str, "order_id": str})
    if trades.empty:
        return pd.DataFrame(columns=TRADE_COLUMNS)
    trades["signal_date"] = trades["signal_date"].astype(str)
    trades["strategy"] = trades["strategy"].astype(str)
    out = trades[(trades["signal_date"] == signal_date) & (trades["strategy"] == strategy)].copy()
    return out.reindex(columns=TRADE_COLUMNS)


def _merge_orders_trades(orders: pd.DataFrame, trades: pd.DataFrame) -> pd.DataFrame:
    trades = trades.copy()
    if not trades.empty:
        trades = _aggregate_duplicate_orders(trades)
        trades["status"] = trades["status"].fillna("PLANNED").astype(str).str.upper()
        trades["slippage_bp_calc"] = trades.apply(_slippage_bp, axis=1)
    else:
        trades["order_id"] = []
        trades["status"] = []
        trades["slippage_bp_calc"] = []

    cols = ["order_id", "execution_date", "actual_price", "actual_amount",
            "status", "reason", "slippage_bp", "slippage_bp_calc", "notes"]
    merged = orders.merge(trades[[c for c in cols if c in trades.columns]], on="order_id", how="left")
    merged["status"] = merged["status"].fillna(
        merged["action"].map({"HOLD": "HOLD"}).fillna("PLANNED")
    )
    merged["slippage_bp_final"] = pd.to_numeric(merged.get("slippage_bp"), errors="coerce")
    merged["slippage_bp_final"] = merged["slippage_bp_final"].fillna(
        pd.to_numeric(merged.get("slippage_bp_calc"), errors="coerce")
    )
    return merged


def _aggregate_duplicate_orders(trades: pd.DataFrame) -> pd.DataFrame:
    """同一 order_id 多行成交（如分两笔记录部分成交）合并成一行。

    不合并的话 left merge 会扇出：positions.csv 写入重复券行、仓位被重复计算。
    合并口径：actual_amount 求和；actual_price 按金额加权（缺金额时取末笔）；
    status 有 FILLED 取 FILLED，否则取末笔；其余字段取末笔。
    """
    if "order_id" not in trades.columns or not trades["order_id"].duplicated().any():
        return trades
    dups = trades[trades["order_id"].duplicated(keep=False)]["order_id"].nunique()
    print(f"[paper_review] 提醒：trades.csv 有 {dups} 个 order_id 出现多行成交记录，"
          "已按金额合并（actual_amount 求和、actual_price 加权）")

    def _agg(g: pd.DataFrame) -> pd.Series:
        row = g.iloc[-1].copy()
        amt = pd.to_numeric(g["actual_amount"], errors="coerce")
        px = pd.to_numeric(g["actual_price"], errors="coerce")
        if amt.notna().any():
            row["actual_amount"] = float(amt.fillna(0.0).sum())
            ok = amt.notna() & px.notna()
            if ok.any() and float(amt[ok].sum()) > 0:
                row["actual_price"] = float((px[ok] * amt[ok]).sum() / amt[ok].sum())
        status = g["status"].astype(str).str.upper()
        if (status == "FILLED").any():
            row["status"] = "FILLED"
        return row

    out = trades.groupby("order_id", as_index=False, sort=False).apply(_agg)
    return out.reset_index(drop=True)


def _slippage_bp(row: pd.Series) -> float | None:
    planned = _to_float(row.get("planned_price"))
    actual = _to_float(row.get("actual_price"))
    if planned is None or actual is None or planned <= 0:
        return None
    if str(row.get("action", "")).upper() == "SELL":
        return round((planned - actual) / planned * 10000, 2)
    return round((actual - planned) / planned * 10000, 2)


def _positions_after(orders: pd.DataFrame, review: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for _, r in review.iterrows():
        cw = _to_float(r.get("current_weight")) or 0.0
        tw = _to_float(r.get("target_weight")) or 0.0
        status = str(r.get("status", "PLANNED")).upper()
        if status in FILLED_STATUSES:
            fill_ratio = _fill_ratio(r)
            new_weight = cw + (tw - cw) * fill_ratio
        else:
            # HOLD 与未成交（PLANNED/SKIPPED 等）都保持当前权重：没发生的交易
            # 不能把权重悄悄挪到目标值
            new_weight = cw
        if abs(new_weight) <= 1e-8:
            continue
        rows.append({
            "strategy": r["strategy"],
            "bond_code": r["bond_code"],
            "current_weight": round(new_weight, 6),
            "target_weight": round(tw, 6),
            "shares": "",
            "last_price": r.get("actual_price") if pd.notna(r.get("actual_price")) else r.get("planned_price", ""),
            "updated_at": dt.date.today().isoformat(),
        })
    return pd.DataFrame(rows, columns=POSITION_COLUMNS)


def _plot_review(signal_date: str, strategy: str, review: pd.DataFrame, day_dir: Path) -> dict[str, Path]:
    day_dir.mkdir(parents=True, exist_ok=True)
    charts: dict[str, Path] = {}

    actionable = review[review["action"].isin(["BUY", "SELL"])].copy()
    if not actionable.empty:
        action_amount = actionable.groupby("action")["planned_amount"].apply(
            lambda s: pd.to_numeric(s, errors="coerce").abs().sum()
        )
        fig, ax = plt.subplots(figsize=(6.2, 4.0))
        action_amount.reindex(["BUY", "SELL"]).fillna(0.0).plot(kind="bar", ax=ax, color=["#3b82f6", "#ef4444"])
        ax.set_title("Planned Trade Amount")
        ax.set_ylabel("Amount")
        ax.set_xlabel("")
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        path = day_dir / "trade_amount.png"
        fig.savefig(path, dpi=140)
        plt.close(fig)
        charts["trade_amount"] = path

    status_counts = review["status"].astype(str).str.upper().value_counts()
    if not status_counts.empty:
        fig, ax = plt.subplots(figsize=(6.2, 4.0))
        status_counts.plot(kind="bar", ax=ax, color="#64748b")
        ax.set_title("Order Status")
        ax.set_ylabel("Count")
        ax.set_xlabel("")
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        path = day_dir / "order_status.png"
        fig.savefig(path, dpi=140)
        plt.close(fig)
        charts["order_status"] = path

    slip = pd.to_numeric(review.get("slippage_bp_final"), errors="coerce").dropna()
    if len(slip):
        fig, ax = plt.subplots(figsize=(6.2, 4.0))
        slip.plot(kind="hist", bins=min(12, max(4, len(slip))), ax=ax, color="#22c55e", edgecolor="black")
        ax.set_title("Slippage Distribution")
        ax.set_xlabel("bp")
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        path = day_dir / "slippage.png"
        fig.savefig(path, dpi=140)
        plt.close(fig)
        charts["slippage"] = path

    return charts


def _fill_ratio(row: pd.Series) -> float:
    planned = abs(_to_float(row.get("planned_amount")) or 0.0)
    actual = abs(_to_float(row.get("actual_amount")) or 0.0)
    if planned <= 0:
        return 1.0
    if actual <= 0:
        status = str(row.get("status", "")).upper()
        if status == "PARTIAL":
            # PARTIAL 却没填 actual_amount 是矛盾数据：按未成交处理并提醒补录。
            # 不能默认全额成交——那会把部分成交伪装成到位，悄悄污染持仓权重。
            print(f"[paper_review] 警告：订单 {row.get('order_id', '?')} 状态 PARTIAL "
                  f"但缺 actual_amount，本次按未成交处理，请补录成交金额后重跑复盘")
            return 0.0
        return 1.0  # FILLED 缺金额：纸面口径按计划全额成交
    return max(0.0, min(actual / planned, 1.0))


def _to_float(value) -> float | None:
    if value is None or pd.isna(value) or value == "":
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _render_report(signal_date: str, strategy: str, orders: pd.DataFrame, review: pd.DataFrame,
                   positions_after: pd.DataFrame, assume_paper_filled: bool,
                   update_positions: bool, positions_after_path: Path,
                   charts: dict[str, Path]) -> str:
    actionable = review[review["action"].isin(["BUY", "SELL"])]
    filled = actionable[actionable["status"].isin(FILLED_STATUSES)]
    skipped = actionable[actionable["status"].isin(SKIPPED_STATUSES)]
    planned = actionable[actionable["status"] == "PLANNED"]
    slip = filled["slippage_bp_final"].dropna()
    planned_turnover = abs(pd.to_numeric(orders["trade_weight"], errors="coerce").fillna(0)).sum()
    target_exposure = positions_after["current_weight"].sum() if not positions_after.empty else 0.0

    lines = [f"# 模拟盘日终复盘：{strategy}\n"]
    lines.append(f"信号日期：{signal_date}")
    lines.append(f"成交口径：{'纸面按计划价成交' if assume_paper_filled else '读取 data/paper/trades.csv'}")
    lines.append(f"是否更新 positions.csv：{'是' if update_positions else '否'}\n")

    lines.append("## 摘要")
    lines.append(f"- 订单数：{len(orders)}，需交易：{len(actionable)}")
    lines.append(f"- 已成交：{len(filled)}，未成交/放弃：{len(skipped)}，仍待处理：{len(planned)}")
    lines.append(f"- 计划换手（买+卖合计）：{planned_turnover:.2%}")
    lines.append(f"- 复盘后目标仓位：{target_exposure:.2%}，现金：{max(0.0, 1.0 - target_exposure):.2%}")
    if len(slip):
        lines.append(f"- 平均滑点：{slip.mean():.2f}bp，最大不利滑点：{slip.max():.2f}bp")
    else:
        lines.append("- 平均滑点：暂无有效成交价")
    lines.append("")

    if len(skipped):
        lines.append("## 未成交/放弃")
        cols = ["bond_code", "bond_name", "action", "planned_amount", "status", "reason"]
        lines.append(skipped[[c for c in cols if c in skipped.columns]].to_markdown(index=False))
        lines.append("")

    if charts:
        lines.append("## 图表")
        for name, path in charts.items():
            lines.append(f"- {name}: `{path}`")
        lines.append("")

    lines.append("## 持仓文件")
    lines.append(f"- 本次复盘持仓快照：{positions_after_path}")
    lines.append(f"- 总持仓文件：{POSITIONS_PATH}")
    lines.append(f"- 总成交日志：{TRADES_PATH}")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--strategy", default="baseline_buffer",
                        choices=["baseline_buffer", "layered_ma60", "layered_vol18_floor70",
                                 "rp_three", "dl_rp_blend"])
    parser.add_argument("--date", default=None)
    parser.add_argument("--assume-paper-filled", action="store_true")
    parser.add_argument("--update-positions", action="store_true")
    args = parser.parse_args()
    run(strategy=args.strategy, date=args.date, assume_paper_filled=args.assume_paper_filled,
        update_positions=args.update_positions)


if __name__ == "__main__":
    main()
