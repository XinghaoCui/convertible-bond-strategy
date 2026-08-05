"""纸面模拟每日流程入口。

用法（仓库根）：
    python -m src.paper_trading.run_daily
    python -m src.paper_trading.run_daily --assume-paper-filled
    python -m src.paper_trading.run_daily --assume-paper-filled --update-positions

本脚本每日更新账户、信号资料和复盘，但可执行订单只在每周最后交易日冻结，
与主策略周度回测同频。不连接券商、不真实下单。
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.config import REPORTS_DIR, ensure_dirs
from src.paper_trading import generate_signals, review_daily
from src.paper_trading.generate_signals import PAPER_DIR

DEFAULT_STRATEGIES = ("baseline_buffer", "layered_vol18_floor70", "rp_three", "dl_dv_blend")


def _mark_realistic_accounts(as_of: str | None = None) -> None:
    """先应用已确认公司行为并盯市，让本轮信号读取最新实际账户状态。"""
    try:
        from src.paper_trading import realistic_account

        if realistic_account.is_initialized():
            realistic_account.snapshot_from_panel(as_of=as_of)
    except Exception as exc:  # noqa: BLE001 - legacy daily report remains available
        print(f"[paper_daily] 现实账户收盘盯市失败，继续生成旧日报：{exc!r}")


def run(strategies: list[str] | None = None, capital: float = 100_000.0,
        date: str | None = None, fresh_start: bool = False,
        skip_review: bool = False, assume_paper_filled: bool = False,
        update_positions: bool = False, build_dashboard: bool = True) -> dict[str, Path]:
    ensure_dirs()
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    strategies = strategies or list(DEFAULT_STRATEGIES)
    _mark_realistic_accounts(date)

    rows = []
    for strategy in strategies:
        signal_paths = generate_signals.run(
            strategy=strategy,
            capital=capital,
            date=date,
            fresh_start=fresh_start,
            weekly_only=True,
        )
        signal_date = signal_paths["orders"].parent.parent.name
        review_paths: dict[str, Path] = {}
        if not skip_review:
            review_paths = review_daily.run(
                strategy=strategy,
                date=signal_date,
                assume_paper_filled=assume_paper_filled,
                update_positions=update_positions,
            )
        rows.append(_strategy_row(strategy, signal_date, signal_paths, review_paths))

    summary_date = max(r["signal_date"] for r in rows)
    out_dir = PAPER_DIR / summary_date
    out_dir.mkdir(parents=True, exist_ok=True)
    charts = _plot_daily(rows, out_dir)
    summary = _render_summary(rows, charts, skip_review, assume_paper_filled, update_positions)

    summary_path = out_dir / "daily_run.md"
    report_path = REPORTS_DIR / f"paper_daily_run_{summary_date}.md"
    summary_path.write_text(summary, encoding="utf-8")
    report_path.write_text(summary, encoding="utf-8")
    print(f"[paper_daily] summary: {summary_path}")
    print(f"[paper_daily] report: {report_path}")
    dashboard_path = _maybe_build_dashboard(enabled=build_dashboard)
    result = {"summary": summary_path, "report": report_path, **charts}
    if dashboard_path:
        result["dashboard"] = Path(dashboard_path)
    return result


def _render_regime_section(snapshot: dict | None) -> str:
    """把 regime 灯色快照渲染成日报小节（纯函数）。snapshot=None 时优雅退化。

    2026-07-05 真全历史面板重校准后，这盏灯的全部历史结论作废（旧面板上
    "温度计有效、逆风优势反增"，真全域上方向相反），已降级为【仅记录】：
    只报灯色和三项指标，不给任何顺/逆风解读，更不用于调仓或策略切换判断。
    """
    lines = ["## Regime 信号灯（仅记录，不用于判断）"]
    if not snapshot:
        lines.append("- 数据不足以判定当前 regime（需溢价率基线满 1 年）。")
        lines.append("")
        return "\n".join(lines)
    lines.append(f"- **{snapshot['date']}：{snapshot['light']}**")
    lines.append(f"- 中位溢价率 {snapshot['prem_median']}（绿灯需 < 近 1 年基线 {snapshot['prem_baseline']}）；"
                 f"市场波动(年化) {snapshot['mkt_vol_ann_pct']}%；因子动量 {snapshot['factor_mom_pct']}%")
    lines.append("- 说明：该信号灯的历史结论在 2026-07-05 真全历史面板重校准中被推翻"
                 "（旧结论疑似对幸存者面板过拟合），降级为仅记录 regime 轨迹，"
                 "待重新研究前不作为任何调仓依据。")
    lines.append("")
    return "\n".join(lines)


def _regime_snapshot_safe() -> dict | None:
    """取当前 regime 快照；任何数据/计算问题都优雅退化为 None，绝不阻断日报。"""
    try:
        import numpy as np

        from src.backtest.loader import aligned_wides
        from src.backtest.run_regime_monitor import (MOM_WIN, PREM_BASELINE_WIN,
                                                      current_regime_snapshot, _legs, _market_vol)
        from src.backtest.portfolio import topn_target_builder
        from src.backtest.runner import run_cb_backtest
        from src.strategy.filters import build_filter_masks, combine
        from src.strategy.signals import _panel, _wide

        score, open_w, close_w = aligned_wides()
        legs, prem = _legs(score, close_w)
        eligible = combine(build_filter_masks(legs["double_low"]), ["maturity"])
        prem_median = prem.where(eligible).median(axis=1)
        prem_baseline = prem_median.rolling(PREM_BASELINE_WIN, min_periods=120).median()
        mkt_vol = _market_vol(close_w, eligible)

        def _nav(name):
            builder = topn_target_builder(
                legs[name], eligible, 20, 2.0,
            )
            return run_cb_backtest(
                legs[name], open_w, close_w, n_hold=20, freq="W",
                cost_bps=20.0, target_weight_builder=builder,
            ).nav
        rel = (_nav("low_premium") / _nav("double_low")).reindex(score.index).ffill()
        factor_mom = rel / rel.shift(MOM_WIN) - 1.0
        return current_regime_snapshot(prem_median, prem_baseline, mkt_vol, factor_mom)
    except Exception as exc:  # noqa: BLE001 - 日报不能被 regime 小节拖垮
        # 打出原因：静默吞掉会把代码 bug 伪装成"数据不足"，没人会去修
        print(f"[paper_daily] regime 快照计算失败（日报按数据不足降级）：{exc!r}")
        return None


def _maybe_build_dashboard(enabled: bool = True) -> str | None:
    """日报跑完后顺手重建仪表盘，让它跟上最新数据。

    enabled=False 时跳过。dashboard 生成失败不向上传播，日报此时已写好，
    仪表盘只是附加产物，失败只降级警告，绝不拖垮每日流程。返回 HTML 路径或 None。
    """
    if not enabled:
        return None
    try:
        from src.reports import dashboard
        return dashboard.run()
    except Exception as exc:  # noqa: BLE001 仪表盘是附加产物，任何失败都不该中断日报
        print(f"[paper_daily] 仪表盘生成失败（不影响日报）：{exc}")
        return None


def _strategy_row(strategy: str, signal_date: str, signal_paths: dict[str, Path],
                  review_paths: dict[str, Path]) -> dict:
    orders = pd.read_csv(signal_paths["orders"], dtype={"bond_code": str})
    actions = orders["action"].astype(str).str.upper()
    trade_weight = pd.to_numeric(orders.get("trade_weight"), errors="coerce").fillna(0.0)
    planned_amount = pd.to_numeric(orders.get("planned_amount"), errors="coerce").fillna(0.0)
    target_weight = pd.to_numeric(orders.get("target_weight"), errors="coerce").fillna(0.0)
    positions_after = review_paths.get("positions_after")
    if positions_after and positions_after.exists():
        pos = pd.read_csv(positions_after, dtype={"bond_code": str})
        exposure = pd.to_numeric(pos.get("current_weight"), errors="coerce").fillna(0.0).sum()
    else:
        exposure = target_weight[target_weight > 0].sum()
    return {
        "signal_date": signal_date,
        "strategy": strategy,
        "order_count": int(len(orders)),
        "buy_count": int((actions == "BUY").sum()),
        "sell_count": int((actions == "SELL").sum()),
        "hold_count": int((actions == "HOLD").sum()),
        "planned_turnover": float(trade_weight.abs().sum()),
        "buy_amount": float(planned_amount[actions == "BUY"].sum()),
        "sell_amount": float(planned_amount[actions == "SELL"].sum()),
        "target_exposure": float(exposure),
        "orders": signal_paths["orders"],
        "candidates": signal_paths["candidates"],
        "trades_template": signal_paths["trades_template"],
        "signal_summary": signal_paths["summary"],
        "review": review_paths.get("review", ""),
        "positions_after": positions_after or "",
    }


def _plot_daily(rows: list[dict], out_dir: Path) -> dict[str, Path]:
    df = pd.DataFrame(rows)
    charts: dict[str, Path] = {}

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.bar(df["strategy"], df["planned_turnover"] * 100, color="#2563eb")
    ax.set_title("Daily Planned Turnover")
    ax.set_ylabel("turnover %")
    ax.set_xlabel("")
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path = out_dir / "daily_turnover_by_strategy.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    charts["daily_turnover"] = path

    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    x = list(range(len(df)))
    width = 0.38
    # 买卖金额并排画：堆叠会让读者误以为柱高是"总交易金额"，语义上买入和卖出不该相加
    ax.bar([i - width / 2 for i in x], df["buy_amount"], width=width, label="BUY", color="#3b82f6")
    ax.bar([i + width / 2 for i in x], df["sell_amount"], width=width, label="SELL", color="#ef4444")
    ax.set_title("Daily Planned Trade Amount")
    ax.set_ylabel("amount")
    ax.set_xlabel("")
    ax.set_xticks(list(x), df["strategy"], rotation=15, ha="right")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    path = out_dir / "daily_trade_amount_by_strategy.png"
    fig.savefig(path, dpi=140)
    plt.close(fig)
    charts["daily_trade_amount"] = path
    return charts


def _pnl_summary(rows: list[dict]) -> str:
    """P&L 摘要（纸面盯市估算，非真实成交）：各策略最近持仓区间收益 + 累计盯市净值。

    用 src.paper_trading.pnl 的纯函数；数据不足时优雅退化为说明文字，不抛错。
    """
    try:
        from src.paper_trading import pnl
    except ImportError:
        return ""
    lines = ["## P&L (paper mark-to-market, not real fills)"]
    any_row = False
    for r in rows:
        strat = r["strategy"]
        periods = pnl.holding_period_pnl(strat)
        nav_res = pnl.paper_nav(strat)
        parts = []
        if periods:
            last = periods[-1]
            parts.append(f'最近区间 {last["start"]}→{last["end"]} 组合收益 '
                         f'{last["portfolio_return_pct"]:.2f}%')
        if nav_res is not None and len(nav_res["nav"]) > 1 and nav_res["nav"].iloc[0] > 0:
            nav = nav_res["nav"]
            cum = (nav.iloc[-1] / nav.iloc[0] - 1.0) * 100
            parts.append(f'累计盯市净值 {nav.iloc[-1] / nav.iloc[0]:.4f}（{cum:+.2f}%）')
        if parts:
            any_row = True
            lines.append(f"- **{strat}**：" + "，".join(parts))
    if not any_row:
        lines.append("- 暂无足够数据计算（需至少两个信号日）。")
    lines.append("")
    return "\n".join(lines)


def _render_summary(rows: list[dict], charts: dict[str, Path], skip_review: bool,
                    assume_paper_filled: bool, update_positions: bool) -> str:
    df = pd.DataFrame(rows)
    display = df[[
        "signal_date", "strategy", "order_count", "buy_count", "sell_count",
        "hold_count", "planned_turnover", "target_exposure",
    ]].copy()
    display["planned_turnover"] = display["planned_turnover"].map(lambda x: f"{x:.2%}")
    display["target_exposure"] = display["target_exposure"].map(lambda x: f"{x:.2%}")

    lines = ["# 纸面模拟每日流程\n"]
    lines.append("本报告由 `src.paper_trading.run_daily` 生成，只记录纸面模拟跟踪，不代表实盘结论。")
    lines.append(f"是否跳过日终复盘：{'是' if skip_review else '否'}")
    lines.append(f"成交口径：{'纸面按计划价成交' if assume_paper_filled else '读取 data/paper/trades.csv'}")
    lines.append(f"是否更新总持仓：{'是' if update_positions else '否'}\n")

    lines.append(_render_regime_section(_regime_snapshot_safe()))

    lines.append("## 策略汇总")
    lines.append(display.to_markdown(index=False))
    lines.append("")

    lines.append(_pnl_summary(rows))

    lines.append("## 输出文件")
    for r in rows:
        lines.append(f"### {r['strategy']}")
        lines.append(f"- 信号摘要：`{r['signal_summary']}`")
        lines.append(f"- 调仓订单：`{r['orders']}`")
        lines.append(f"- 候选池：`{r['candidates']}`")
        lines.append(f"- 成交模板：`{r['trades_template']}`")
        if r["review"]:
            lines.append(f"- 日终复盘：`{r['review']}`")
        if r["positions_after"]:
            lines.append(f"- 复盘持仓：`{r['positions_after']}`")
    lines.append("")

    if charts:
        lines.append("## 图表")
        for name, chart_path in charts.items():
            lines.append(f"- {name}: `{chart_path}`")
        lines.append("")

    lines.append("## 下一步")
    lines.append("- 若有真实模拟成交，把成交价、成交金额、未成交原因追加到 `data/paper/trades.csv`。")
    lines.append("- 每周运行 `python -m src.paper_trading.weekly_report` 汇总滑点、换手和未成交情况。")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--strategies", nargs="+", default=list(DEFAULT_STRATEGIES),
                        choices=["baseline_buffer", "layered_ma60", "layered_vol18_floor70",
                                 "rp_three", "dl_dv_blend"])
    parser.add_argument("--capital", default=100_000.0, type=float)
    parser.add_argument("--date", default=None)
    parser.add_argument("--fresh-start", action="store_true",
                        help="首日开跑时忽略既有 positions.csv，按空仓生成建仓订单。")
    parser.add_argument("--skip-review", action="store_true")
    parser.add_argument("--assume-paper-filled", action="store_true")
    parser.add_argument("--update-positions", action="store_true")
    parser.add_argument("--no-dashboard", action="store_true",
                        help="跑完不重建仪表盘（默认会重建，让仪表盘跟上最新数据）。")
    args = parser.parse_args()
    run(
        strategies=args.strategies,
        capital=args.capital,
        date=args.date,
        fresh_start=args.fresh_start,
        skip_review=args.skip_review,
        assume_paper_filled=args.assume_paper_filled,
        update_positions=args.update_positions,
        build_dashboard=not args.no_dashboard,
    )


if __name__ == "__main__":
    main()
