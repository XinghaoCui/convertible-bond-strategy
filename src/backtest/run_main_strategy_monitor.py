"""生成主策略13/26/52周固定监控报告。

用法：
    py -3.14 -B -m src.backtest.run_main_strategy_monitor
"""
from __future__ import annotations

import json
import argparse
import re
import subprocess
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.backtest.benchmark import load_cbond_index
from src.backtest.loader import aligned_wides
from src.backtest.main_strategy_monitor import (
    all_window_metrics,
    assess_monitor_status,
    classify_state,
    freshness_summary,
    last_observed_date,
    strategy_config_hash,
    summarize_paper_account,
)
from src.backtest.metrics import compute_metrics
from src.backtest.portfolio import topn_target_builder
from src.backtest.runner import run_cb_backtest
from src.config import DATA_DIR, REPORTS_DIR, REPO_ROOT
from src.data.corporate_actions import (
    load_account_dependent_recovery,
    load_history,
    load_verified_last_trade_dates,
)
from src.strategy.filters import main_strategy_eligible
from src.strategy.signals import make_score

PAPER_DIR = DATA_DIR / "paper"
DATE_DIR_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
PARAMETERS = {
    "n_hold": 20,
    "frequency": "weekly",
    "buffer_mult": 2.0,
    "cost_bps_one_way": 10.0,
    "eligibility": "距到期不少于1年，正股价格不低于2元",
    "execution": "信号日收盘冻结，下一交易日开盘成交",
    "terminal_evidence": "strict",
    "terminal_account_capital_cny": 100_000,
    "account_recovery_policy": "small_cash_tier_only_fail_excess_v1",
}


def build_payload(as_of: str | None = None) -> dict:
    score, open_w, close_w = aligned_wides()
    raw = make_score("raw").reindex(index=score.index, columns=score.columns)
    cutoff = pd.Timestamp(as_of).normalize() if as_of else None
    if cutoff is not None:
        raw = raw.loc[raw.index <= cutoff]
        benchmark_cutoff = cutoff
    else:
        benchmark_cutoff = None
    if raw.empty:
        raise RuntimeError("指定截止日前没有主策略面板数据")
    panel_end = last_observed_date(raw)
    if panel_end is None:
        raise RuntimeError("指定截止日前双低面板没有有效观测")
    benchmark = load_cbond_index()
    if benchmark is None or benchmark.empty:
        raise RuntimeError("中证转债指数不可用，停止生成监控报告")
    if benchmark_cutoff is not None:
        benchmark = benchmark.loc[benchmark.index <= benchmark_cutoff]

    eligible = main_strategy_eligible(raw)
    target_builder = topn_target_builder(
        raw, eligible, n=20, buffer_mult=2.0, coverage_floor=0,
    )
    try:
        corporate_actions = load_history(
            require_complete=True,
            start=pd.Timestamp(raw.index.min()),
            through=panel_end,
        )
        account_recovery = load_account_dependent_recovery()
        last_trade_dates = load_verified_last_trade_dates()
        result = run_cb_backtest(
            raw,
            open_w,
            close_w,
            n_hold=20,
            freq="W",
            cost_bps=10.0,
            eligible_wide=eligible,
            buffer_mult=2.0,
            target_weight_builder=target_builder,
            freeze_targets=True,
            corporate_actions=corporate_actions,
            account_dependent_recovery=account_recovery,
            terminal_account_capital_cny=100_000,
            last_trade_date=last_trade_dates,
            terminal_evidence_mode="strict",
            end=str(cutoff.date()) if cutoff is not None else None,
        )
    except (FileNotFoundError, RuntimeError) as exc:
        text = str(exc)
        terminal_failure = any(token in text for token in (
            "历史公司行为", "终值证据", "强赎核验", "最后交易日",
            "账户依赖型重整清偿", "账户分档",
        ))
        if not terminal_failure:
            raise
        return _blocked_terminal_payload(
            cutoff=cutoff,
            panel_end=panel_end,
            benchmark=benchmark,
            reason=text,
        )

    nav = result.nav.dropna().sort_index()
    benchmark = benchmark.dropna().sort_index()
    common = nav.index.intersection(benchmark.index).sort_values()
    if len(common) < 2:
        raise RuntimeError("主策略与基准没有足够共同交易日")
    common_end = common[-1]
    nav_for_full = nav.loc[:common_end]
    benchmark_for_full = benchmark.loc[:common_end]
    turnover_for_full = result.turnover.loc[result.turnover.index <= common_end]

    windows = all_window_metrics(
        nav, benchmark, turnover=result.turnover,
    )
    state = classify_state(windows)
    full_metrics = compute_metrics(
        nav_for_full, turnover_for_full, benchmark_for_full,
    )

    paper = _paper_summary()
    signal_end = _latest_signal_date()
    freshness = freshness_summary(
        panel_end=panel_end,
        benchmark_end=benchmark.index.max(),
        paper_end=paper.get("end") if paper.get("available") else None,
        signal_end=signal_end,
    )
    monitor_status = assess_monitor_status(freshness, state, paper)

    return {
        "report_name": "主策略13/26/52周固定监控",
        "strategy": "baseline_buffer",
        "requested_as_of": str(cutoff.date()) if cutoff is not None else None,
        "common_as_of": str(common_end.date()),
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "strategy_version": "baseline_buffer_v2026-07-05",
        "config_hash": strategy_config_hash(PARAMETERS),
        "git": _git_state(),
        "parameters": PARAMETERS,
        "freshness": freshness,
        "state": state,
        "monitor_status": monitor_status,
        "windows": windows,
        "full_history": full_metrics,
        "terminal_account_recovery": {
            "policy": PARAMETERS["account_recovery_policy"],
            "account_capital_cny": PARAMETERS["terminal_account_capital_cny"],
            "settled_events": result.params.get(
                "account_dependent_recovery_audit", []
            ),
            "failures": result.params.get(
                "account_dependent_recovery_failures", {}
            ),
        },
        "paper_account": paper,
        "decision_rule": {
            "green": "没有窗口同时绝对亏损且跑输基准，继续冻结规则跟踪",
            "yellow": "至少一个窗口同时绝对亏损且跑输基准，但26周和52周未同时确认",
            "red": "26周和52周同时绝对亏损且跑输基准，先归因后启动预注册优化",
        },
        "honest_boundaries": [
            "历史研究曲线不是10万元整手现实账户，后者单独列示且当前覆盖不足13周。",
            "窗口统一截至策略和基准的最后共同交易日，不对过期基准做跨日向前填充。",
            "状态灯是研究触发器，不是自动交易指令，也不允许据此立即改参数。",
            "账户分档重整券只在10万元独立模拟债权人的完整债权落入官方现金档时结算；超额即阻断。",
            "历史研究曲线仍允许分数张，仅账户终值按10万元规模换算，不能冒充整手现实账户。",
        ],
    }


def _blocked_terminal_payload(*, cutoff, panel_end, benchmark, reason: str) -> dict:
    """Return an auditable monitor payload without publishing a fabricated NAV."""
    benchmark = benchmark.dropna().sort_index()
    benchmark_end = benchmark.index.max() if len(benchmark) else None
    comparable_end = min(panel_end, benchmark_end) if benchmark_end is not None else panel_end
    paper = _paper_summary()
    signal_end = _latest_signal_date()
    freshness = freshness_summary(
        panel_end=panel_end,
        benchmark_end=benchmark_end,
        paper_end=paper.get("end") if paper.get("available") else None,
        signal_end=signal_end,
    )
    unavailable = {"available": False, "reason": "BLOCKED_TERMINAL_DATA"}
    short_reason = _short_terminal_reason(reason)
    return {
        "report_name": "主策略13/26/52周固定监控",
        "strategy": "baseline_buffer",
        "requested_as_of": str(cutoff.date()) if cutoff is not None else None,
        "common_as_of": str(pd.Timestamp(comparable_end).date()),
        "generated_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "strategy_version": "baseline_buffer_v2026-07-05",
        "config_hash": strategy_config_hash(PARAMETERS),
        "git": _git_state(),
        "parameters": PARAMETERS,
        "freshness": freshness,
        "state": {
            "state": "NOT_ASSESSED",
            "label": "未评估",
            "reason": "终值证据闸门未通过，不计算策略强弱状态",
        },
        "monitor_status": {
            "status": "BLOCKED_TERMINAL_DATA",
            "label": "终值证据未通过",
            "reason": short_reason,
        },
        "terminal_gate": {
            "status": "BLOCKED_TERMINAL_DATA",
            "reason": reason,
            "short_reason": short_reason,
        },
        "windows": {key: dict(unavailable) for key in ("13", "26", "52")},
        "full_history": dict(unavailable),
        "paper_account": paper,
        "decision_rule": {
            "green": "没有窗口同时绝对亏损且跑输基准，继续冻结规则跟踪",
            "yellow": "至少一个窗口同时绝对亏损且跑输基准，但26周和52周未同时确认",
            "red": "26周和52周同时绝对亏损且跑输基准，先归因后启动预注册优化",
        },
        "honest_boundaries": [
            "终值证据未通过时不发布历史净值、CAGR、夏普或固定窗口收益。",
            "现实纸面账户只使用实际张数、现金和已确认成交，不能替代历史回测。",
            "状态灯是研究触发器，不是自动交易指令。",
        ],
    }


def _short_terminal_reason(reason: str, limit: int = 5) -> str:
    prefix, sep, detail = str(reason).partition("：")
    items = [item.strip() for item in detail.split(",") if item.strip()] if sep else []
    if len(items) <= limit:
        return str(reason)
    return f"{prefix}：共{len(items)}项；示例 " + "，".join(items[:limit])


def _paper_summary() -> dict:
    nav_path = PAPER_DIR / "nav_realistic.csv"
    pending_path = PAPER_DIR / "pending_realistic.csv"
    if not nav_path.exists():
        return {
            "available": False,
            "strategy": "baseline_buffer",
            "reason": "nav_realistic.csv不存在",
        }
    nav_frame = pd.read_csv(nav_path)
    pending_frame = pd.read_csv(pending_path) if pending_path.exists() else None
    fills_path = PAPER_DIR / "fills_realistic.csv"
    fills_frame = pd.read_csv(fills_path) if fills_path.exists() else None
    return summarize_paper_account(nav_frame, pending_frame, fills_frame)


def _latest_signal_date() -> str | None:
    dates: list[str] = []
    if not PAPER_DIR.exists():
        return None
    for path in PAPER_DIR.iterdir():
        if (
            path.is_dir()
            and DATE_DIR_RE.match(path.name)
            and (path / "baseline_buffer" / "orders.csv").exists()
        ):
            dates.append(path.name)
    return max(dates) if dates else None


def render_markdown(payload: dict) -> str:
    fresh = payload["freshness"]
    state = payload["state"]
    monitor_status = payload["monitor_status"]
    lines = [
        "# 主策略13/26/52周固定监控",
        "",
        f"> 共同数据截止日：{payload['common_as_of']}。策略规则未修改。",
        "",
        "## 状态",
        "",
        f"**{monitor_status['label']}（{monitor_status['status']}）**："
        f"{monitor_status['reason']}",
        "",
        f"策略窗口状态：{state['label']}（{state['state']}）。",
        f"版本：`{payload['strategy_version']}`；参数哈希：`{payload['config_hash']}`；"
        f"Git：`{payload['git']['commit']}`"
        f"{'（工作区有未提交改动）' if payload['git']['dirty'] else ''}。",
        "",
        "## 数据新鲜度",
        "",
        "| 数据层 | 截止日 |",
        "| --- | --- |",
        f"| 双低主面板 | {fresh.get('panel_end') or '不可得'} |",
        f"| 中证转债指数 | {fresh.get('benchmark_end') or '不可得'} |",
        f"| 现实纸面账户 | {fresh.get('paper_end') or '不可得'} |",
        f"| 最近冻结信号 | {fresh.get('signal_end') or '不可得'} |",
        "",
        f"一致性状态：`{fresh['status']}`。历史曲线与基准对齐："
        f"{'是' if fresh['historical_aligned'] else '否'}；现实账户与面板对齐："
        f"{'是' if fresh['paper_aligned'] else '否'}。",
        "",
        "## 固定窗口",
        "",
        "| 窗口 | 实际起点 | 策略收益 | 指数收益 | 几何超额 | 最大回撤 | 夏普 | 信息比率 | 累计换手 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key in ("13", "26", "52"):
        row = payload["windows"][key]
        if not row.get("available"):
            lines.append(f"| {key}周 | 数据不足 | - | - | - | - | - | - | - |")
            continue
        lines.append(
            f"| {key}周 | {row['start']} | {row['strategy_return_pct']:.2f}% | "
            f"{row['benchmark_return_pct']:.2f}% | {row['geometric_excess_pct']:.2f}% | "
            f"{row['max_drawdown_pct']:.2f}% | {_fmt(row['sharpe'])} | "
            f"{_fmt(row['information_ratio'])} | {_pct(row['turnover_pct'])} |"
        )

    full = payload["full_history"]
    lines.extend(["", "## 全历史参照", ""])
    if not full.get("available", True):
        lines.append("- 暂不输出：终值证据闸门未通过，拒绝生成历史净值与绩效指标。")
    else:
        excess = full.get("excess") or {}
        lines.extend([
            f"- CAGR：{full.get('cagr_pct')}%",
            f"- 最大回撤：{full.get('max_drawdown_pct')}%",
            f"- 夏普：{full.get('sharpe')}",
            f"- 年化换手：{full.get('annual_turnover_pct')}%",
            f"- 中证转债指数 CAGR：{excess.get('benchmark_cagr_pct')}%",
            f"- 超额 CAGR：{excess.get('excess_cagr_pct')}%",
        ])
    recovery = payload.get("terminal_account_recovery")
    if recovery:
        lines.extend([
            "",
            "## 账户分档重整清偿",
            "",
            f"- 模拟债权人规模：{float(recovery['account_capital_cny']):.0f}元",
            f"- 执行政策：`{recovery['policy']}`",
            "- 只有完整债权不超过官方全现金档才结算；超过门槛继续阻断。",
            "",
            "| 债券 | 结算日 | 实际张数 | 完整债权 | 现金门槛 | 现金入账 |",
            "| --- | --- | ---: | ---: | ---: | ---: |",
        ])
        settled = recovery.get("settled_events", [])
        if settled:
            for row in settled:
                lines.append(
                    f"| {row['bond']} | {row['date']} | "
                    f"{float(row['actual_bonds']):.4f} | "
                    f"{float(row['total_claim_cny']):.2f} | "
                    f"{float(row['cash_threshold_cny']):.2f} | "
                    f"{float(row['cash_received_cny']):.2f} |"
                )
        else:
            lines.append("| - | - | - | - | - | 本次无持仓需要结算 |")
    lines.extend(["", "## 现实纸面账户", ""])
    paper = payload["paper_account"]
    if paper.get("available"):
        lines.extend([
            f"- 覆盖：{paper['start']} 至 {paper['end']}，共 {paper['covered_days']} 个自然日",
            f"- 当前净值金额：{paper['nav']:.2f} 元",
            f"- 覆盖期收益：{paper['return_since_start_pct']:.2f}%",
            f"- 现金：{paper['cash']:.2f} 元，占净值 {paper['cash_weight_pct']:.2f}%",
            f"- 活跃余单：{paper['active_orders']} 笔，剩余 {paper['active_remaining_shares']} 张",
            f"- 失败订单：{paper['failed_orders']} 笔",
            f"- 历史失败订单：{paper['historical_failed_orders']} 笔",
            f"- 实时公开盘口代理成交：{paper['fill_records']} 条，涉及 {paper['filled_orders']} 笔订单，"
            f"成交金额 {paper['filled_gross_amount']:.2f} 元",
            f"- 账本成交总数：{paper.get('ledger_fill_records', paper['fill_records'])} 条；"
            f"其中历史开盘重建 {paper.get('reconstruction_fill_records', 0)} 条，"
            f"未分类 {paper.get('unclassified_fill_records', 0)} 条",
            f"- 最近成交日：{paper['latest_execution_date'] or '不可得'}",
            f"- 信号到成交的自然日延迟：中位 {_days(paper['median_calendar_lag_days'])}，"
            f"最大 {_days(paper['max_calendar_lag_days'])}",
            f"- 金额加权实现偏差：{_bp(paper['weighted_implementation_shortfall_bp'])}",
            "- 实现偏差只使用实时公开盘口代理；历史开盘重建只维持现金和净值连续性，不进入成交率、滑点或容量校准。",
            f"- 说明：{paper['fixed_windows_note']}",
        ])
        available_paper_windows = [
            (key, row)
            for key, row in paper.get("fixed_windows", {}).items()
            if row.get("available")
        ]
        for key, row in available_paper_windows:
            lines.append(
                f"- 现实账户{key}周：收益 {row['return_pct']:.2f}%，"
                f"最大回撤 {row['max_drawdown_pct']:.2f}%（{row['start']}起）"
            )
    else:
        lines.append(f"- 不可得：{paper.get('reason', '未知原因')}")

    lines.extend([
        "",
        "## 判断纪律",
        "",
        "1. 单周或单月亏损不触发调参。",
        "2. 黄色先查数据、执行、市场风格与策略结构，不改正式规则。",
        "3. 只有26周与52周同时绝对亏损且跑输基准，才启动预注册的单变量优化。",
        "4. 候选版本必须保留旧版本并通过样本外、现实回测和纸面验证。",
        "",
        "## 诚实边界",
        "",
    ])
    lines.extend(f"- {item}" for item in payload["honest_boundaries"])
    return "\n".join(lines) + "\n"


def run(as_of: str | None = None) -> tuple[Path, Path, dict]:
    payload = build_payload(as_of=as_of)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    stamp = payload["common_as_of"]
    md_path = REPORTS_DIR / f"main_strategy_monitor_{stamp}.md"
    json_path = REPORTS_DIR / f"main_strategy_monitor_{stamp}.json"
    md_path.write_text(render_markdown(payload), encoding="utf-8")
    json_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"[main_monitor] wrote {md_path.name}, {json_path.name}")
    print(render_markdown(payload))
    return md_path, json_path, payload


def _fmt(value) -> str:
    return "-" if value is None else f"{float(value):.2f}"


def _pct(value) -> str:
    return "-" if value is None else f"{float(value):.2f}%"


def _bp(value) -> str:
    return "不可得" if value is None else f"{float(value):.2f}bp"


def _days(value) -> str:
    return "不可得" if value is None else f"{float(value):g}天"


def _git_state() -> dict:
    safe = f"safe.directory={REPO_ROOT.as_posix()}"
    try:
        commit = subprocess.run(
            ["git", "-c", safe, "rev-parse", "--short", "HEAD"],
            cwd=REPO_ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        dirty = bool(
            subprocess.run(
                ["git", "-c", safe, "status", "--porcelain"],
                cwd=REPO_ROOT,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()
        )
        return {"commit": commit, "dirty": dirty}
    except (OSError, subprocess.SubprocessError):
        return {"commit": "unknown", "dirty": None}


def main() -> None:
    parser = argparse.ArgumentParser(description="主策略13/26/52周固定监控")
    parser.add_argument(
        "--as-of",
        default=None,
        help="可选截止日 YYYY-MM-DD；报告不会读取该日之后的数据",
    )
    args = parser.parse_args()
    run(as_of=args.as_of)


if __name__ == "__main__":
    main()
