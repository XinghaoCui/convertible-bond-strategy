"""Compare pure low-premium ranking with the current double-low main strategy.

The experiment changes only the ranking signal. Universe filters, N=20 weekly
rotation, x2 buffer, signal-close/next-open timing, and cost assumptions remain
identical. A title-level corporate-action preview is reported separately and
never substituted for the formal research curve.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.backtest.loader import aligned_wides
from src.backtest.metrics import compute_metrics
from src.backtest.runner import run_cb_backtest
from src.config import REPORTS_DIR, ensure_dirs
from src.data.corporate_actions import apply_permanent_blocks, coverage_summary, load_history
from src.strategy.filters import main_strategy_eligible
from src.strategy.signals import _panel, make_score

N_HOLD = 20
FREQ = "W"
BUFFER_MULT = 2.0
COSTS_BPS = (0.0, 10.0, 20.0, 50.0, 100.0)
PERIODS = {
    "full": (None, None),
    "through_2022": (None, pd.Timestamp("2022-12-30")),
    "years_2023_2024": (pd.Timestamp("2023-01-01"), pd.Timestamp("2024-12-31")),
    "from_2023": (pd.Timestamp("2023-01-01"), None),
    "from_2025": (pd.Timestamp("2025-01-01"), None),
    "year_2023": (pd.Timestamp("2023-01-01"), pd.Timestamp("2023-12-31")),
    "year_2024": (pd.Timestamp("2024-01-01"), pd.Timestamp("2024-12-31")),
    "year_2025": (pd.Timestamp("2025-01-01"), pd.Timestamp("2025-12-31")),
    "year_2026": (pd.Timestamp("2026-01-01"), None),
}
PERIOD_LABELS = {
    "full": "全样本",
    "through_2022": "截至2022年",
    "years_2023_2024": "2023至2024年",
    "from_2023": "2023年以来",
    "from_2025": "2025年以来",
    "year_2023": "2023",
    "year_2024": "2024",
    "year_2025": "2025",
    "year_2026": "2026年截至数据末日",
}
METRIC_KEYS = (
    "start", "end", "total_return_pct", "cagr_pct", "vol_pct",
    "max_drawdown_pct", "sharpe", "calmar", "annual_turnover_pct",
)


def build_low_premium_score(
    panel: pd.DataFrame,
    index: pd.Index,
    columns: pd.Index,
) -> pd.DataFrame:
    """Return point-in-time conversion premium; lower values rank first."""
    required = {"date", "bond_code", "premium_pct"}
    missing = required - set(panel.columns)
    if missing:
        raise ValueError(f"低溢价打分缺少字段：{sorted(missing)}")
    frame = panel.loc[:, ["date", "bond_code", "premium_pct"]].copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame["bond_code"] = frame["bond_code"].astype(str).str.zfill(6)
    frame["premium_pct"] = pd.to_numeric(frame["premium_pct"], errors="coerce")
    frame = frame.dropna(subset=["date", "bond_code", "premium_pct"])
    score = frame.pivot_table(
        index="date", columns="bond_code", values="premium_pct", aggfunc="last",
    )
    return score.reindex(index=index, columns=columns)


def _build_price_wide(panel: pd.DataFrame, index: pd.Index, columns: pd.Index) -> pd.DataFrame:
    required = {"date", "bond_code", "bond_price"}
    missing = required - set(panel.columns)
    if missing:
        raise ValueError(f"价格压力测试缺少字段：{sorted(missing)}")
    frame = panel.loc[:, ["date", "bond_code", "bond_price"]].copy()
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame["bond_code"] = frame["bond_code"].astype(str).str.zfill(6)
    frame["bond_price"] = pd.to_numeric(frame["bond_price"], errors="coerce")
    frame = frame.dropna(subset=["date", "bond_code", "bond_price"])
    values = frame.pivot_table(
        index="date", columns="bond_code", values="bond_price", aggfunc="last",
    )
    return values.reindex(index=index, columns=columns)


def data_quality_summary(panel: pd.DataFrame) -> dict:
    """Summarize the final premium field without treating source agreement as validation."""
    required = {"date", "bond_code", "premium_pct"}
    missing = required - set(panel.columns)
    if missing:
        raise ValueError(f"低溢价数据审计缺少字段：{sorted(missing)}")
    final = pd.to_numeric(panel["premium_pct"], errors="coerce")
    if "premium_em_pct" in panel.columns:
        official = pd.to_numeric(panel["premium_em_pct"], errors="coerce")
        fallback_rows = int((final.notna() & official.isna()).sum())
    else:
        fallback_rows = None
    keyed = panel.loc[:, ["date", "bond_code"]].copy()
    keyed["date"] = pd.to_datetime(keyed["date"], errors="coerce")
    keyed["bond_code"] = keyed["bond_code"].astype(str).str.zfill(6)
    return {
        "rows": int(len(panel)),
        "bonds": int(keyed["bond_code"].nunique()),
        "duplicate_date_bond_rows": int(keyed.duplicated(["date", "bond_code"]).sum()),
        "premium_pct_non_null": int(final.notna().sum()),
        "premium_pct_coverage_pct": round(float(final.notna().mean()) * 100.0, 4),
        "fallback_rows": fallback_rows,
    }


def slice_result_metrics(result, start=None, end=None) -> dict:
    """Slice a backtest without dropping the first in-period return."""
    nav = result.nav.sort_index().dropna()
    dates = nav.index
    if start is not None:
        dates = dates[dates >= pd.Timestamp(start)]
    if end is not None:
        dates = dates[dates <= pd.Timestamp(end)]
    if not len(dates):
        return {}
    first = dates[0]
    last = dates[-1]
    prior = nav.index[nav.index < first]
    base = prior[-1] if len(prior) else first
    nav_slice = nav.loc[(nav.index >= base) & (nav.index <= last)]
    turnover = result.turnover.sort_index()
    turnover = turnover.loc[(turnover.index >= first) & (turnover.index <= last)]
    metrics = compute_metrics(nav_slice, turnover)
    return {key: metrics.get(key) for key in METRIC_KEYS}


def drawdown_episode(nav: pd.Series) -> dict:
    """Describe the maximum drawdown peak, trough, and recovery dates."""
    values = nav.dropna().sort_index()
    if values.empty:
        return {}
    running_peak = values.cummax()
    drawdown = values / running_peak - 1.0
    trough = drawdown.idxmin()
    peak = values.loc[:trough].idxmax()
    peak_value = float(values.loc[peak])
    later = values.loc[trough:]
    recovered = later[later >= peak_value]
    return {
        "peak": str(peak.date()),
        "trough": str(trough.date()),
        "recovery": str(recovered.index[0].date()) if len(recovered) else None,
        "drawdown_pct": round(float(drawdown.loc[trough]) * 100.0, 2),
    }


def holdings_summary(result, start=None) -> dict:
    counts = result.holdings_count.dropna().sort_index()
    if start is not None:
        counts = counts.loc[counts.index >= pd.Timestamp(start)]
    if counts.empty:
        return {}
    return {
        "mean": round(float(counts.mean()), 2),
        "min": int(counts.min()),
        "last": int(counts.iloc[-1]),
    }


def _run_one(signal, open_wide, close_wide, eligible, cost_bps, **kwargs):
    return run_cb_backtest(
        signal, open_wide, close_wide,
        n_hold=N_HOLD, freq=FREQ, cost_bps=cost_bps,
        eligible_wide=eligible, buffer_mult=BUFFER_MULT,
        **kwargs,
    )


def _event_preview(
    signals: dict[str, pd.DataFrame],
    plain_results: dict[str, object],
    open_wide: pd.DataFrame,
    close_wide: pd.DataFrame,
    eligible: pd.DataFrame,
) -> dict:
    """Run a conservative, title-level official-exit preview when coverage permits."""
    try:
        state = coverage_summary()
        covered_through = pd.Timestamp(state["covered_through"])
        cutoff = min(pd.Timestamp(close_wide.index.max()), covered_through)
        events = load_history(
            require_complete=True,
            start=close_wide.index.min(),
            through=cutoff,
        )
        event_eligible = apply_permanent_blocks(eligible, events)
    except (FileNotFoundError, KeyError, RuntimeError, TypeError, ValueError) as exc:
        return {"available": False, "error": str(exc)}

    runs = {}
    for name, signal in signals.items():
        event_result = _run_one(
            signal, open_wide, close_wide, event_eligible, 10.0,
            corporate_actions=events, end=str(cutoff.date()),
        )
        runs[name] = {
            "plain": {
                period: slice_result_metrics(plain_results[name], start, cutoff)
                for period, (start, _end) in PERIODS.items()
                if period in {"full", "from_2023", "from_2025"}
            },
            "event_aware": {
                period: slice_result_metrics(event_result, start, cutoff)
                for period, (start, _end) in PERIODS.items()
                if period in {"full", "from_2023", "from_2025"}
            },
            "event_risk_log_rows": len(event_result.risk_log),
            "event_holdings_from_2025": holdings_summary(
                event_result, pd.Timestamp("2025-01-01"),
            ),
        }
    return {
        "available": True,
        "cutoff": str(cutoff.date()),
        "coverage": coverage_summary(events),
        "runs": runs,
        "note": (
            "标题级正式赎回/到期公告从公开日后永久禁买并退出；"
            "未猜兑付金额，属于审计预览，不替换正式研究曲线。"
        ),
    }


def _fmt(value, digits=2, suffix="") -> str:
    if value is None or not np.isfinite(value):
        return "—"
    return f"{value:.{digits}f}{suffix}"


def _metric_cell(metrics: dict) -> str:
    return "/".join([
        _fmt(metrics.get("cagr_pct"), suffix="%"),
        _fmt(metrics.get("max_drawdown_pct"), suffix="%"),
        _fmt(metrics.get("sharpe")),
        _fmt(metrics.get("annual_turnover_pct"), suffix="%"),
    ])


def _report(payload: dict) -> str:
    runs = payload["runs"]
    dl10 = runs["double_low"]["cost_10bp"]
    lp10 = runs["low_premium"]["cost_10bp"]
    lines = [
        "# 纯低溢价排序消融实验",
        "",
        f"> 运行日：{payload['run_date']}；数据截至：{payload['data_end']}。",
        "> 指标格式：CAGR / 最大回撤 / 夏普 / 年换手。",
        "",
        "## 结论",
        "",
        "纯低溢价明显改善2025年以来的收益和上涨捕获，但它是高股性进攻腿，不是主策略的低风险替代品。",
        "正式10bp曲线中，2025+ CAGR由双低的"
        f"{_fmt(dl10['from_2025']['cagr_pct'], suffix='%')}升至"
        f"{_fmt(lp10['from_2025']['cagr_pct'], suffix='%')}，同时最大回撤从"
        f"{_fmt(dl10['from_2025']['max_drawdown_pct'], suffix='%')}扩大到"
        f"{_fmt(lp10['from_2025']['max_drawdown_pct'], suffix='%')}，年换手升至"
        f"{_fmt(lp10['from_2025']['annual_turnover_pct'], suffix='%')}。",
        "",
        "全样本中低溢价CAGR更高，但回撤接近主策略的两倍、夏普反而较低。"
        "标题级正式赎回/到期事件预览又显示，低溢价结果对公司行为处理高度敏感。"
        "结论是保留为研究中的进攻腿，不替换双低主策略，不接仪表盘或纸面账户。",
        "",
        "## 统一10bp结果",
        "",
        "| 区间 | 双低主策略 | 纯低溢价 | 低溢价CAGR差 |",
        "| --- | ---: | ---: | ---: |",
    ]
    for period in ("full", "through_2022", "years_2023_2024", "from_2023", "from_2025"):
        dl = dl10[period]
        lp = lp10[period]
        delta = lp.get("cagr_pct") - dl.get("cagr_pct")
        lines.append(
            f"| {PERIOD_LABELS[period]} | {_metric_cell(dl)} | {_metric_cell(lp)} | "
            f"{_fmt(delta, suffix='个百分点')} |"
        )

    lines.extend([
        "",
        "## 分年实际收益",
        "",
        "这里报告区间总收益，不把2026年至今的半年度收益年化：",
        "",
        "| 年份 | 双低主策略 | 纯低溢价 | 低溢价收益差 |",
        "| --- | ---: | ---: | ---: |",
    ])
    for period in ("year_2023", "year_2024", "year_2025", "year_2026"):
        dl = dl10[period]
        lp = lp10[period]
        delta = lp.get("total_return_pct") - dl.get("total_return_pct")
        lines.append(
            f"| {PERIOD_LABELS[period]} | {_fmt(dl.get('total_return_pct'), suffix='%')} | "
            f"{_fmt(lp.get('total_return_pct'), suffix='%')} | "
            f"{_fmt(delta, suffix='个百分点')} |"
        )

    lines.extend([
        "",
        "## 成本压力",
        "",
        "| 单边成本 | 区间 | 双低主策略 | 纯低溢价 |",
        "| ---: | --- | ---: | ---: |",
    ])
    for cost in (0, 10, 20, 50, 100):
        key = f"cost_{cost}bp"
        for period in ("full", "from_2023", "from_2025"):
            lines.append(
                f"| {cost}bp | {PERIOD_LABELS[period]} | "
                f"{_metric_cell(runs['double_low'][key][period])} | "
                f"{_metric_cell(runs['low_premium'][key][period])} |"
            )

    lines.extend([
        "",
        "即使提高到单边50bp，纯低溢价2025+仍高于双低；近期优势不只是10bp成本假设造成。"
        "但更高换手使它的成本拖累更大，也提高真实成交偏离回测的风险。",
        "",
        "## 高价暴露压力",
        "",
        "以下在低溢价排序上额外限制信号日债价，只用于诊断收益是否来自高价股性券：",
        "",
        "| 20bp口径 | 2023至2024年 | 2025+ |",
        "| --- | ---: | ---: |",
        f"| 不设价格上限 | {_metric_cell(runs['low_premium']['cost_20bp']['years_2023_2024'])} | "
        f"{_metric_cell(runs['low_premium']['cost_20bp']['from_2025'])} |",
        f"| 债价不高于150元 | {_metric_cell(payload['price_cap_stress']['cap_150']['years_2023_2024'])} | "
        f"{_metric_cell(payload['price_cap_stress']['cap_150']['from_2025'])} |",
        f"| 债价不高于200元 | {_metric_cell(payload['price_cap_stress']['cap_200']['years_2023_2024'])} | "
        f"{_metric_cell(payload['price_cap_stress']['cap_200']['from_2025'])} |",
        "",
        "若150元上限使近期优势消失，说明收益主要来自高价低溢价的股性风格，"
        "不能把全部收益称为纯溢价Alpha。价格上限本身不是新候选策略。",
        "",
        "## 最大回撤",
        "",
        f"- 双低：{payload['drawdowns']['double_low']}。",
        f"- 纯低溢价：{payload['drawdowns']['low_premium']}。",
        "",
        "纯低溢价主要持有高转股价值、强正股驱动的股性券，因此上涨捕获更强，"
        "但债底保护更弱、回撤更深，也更容易进入强赎流程。",
        "",
        "## 公司行为事件预览",
        "",
    ])
    event = payload["event_preview"]
    if not event.get("available"):
        lines.append(f"事件预览不可用：{event.get('error')}。正式无事件曲线仍保留，但不把缺口当成无风险。")
    else:
        lines.extend([
            f"公告历史覆盖至{event['cutoff']}，正式退出债券"
            f"{event['coverage'].get('formal_exit_bonds')}只。以下仍为CAGR/回撤/夏普/换手：",
            "为公平比较，无事件正式曲线也截到同一公告覆盖日。",
            "",
            "| 策略 | 口径 | 全样本 | 2023+ | 2025+ |",
            "| --- | --- | ---: | ---: | ---: |",
        ])
        for name, label in (("double_low", "双低"), ("low_premium", "纯低溢价")):
            row = event["runs"][name]
            for mode, mode_label in (("plain", "无事件正式曲线"), ("event_aware", "事件感知预览")):
                lines.append(
                    f"| {label} | {mode_label} | {_metric_cell(row[mode]['full'])} | "
                    f"{_metric_cell(row[mode]['from_2023'])} | "
                    f"{_metric_cell(row[mode]['from_2025'])} |"
                )
        lines.extend([
            "",
            "纯低溢价的无事件曲线在2025+很强，但事件感知预览大幅回落，说明该信号"
            "会密集碰到正式赎回/到期边界。事件表仍是标题级审计口径，不能把预览值当最终真值；"
            "但它足以否决‘直接拿漂亮曲线替换主策略’。",
        ])

    lines.extend([
        "",
        "## 方法",
        "",
        "- 唯一核心变化：排序从 `bond_price + premium_pct` 改为最终 `premium_pct`，越低越优。",
        "- 与主策略相同：N=20、周频、2倍缓冲、距到期不少于1年、正股不低于2元。",
        "- 时序相同：信号日收盘计算分数，下一交易日开盘成交，调仓间固定份额。",
        "- 正式历史引擎会排除下一日无有效开盘价的候选；这避免虚构成交，但不等同于现实账户的冻结订单和未成交重试。",
        "- 主表成本：单边10bp；另报0/20/50/100bp压力。",
        "- 历史强赎正文金额、最后交易日和真实撮合仍未完整进入正式曲线。",
        "- `premium_pct` 是正式最终溢价：优先东财值，缺失时使用同日价格重建值。",
        "- 当前东财历史序列是本地最新回溯下载，没有逐日数据版本；供应商事后修订风险仍需保留。",
        "",
        "## 数据审计",
        "",
        f"- 面板 {payload['data_quality']['rows']} 行、{payload['data_quality']['bonds']} 只券，"
        f"日期-代码重复 {payload['data_quality']['duplicate_date_bond_rows']} 行。",
        f"- 最终 `premium_pct` 非空覆盖 {payload['data_quality']['premium_pct_coverage_pct']}%，"
        f"其中官方字段缺失、由同日重建值回退 {payload['data_quality']['fallback_rows']} 行。",
        "- 官方溢价、转股价值和债价来自同源字段，恒等式一致只能证明内部自洽，不等于独立数据验证。",
        "",
        "## 决策",
        "",
        "`REGIME_ONLY_KEEP_EXISTING_ATTACK_LEG_NOT_MAIN_REPLACEMENT`",
        "",
        "纯低溢价已经是RP_three中的进攻腿。本实验确认它能解释近年上涨捕获，"
        "同时再次确认单独持有的回撤和公司行为风险过高，因此不新增独立正式策略。",
    ])
    return "\n".join(lines) + "\n"


def _chart(navs: dict[str, pd.Series], path: Path) -> None:
    fig, axes = plt.subplots(2, 1, figsize=(11, 8), sharex=True,
                             gridspec_kw={"height_ratios": [2.2, 1.0]})
    colors = {"double_low": "#2f6f9f", "low_premium": "#c24d2c"}
    labels = {"double_low": "Double-low", "low_premium": "Low premium"}
    for name, nav in navs.items():
        values = nav.dropna() / nav.dropna().iloc[0]
        axes[0].plot(values.index, values.values, label=labels[name], color=colors[name])
        drawdown = values / values.cummax() - 1.0
        axes[1].plot(drawdown.index, drawdown.values * 100.0,
                     label=labels[name], color=colors[name])
    axes[0].set_title("Low-premium ablation, same filters and 10bp one-side cost")
    axes[0].set_ylabel("NAV")
    axes[0].legend()
    axes[0].grid(alpha=0.25)
    axes[1].set_ylabel("Drawdown (%)")
    axes[1].set_xlabel("Date")
    axes[1].grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run() -> dict:
    ensure_dirs()
    score, open_wide, close_wide = aligned_wides()
    panel = _panel()
    raw = make_score("raw").reindex(index=score.index, columns=score.columns)
    premium = build_low_premium_score(panel, score.index, score.columns)
    price = _build_price_wide(panel, score.index, score.columns)
    eligible = main_strategy_eligible(raw)
    signals = {"double_low": raw, "low_premium": premium}

    runs: dict[str, dict] = {}
    navs_10bp: dict[str, pd.Series] = {}
    plain_10bp_results = {}
    drawdowns = {}
    holdings = {}
    for name, signal in signals.items():
        runs[name] = {}
        for cost in COSTS_BPS:
            result = _run_one(signal, open_wide, close_wide, eligible, cost)
            runs[name][f"cost_{int(cost)}bp"] = {
                period: slice_result_metrics(result, start, end)
                for period, (start, end) in PERIODS.items()
            }
            if cost == 10.0:
                navs_10bp[name] = result.nav
                plain_10bp_results[name] = result
                drawdowns[name] = drawdown_episode(result.nav)
                holdings[name] = {
                    "full": holdings_summary(result),
                    "from_2025": holdings_summary(result, pd.Timestamp("2025-01-01")),
                }

    price_cap_stress = {}
    for cap in (150, 200):
        capped_eligible = eligible & price.le(float(cap)).fillna(False)
        capped = _run_one(premium, open_wide, close_wide, capped_eligible, 20.0)
        price_cap_stress[f"cap_{cap}"] = {
            period: slice_result_metrics(capped, start, end)
            for period, (start, end) in PERIODS.items()
            if period in {"years_2023_2024", "from_2025"}
        }

    event_preview = _event_preview(
        signals, plain_10bp_results, open_wide, close_wide, eligible,
    )
    payload = {
        "run_date": str(dt.date.today()),
        "data_start": str(score.index.min().date()),
        "data_end": str(score.index.max().date()),
        "status": "REGIME_ONLY_KEEP_EXISTING_ATTACK_LEG_NOT_MAIN_REPLACEMENT",
        "method": {
            "n_hold": N_HOLD,
            "freq": FREQ,
            "buffer_mult": BUFFER_MULT,
            "costs_bps_one_side": list(COSTS_BPS),
            "eligibility": "same main-strategy maturity and underlying-price mask",
            "execution": "signal close, next trading day open",
        },
        "runs": runs,
        "drawdowns": drawdowns,
        "holdings": holdings,
        "data_quality": data_quality_summary(panel),
        "price_cap_stress": price_cap_stress,
        "event_preview": event_preview,
    }

    stamp = dt.date.today().isoformat()
    json_path = REPORTS_DIR / f"low_premium_ablation_{stamp}.json"
    md_path = REPORTS_DIR / f"low_premium_ablation_{stamp}.md"
    png_path = REPORTS_DIR / f"low_premium_ablation_{stamp}.png"
    json_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(_report(payload), encoding="utf-8")
    _chart(navs_10bp, png_path)
    print({"json": str(json_path), "markdown": str(md_path), "chart": str(png_path)})
    return payload


if __name__ == "__main__":
    run()
