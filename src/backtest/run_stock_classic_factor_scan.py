"""Test preregistered stock-market classics as convertible-bond rankings.

Run from the repository root::

    py -3.14 -B -m src.backtest.run_stock_classic_factor_scan

The command writes research artifacts only.  It never changes the main
strategy, paper account, or dashboard.
"""
from __future__ import annotations

import copy
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.backtest.formal_contract import load_formal_terminal_context
from src.backtest.loader import aligned_wides
from src.backtest.portfolio import topn_target_builder
from src.backtest.recent_attribution import (
    build_opportunity_rows,
    complete_signal_windows,
)
from src.backtest.research_eligibility import observed_signal_day_mask
from src.backtest.run_factor_library_ic import (
    END_2024,
    START_2023,
    START_2025,
    _load_wides,
    _segment_series,
    assert_research_inputs_unchanged,
    attach_factor,
    benjamini_hochberg,
    factor_diagnostic,
    ic_only_diagnostic,
    new_factor_gate,
    research_fingerprint_bundle,
    statistical_support_veto,
    weekly_factor_statistics,
)
from src.backtest.run_factor_master_table import account_segments
from src.backtest.runner import run_cb_backtest
from src.config import REPORTS_DIR, ensure_dirs
from src.strategy.filters import main_strategy_eligible
from src.strategy.signals import make_score
from src.strategy.stock_classic_factors import (
    FACTOR_NAMES,
    build_stock_classic_factor_signals,
)

REPORT_DATE = "2026-08-03"
N_HOLD = 20
BUFFER_MULT = 2.0
COSTS_BPS = (10, 20, 50)

SEGMENTS = {
    "development_2018_2022": (None, pd.Timestamp("2022-12-30")),
    "historical_validation_2023_2024": (START_2023, END_2024),
    "from_2023": (START_2023, None),
    "historical_holdout_2025_plus": (START_2025, None),
}

FACTOR_META = {
    "stock_momentum_12_1": {
        "name_zh": "正股12-1动量",
        "category": "动量",
        "principle": "股票中期赢家可能延续强势，转债通过股性承接部分趋势。",
        "formula": "score = -compound(stock_return[t-251:t-21])",
        "direction": "分数越低越优，即过去12个月扣除最近1个月后涨幅越高越优",
        "data": "正股未复权收盘价、转债与正股映射",
        "risk": "股性弱的转债传导有限；停牌使有效观测减少；未复权价格需过滤公司行为跳变。",
        "source": "https://onlinelibrary.wiley.com/doi/10.1111/j.1540-6261.1993.tb04702.x",
    },
    "stock_reversal_20": {
        "name_zh": "正股20日反转",
        "category": "短期反转",
        "principle": "股票短期超涨超跌可能均值回归，转债价格可能滞后或缓冲该过程。",
        "formula": "score = compound(stock_return[t-19:t])",
        "direction": "分数越低越优，即最近一个月跌幅更大的正股对应转债优先",
        "data": "正股未复权收盘价、转债与正股映射",
        "risk": "容易买入基本面持续恶化的股票；与信用尾部风险可能方向冲突。",
        "source": "https://onlinelibrary.wiley.com/doi/abs/10.1111/j.1540-6261.1990.tb05110.x",
    },
    "stock_lowvol_60": {
        "name_zh": "正股60日低波",
        "category": "低风险异象",
        "principle": "股票低波动异象若存在，可能经正股弹性和信用质量传递到转债。",
        "formula": "score = std(stock_daily_return, 60) * sqrt(244)",
        "direction": "分数越低越优",
        "data": "正股未复权收盘价、转债与正股映射",
        "risk": "可能只是行业或市值暴露；与已有正股下行波动因子相近但不等同。",
        "source": "https://onlinelibrary.wiley.com/doi/abs/10.1111/j.1540-6261.2006.00836.x",
    },
    "stock_max_return_20": {
        "name_zh": "正股20日MAX",
        "category": "彩票偏好",
        "principle": "近期出现极端单日上涨的股票带有彩票型偏好，高MAX可能被追捧并对应较低后续收益。",
        "formula": "score = max(stock_daily_return, 20)",
        "direction": "分数越低越优",
        "data": "正股未复权收盘价、转债与正股映射",
        "risk": "A股涨跌停会造成大量并列值；转债的凸性可能使彩票偏好传导方向改变。",
        "source": "https://pages.stern.nyu.edu/~rwhitela/papers/max%20jfe11.pdf",
    },
    "stock_skewness_60": {
        "name_zh": "正股60日偏度",
        "category": "彩票偏好",
        "principle": "高正偏收益分布具有彩票特征，投资者偏好可能压低后续预期收益。",
        "formula": "score = skew(stock_daily_return, 60)",
        "direction": "分数越低越优",
        "data": "正股未复权收盘价、转债与正股映射",
        "risk": "这里只是已实现总偏度代理，不是论文中的预期特质偏度，经济含义更弱。",
        "source": "https://academic.oup.com/rfs/article-abstract/23/1/169/1578688",
    },
}

BLOCKED_FACTORS = {
    "stock_book_to_market": {
        "name_zh": "正股账面市值比",
        "category": "价值",
        "formula": "book_equity / point_in_time_market_cap",
        "data": "逐时点财报、披露时间、逐日总市值",
        "reason": "缺少可复现的历史逐时点财报和市值快照",
    },
    "stock_profitability": {
        "name_zh": "正股盈利质量",
        "category": "质量",
        "formula": "profitability or ROE known at signal date",
        "data": "逐时点财报及公告时间",
        "reason": "当前财务接口不能证明历史信号日当时已知版本",
    },
    "stock_investment_growth": {
        "name_zh": "正股资产增长",
        "category": "投资",
        "formula": "year_on_year total_asset growth",
        "data": "逐时点资产负债表及公告时间",
        "reason": "缺少带修订版本和公告时间的历史资产序列",
    },
    "stock_size_market_cap": {
        "name_zh": "正股市值",
        "category": "规模",
        "formula": "point_in_time float or total market cap",
        "data": "逐日股本结构和价格",
        "reason": "只有价格不足以重建除权、增发和限售变化后的逐日市值",
    },
}


def _segment_diagnostics(rows: pd.DataFrame, stats: dict) -> dict[str, dict]:
    return {
        "development_2018_2022": factor_diagnostic(
            rows, end=pd.Timestamp("2022-12-30"), weekly_stats=stats,
        ),
        "historical_validation_2023_2024": factor_diagnostic(
            rows, START_2023, END_2024, weekly_stats=stats,
        ),
        "from_2023": factor_diagnostic(
            rows, START_2023, weekly_stats=stats,
        ),
        "historical_holdout_2025_plus": factor_diagnostic(
            rows, START_2025, weekly_stats=stats,
        ),
    }


def _relation_diagnostics(
    rows: pd.DataFrame,
    stats: dict,
    key: str,
) -> dict[str, dict]:
    return {
        segment: ic_only_diagnostic(
            _segment_series(stats[key], rows, start, end)
        )
        for segment, (start, end) in SEGMENTS.items()
    }


def apply_batch_fdr(results: dict[str, dict]) -> None:
    """Apply BH-FDR only across this five-factor preregistered batch."""
    for segment in (
        "historical_validation_2023_2024",
        "historical_holdout_2025_plus",
    ):
        q_values = benjamini_hochberg({
            name: result["diagnostics"][segment].get("rank_ic_hac_p")
            for name, result in results.items()
        })
        for name, value in q_values.items():
            results[name]["diagnostics"][segment][
                "rank_ic_fdr_q_batch"
            ] = value


def batch_statistical_veto(result: dict, q_max: float = 0.10) -> dict:
    """Reuse the project veto while labelling the FDR scope honestly."""
    source = copy.deepcopy(result["diagnostics"])
    shadow = {
        "diagnostics": {
            "years_2023_2024": source["historical_validation_2023_2024"],
            "from_2025": source["historical_holdout_2025_plus"],
        }
    }
    for segment in ("years_2023_2024", "from_2025"):
        shadow["diagnostics"][segment]["rank_ic_fdr_q_all"] = shadow[
            "diagnostics"
        ][segment].get("rank_ic_fdr_q_batch")
    veto = statistical_support_veto(shadow, q_max=q_max)
    veto["kind"] = "PREREGISTERED_BATCH_FDR_VETO"
    veto["fdr_scope"] = list(FACTOR_NAMES)
    return veto


def account_research_allowed(gate: dict, veto: dict) -> bool:
    return bool(gate.get("passed")) and bool(veto.get("passed"))


def _strict_account_input_dates(*frames: pd.DataFrame) -> pd.DatetimeIndex:
    """Return every date that can affect a strict account path or its targets."""
    dates = pd.DatetimeIndex([])
    for frame in frames:
        dates = dates.union(pd.DatetimeIndex(frame.index).dropna().normalize())
    dates = dates.sort_values()
    if not len(dates):
        raise ValueError("严格账户回测没有可验证的输入日期")
    return dates


def _run_strict_accounts(
    raw: pd.DataFrame,
    open_wide: pd.DataFrame,
    close_wide: pd.DataFrame,
    eligible: pd.DataFrame,
    score: pd.DataFrame,
) -> dict:
    """Run terminal-safe continuous-weight paths after all research gates."""
    account_dates = _strict_account_input_dates(
        raw,
        open_wide,
        close_wide,
        eligible,
        score,
    )
    account_cutoff = pd.Timestamp(account_dates.max()).normalize()
    try:
        context = load_formal_terminal_context(
            account_dates,
        )
        actions = context["corporate_actions"]
        recoveries = context["account_dependent_recovery"]
        last_trade_dates = context["last_trade_date"]
    except Exception as exc:
        return {
            "status": "BLOCKED_TERMINAL_DATA",
            "costs": {},
            "errors": [f"{type(exc).__name__}:{exc}"],
        }

    costs: dict[str, dict] = {}
    errors: list[str] = []
    factor_eligible = eligible & score.notna()
    for cost in COSTS_BPS:
        try:
            result = run_cb_backtest(
                raw,
                open_wide,
                close_wide,
                n_hold=N_HOLD,
                freq="W",
                cost_bps=float(cost),
                eligible_wide=factor_eligible,
                target_weight_builder=topn_target_builder(
                    score,
                    factor_eligible,
                    N_HOLD,
                    BUFFER_MULT,
                    coverage_floor=0.6,
                ),
                freeze_targets=True,
                corporate_actions=actions,
                account_dependent_recovery=recoveries,
                terminal_account_capital_cny=100_000,
                last_trade_date=last_trade_dates,
                terminal_evidence_mode="strict",
            )
            nav_dates = pd.DatetimeIndex(result.nav.index).dropna().normalize()
            if len(nav_dates) and nav_dates.max() > account_cutoff:
                raise RuntimeError(
                    "严格账户净值超过终值闸门已验证截止："
                    f"{nav_dates.max().date()} > {account_cutoff.date()}"
                )
            costs[f"{cost}bp"] = account_segments(
                result.nav,
                result.turnover,
            )
        except Exception as exc:
            errors.append(f"{cost}bp:{type(exc).__name__}:{exc}")
    if errors or len(costs) != len(COSTS_BPS):
        return {
            "status": "BLOCKED_TERMINAL_OR_BACKTEST",
            "costs": {},
            "errors": errors,
            "discarded_cost_results": len(costs),
        }
    return {
        "status": "HISTORICAL_CONTINUOUS_WEIGHT_TESTED",
        "account_model": "continuous_weight_research_path",
        "executable_account": False,
        "costs": costs,
        "errors": [],
    }


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if np.isfinite(float(value)) else None
    if isinstance(value, (pd.Timestamp, dt.datetime, dt.date)):
        return value.isoformat()
    return value


def _phase_text(result: dict, field: str, digits: int = 4) -> str:
    values = []
    for segment in (
        "development_2018_2022",
        "historical_validation_2023_2024",
        "historical_holdout_2025_plus",
    ):
        value = result["diagnostics"][segment].get(field)
        values.append("NA" if value is None else f"{float(value):.{digits}f}")
    return " / ".join(values)


def _account_text(account: dict, cost: int) -> str:
    if account.get("status") != "TESTED":
        return "未运行（IC/统计闸门未通过）"
    block = account["costs"][f"{cost}bp"]
    full = block["full"]
    validation = block["historical_validation_2023_2024"]
    holdout = block["historical_holdout_2025_plus"]
    return (
        f"全样本CAGR {full['cagr_pct']}%, Sharpe {full['sharpe']}, "
        f"MDD {full['max_drawdown_pct']}%; "
        f"2023-24 CAGR {validation['cagr_pct']}%, Sharpe {validation['sharpe']}; "
        f"2025+ CAGR {holdout['cagr_pct']}%, Sharpe {holdout['sharpe']}"
    )


def _table_rows(results: dict[str, dict]) -> list[dict]:
    rows: list[dict] = []
    for name in FACTOR_NAMES:
        result = results[name]
        meta = result["meta"]
        rel = result["relationships"]
        account = result["account"]
        turnover = "NA"
        if account.get("status") == "TESTED":
            turnover = str(
                account["costs"]["20bp"]["full"].get(
                    "annual_turnover_pct", "NA"
                )
            )
        rows.append({
            "因子名称": f"{meta['name_zh']} ({name})",
            "因子类别": meta["category"],
            "原理与公式": f"{meta['principle']} {meta['formula']}",
            "排序方向": meta["direction"],
            "所需数据": meta["data"],
            "覆盖率_开发_验证_留出_pct": _phase_text(result, "coverage_pct", 2),
            "RankIC_开发_验证_留出": _phase_text(result, "rank_ic_mean"),
            "ICIR_开发_验证_留出": _phase_text(result, "rank_ic_ir"),
            "Q1_Q5周收益差_开发_验证_留出_pct": _phase_text(
                result, "q1_minus_q5_weekly_pct"
            ),
            "与双低相关性_2023加": rel["double_low_rank_correlation"][
                "from_2023"
            ].get("rank_ic_mean"),
            "控制双低后增量IC_2023加": rel["incremental_ic"][
                "from_2023"
            ].get("rank_ic_mean"),
            "年化换手率_pct": turnover,
            "10bp回测表现": _account_text(account, 10),
            "20bp回测表现": _account_text(account, 20),
            "50bp回测表现": _account_text(account, 50),
            "已知风险": meta["risk"],
            "测试状态": result["status"],
            "最终结论": result["conclusion"],
        })
    for name, meta in BLOCKED_FACTORS.items():
        rows.append({
            "因子名称": f"{meta['name_zh']} ({name})",
            "因子类别": meta["category"],
            "原理与公式": meta["formula"],
            "排序方向": "未测试，不冻结方向",
            "所需数据": meta["data"],
            "覆盖率_开发_验证_留出_pct": "NA",
            "RankIC_开发_验证_留出": "NA",
            "ICIR_开发_验证_留出": "NA",
            "Q1_Q5周收益差_开发_验证_留出_pct": "NA",
            "与双低相关性_2023加": None,
            "控制双低后增量IC_2023加": None,
            "年化换手率_pct": "NA",
            "10bp回测表现": "BLOCKED",
            "20bp回测表现": "BLOCKED",
            "50bp回测表现": "BLOCKED",
            "已知风险": meta["reason"],
            "测试状态": "BLOCKED_POINT_IN_TIME_DATA",
            "最终结论": "没有逐时点数据，不得用当前快照回填历史。",
        })
    return rows


def markdown_table(frame: pd.DataFrame) -> str:
    """Render a dependency-free GitHub Markdown table."""
    def cell(value) -> str:
        if value is None or (isinstance(value, float) and not np.isfinite(value)):
            return "NA"
        return str(value).replace("\n", " ").replace("|", "\\|")

    headers = [cell(column) for column in frame.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in frame.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(cell(value) for value in row) + " |")
    return "\n".join(lines)


def _markdown(payload: dict, table: pd.DataFrame) -> str:
    tested = [
        name for name in FACTOR_NAMES
        if payload["results"][name]["account"].get("status") == "TESTED"
    ]
    mechanical = [
        name for name in FACTOR_NAMES
        if payload["results"][name]["gate"].get("passed")
    ]
    lines = [
        "# 股票市场经典因子迁移到可转债：固定口径实验",
        "",
        f"> 生成时间：{payload['generated_at']}；数据截止：{payload['data_cutoff']}。",
        "> 2023-2024仅称历史验证，2025+仅称历史留出，不是真正样本外。",
        "",
        "## 研究问题与口径",
        "",
        "这次不是扫描股票因子库，而是在看结果前固定五个经典定义、窗口和方向：",
        "12-1动量、20日反转、60日低波、20日MAX、60日偏度。因子先作用于正股，",
        "再映射到对应转债做横截面排序。所有因子使用与主策略相同的资格过滤，周末信号日",
        "冻结名单，下一交易日开盘成交。正股单日绝对收益超过22%的观测被当作未复权公司",
        "行为疑点而置空，不做前向填充。",
        "",
        "收益标签是本周下一交易日开盘到下周下一交易日开盘。先检查覆盖率、Rank IC、",
        "ICIR、Q1-Q5、与双低相关性和控制双低后的增量IC；五个候选统一做BH-FDR。",
        "机械IC闸门和统计支持闸门都通过后，才允许运行10/20/50bp严格终值账户回测。",
        "",
        "## 总表",
        "",
        markdown_table(table),
        "",
        "## 结果判断",
        "",
        f"- 机械IC闸门通过：{', '.join(mechanical) if mechanical else '无'}。",
        f"- 最终获准运行严格账户：{', '.join(tested) if tested else '无'}。",
    ]
    for name in FACTOR_NAMES:
        result = payload["results"][name]
        d1 = result["diagnostics"]["historical_validation_2023_2024"]
        d2 = result["diagnostics"]["historical_holdout_2025_plus"]
        lines.append(
            f"- {result['meta']['name_zh']}：2023-24 IC={d1.get('rank_ic_mean')}，"
            f"2025+ IC={d2.get('rank_ic_mean')}，状态={result['status']}。"
        )
    lines.extend([
        "",
        "即使某个阶段收益看起来不错，也不能绕过IC稳定性、FDR和终值证据闸门。",
        "本实验不把任何新因子接入主策略、纸面账户或仪表盘，也没有调整窗口、方向或权重。",
        "",
        "## 数据阻断",
        "",
        "账面市值比、盈利质量、资产增长和正股市值没有被删除，而是明确保留为",
        "`BLOCKED_POINT_IN_TIME_DATA`。当前数据不能证明历史信号日当时已知的财报版本、",
        "公告时间和股本结构，用今天的快照回填过去会制造未来函数。",
        "",
        "## 论文原点与迁移边界",
        "",
        "- [中期动量：Jegadeesh and Titman (1993)](https://onlinelibrary.wiley.com/doi/10.1111/j.1540-6261.1993.tb04702.x)",
        "- [短期反转：Jegadeesh (1990)](https://onlinelibrary.wiley.com/doi/abs/10.1111/j.1540-6261.1990.tb05110.x)",
        "- [低波动：Ang et al. (2006)](https://onlinelibrary.wiley.com/doi/abs/10.1111/j.1540-6261.2006.00836.x)",
        "- [MAX彩票偏好：Bali, Cakici and Whitelaw (2011)](https://pages.stern.nyu.edu/~rwhitela/papers/max%20jfe11.pdf)",
        "- [预期特质偏度：Boyer, Mitton and Vorkink (2010)](https://academic.oup.com/rfs/article-abstract/23/1/169/1578688)",
        "",
        "这些论文研究的是股票横截面，不保证同一关系会机械传导到可转债。转债还有债底、",
        "转股溢价、强赎、到期和流动性约束，所以本轮结论只对这里固定的代理定义负责。",
    ])
    return "\n".join(lines) + "\n"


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
    ensure_dirs()
    before = research_fingerprint_bundle()
    score, open_wide, close_wide = aligned_wides()
    raw = make_score("raw").reindex(index=score.index, columns=score.columns)
    raw.columns = raw.columns.astype(str)
    open_wide = open_wide.reindex(index=raw.index, columns=raw.columns)
    close_wide = close_wide.reindex(index=raw.index, columns=raw.columns)
    eligible = main_strategy_eligible(raw) & observed_signal_day_mask(
        raw,
        close_wide,
    )
    windows = complete_signal_windows(close_wide.index, freq="W")
    base_rows = build_opportunity_rows(
        raw,
        open_wide,
        close_wide,
        eligible,
        windows,
        n_hold=N_HOLD,
        buffer_mult=BUFFER_MULT,
        missing_exit_policy="drop",
    )
    loaded = _load_wides(raw.index, raw.columns)
    stock_close = loaded[3]
    signals = build_stock_classic_factor_signals(stock_close)
    if tuple(signals) != FACTOR_NAMES:
        raise RuntimeError("stock classic factor batch changed after preregistration")

    results: dict[str, dict] = {}
    for name in FACTOR_NAMES:
        print(f"[stock-classic] IC {name}")
        rows = attach_factor(base_rows, signals[name])
        stats = weekly_factor_statistics(rows)
        results[name] = {
            "meta": FACTOR_META[name],
            "diagnostics": _segment_diagnostics(rows, stats),
            "relationships": {
                "double_low_rank_correlation": _relation_diagnostics(
                    rows, stats, "baseline_correlation",
                ),
                "incremental_ic": _relation_diagnostics(
                    rows, stats, "incremental_ic",
                ),
            },
        }

    apply_batch_fdr(results)
    for name in FACTOR_NAMES:
        result = results[name]
        result["gate"] = new_factor_gate(
            {
                "pre_2023": result["diagnostics"]["development_2018_2022"],
                "years_2023_2024": result["diagnostics"][
                    "historical_validation_2023_2024"
                ],
                "from_2023": result["diagnostics"]["from_2023"],
                "from_2025": result["diagnostics"][
                    "historical_holdout_2025_plus"
                ],
            },
            {
                "years_2023_2024": result["diagnostics"][
                    "historical_validation_2023_2024"
                ],
                "from_2025": result["diagnostics"][
                    "historical_holdout_2025_plus"
                ],
            },
            incremental={
                "years_2023_2024": result["relationships"]["incremental_ic"][
                    "historical_validation_2023_2024"
                ],
                "from_2023": result["relationships"]["incremental_ic"][
                    "from_2023"
                ],
                "from_2025": result["relationships"]["incremental_ic"][
                    "historical_holdout_2025_plus"
                ],
            },
        )
        result["statistical_veto"] = batch_statistical_veto(result)
        if account_research_allowed(result["gate"], result["statistical_veto"]):
            print(f"[stock-classic] strict accounts {name}")
            result["account"] = _run_strict_accounts(
                raw,
                open_wide,
                close_wide,
                eligible,
                signals[name],
            )
            result["status"] = result["account"]["status"]
            result["conclusion"] = (
                "通过IC与统计闸门；账户结果仅为历史研究候选，不自动接入策略。"
                if result["status"] == "HISTORICAL_CONTINUOUS_WEIGHT_TESTED"
                else "通过IC闸门，但严格终值或历史路径测试被阻断，不发布代理业绩。"
            )
        else:
            result["account"] = {
                "status": "NOT_RUN_IC_GATE",
                "costs": {},
                "errors": [],
            }
            result["status"] = (
                "REJECTED_STATISTICAL_VETO"
                if result["gate"].get("passed")
                else "REJECTED_IC_GATE"
            )
            result["conclusion"] = (
                "固定定义未通过统一闸门；停止在IC层，不运行账户，不进入组合或机器学习。"
            )

    after = research_fingerprint_bundle()
    assert_research_inputs_unchanged(before, after)
    data_cutoff = str(pd.Timestamp(raw.dropna(how="all").index.max()).date())
    payload = _json_safe({
        "generated_at": dt.datetime.now().astimezone().isoformat(
            timespec="seconds"
        ),
        "data_cutoff": data_cutoff,
        "protocol": {
            "frozen_before_results": True,
            "factor_names": list(FACTOR_NAMES),
            "main_strategy_eligibility": True,
            "frequency": "weekly",
            "target_list": "frozen_on_signal_date",
            "execution": "next_trading_day_open",
            "n_hold": N_HOLD,
            "buffer_mult": BUFFER_MULT,
            "costs_bps": list(COSTS_BPS),
            "periods": {
                "development": "2018-2022",
                "historical_validation": "2023-2024",
                "historical_holdout": "2025+",
            },
            "direction_or_window_scan": False,
            "fdr": "Benjamini-Hochberg across five preregistered candidates",
            "account_rule": "run only after mechanical and statistical IC gates",
            "stock_return_guard_abs": 0.22,
        },
        "fingerprints": before,
        "results": results,
        "blocked_point_in_time_factors": BLOCKED_FACTORS,
        "honest_boundaries": [
            "2023-2024 and 2025+ are historical splits, not true out-of-sample evidence.",
            "The five candidates are new in this batch, but project-level factor mining predates it.",
            "Stock papers do not establish the same effect in convertible bonds.",
            "No factor in this batch is connected to the main strategy, paper account, or dashboard.",
        ],
    })
    table = pd.DataFrame(_table_rows(results))
    json_path = REPORTS_DIR / f"stock_classic_factor_scan_{report_date}.json"
    csv_path = REPORTS_DIR / f"stock_classic_factor_scan_{report_date}.csv"
    md_path = REPORTS_DIR / f"stock_classic_factor_scan_{report_date}.md"
    _atomic_write_text(
        json_path,
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
    )
    _atomic_write_csv(csv_path, table)
    _atomic_write_text(md_path, _markdown(payload, table))
    print(f"[stock-classic] wrote {json_path}")
    print(f"[stock-classic] wrote {csv_path}")
    print(f"[stock-classic] wrote {md_path}")
    return payload


def main() -> int:
    run()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
