"""Run rate/index attribution and main-strategy counterfactuals.

Usage from the repository root::

    py -3.14 -B -m src.backtest.run_rate_attribution

This is descriptive research.  It does not change the strategy, paper account,
or formal dashboard.
"""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.backtest.benchmark import load_cbond_index
from src.backtest.loader import aligned_wides
from src.backtest.metrics import compute_metrics
from src.backtest.rate_attribution import (
    active_performance,
    annual_attribution,
    build_weekly_frame,
    hac_ols,
    joint_regime_summary,
    model_term_scaled,
    rate_regime_summary,
    rolling_exposures,
)
from src.backtest.runner import run_cb_backtest
from src.config import REPORTS_DIR, ensure_dirs
from src.data.macro import load_cgb_10y_yield, load_csi300_index
from src.strategy.filters import build_filter_masks, combine, main_strategy_eligible
from src.strategy.signals import make_score

N_HOLD = 20
FREQ = "W"
BUFFER = 2.0
COST_BPS = 10.0
HAC_LAG = 4
PERIODS = {
    "full": (None, None),
    "through_2022": (None, pd.Timestamp("2022-12-30")),
    "from_2023": (pd.Timestamp("2023-01-01"), None),
    "from_2025": (pd.Timestamp("2025-01-01"), None),
}
PERIOD_LABELS = {
    "full": "全样本",
    "through_2022": "截至2022年",
    "from_2023": "2023年以来",
    "from_2025": "2025年以来",
}
VARIANT_LABELS = {
    "formal": "正式主策略",
    "zero_cost": "同策略、零交易成本",
    "strict_top20": "取消缓冲、严格前20",
    "maturity_only": "取消正股质量筛",
}


def _raw_coverage_limit(
    raw_ends: dict[str, pd.Timestamp],
) -> tuple[str, pd.Timestamp, str]:
    if not raw_ends:
        raise ValueError("raw_ends must not be empty")
    normalised = {
        name: pd.Timestamp(value).normalize()
        for name, value in raw_ends.items()
    }
    limiting_end = min(normalised.values())
    limiting_names = [
        name for name, value in normalised.items()
        if value == limiting_end
    ]
    limiting_label = "、".join(limiting_names)
    if len(limiting_names) == len(normalised):
        note = (
            f"{len(normalised)}条原始序列共同截至{limiting_end.date()}，"
            "并剔除未完整W-FRI自然周。"
        )
    else:
        note = (
            f"周频共同样本受最早原始序列“{limiting_label}”"
            f"（{limiting_end.date()}）约束，并剔除未完整W-FRI自然周。"
        )
    return limiting_label, limiting_end, note


def _period_slice(frame: pd.DataFrame, start, end) -> pd.DataFrame:
    out = frame
    if start is not None:
        out = out.loc[out.index >= start]
    if end is not None:
        out = out.loc[out.index <= end]
    return out


def _model_pack(frame: pd.DataFrame) -> dict:
    return {
        "cb_rate_only": hac_ols(
            frame, "cb_return", ["yield_change_bp"], max_lag=HAC_LAG,
        ),
        "cb_rate_equity": hac_ols(
            frame, "cb_return", ["yield_change_bp", "equity_return"], max_lag=HAC_LAG,
        ),
        "strategy_cb_only": hac_ols(
            frame, "strategy_return", ["cb_return"], max_lag=HAC_LAG,
        ),
        "strategy_full": hac_ols(
            frame, "strategy_return",
            ["cb_return", "yield_change_bp", "equity_return"], max_lag=HAC_LAG,
        ),
        "active_style": hac_ols(
            frame, "active_return", ["yield_change_bp", "equity_return"], max_lag=HAC_LAG,
        ),
    }


def _slice_result_metrics(result, start, end) -> dict:
    nav = result.nav.sort_index()
    in_period = nav.index
    if start is not None:
        in_period = in_period[in_period >= start]
    if end is not None:
        in_period = in_period[in_period <= end]
    if not len(in_period):
        return {}
    first = in_period[0]
    prior = nav.index[nav.index < first]
    base = prior[-1] if len(prior) else first
    nav_slice = nav.loc[(nav.index >= base) & (nav.index <= in_period[-1])]
    turnover = result.turnover
    turnover = turnover.loc[(turnover.index >= first) & (turnover.index <= in_period[-1])]
    return compute_metrics(nav_slice, turnover)


def _run_counterfactuals(raw, open_w, close_w) -> tuple[dict, object]:
    formal_eligible = main_strategy_eligible(raw)
    maturity_only = combine(build_filter_masks(raw), ["maturity"])
    common = dict(
        score_wide=raw,
        open_wide=open_w,
        close_wide=close_w,
        n_hold=N_HOLD,
        freq=FREQ,
    )
    runs = {
        "formal": run_cb_backtest(
            **common, cost_bps=COST_BPS, eligible_wide=formal_eligible,
            buffer_mult=BUFFER,
        ),
        "zero_cost": run_cb_backtest(
            **common, cost_bps=0.0, eligible_wide=formal_eligible,
            buffer_mult=BUFFER,
        ),
        "strict_top20": run_cb_backtest(
            **common, cost_bps=COST_BPS, eligible_wide=formal_eligible,
            buffer_mult=1.0,
        ),
        "maturity_only": run_cb_backtest(
            **common, cost_bps=COST_BPS, eligible_wide=maturity_only,
            buffer_mult=BUFFER,
        ),
    }
    packed: dict[str, dict] = {}
    for key, result in runs.items():
        packed[key] = {
            period: _slice_result_metrics(result, start, end)
            for period, (start, end) in PERIODS.items()
        }
    formal = packed["formal"]["full"]
    packed["marginal_differences"] = {
        "cost_drag_cagr_pct": round(
            packed["zero_cost"]["full"]["cagr_pct"] - formal["cagr_pct"], 2,
        ),
        "buffer_cagr_effect_pct": round(
            formal["cagr_pct"] - packed["strict_top20"]["full"]["cagr_pct"], 2,
        ),
        "buffer_turnover_reduction_pct": round(
            packed["strict_top20"]["full"]["annual_turnover_pct"]
            - formal["annual_turnover_pct"], 2,
        ),
        "stock_quality_cagr_effect_pct": round(
            formal["cagr_pct"] - packed["maturity_only"]["full"]["cagr_pct"], 2,
        ),
        "stock_quality_drawdown_improvement_pct": round(
            formal["max_drawdown_pct"]
            - packed["maturity_only"]["full"]["max_drawdown_pct"], 2,
        ),
        "from_2025_cost_drag_cagr_pct": round(
            packed["zero_cost"]["from_2025"]["cagr_pct"]
            - packed["formal"]["from_2025"]["cagr_pct"], 2,
        ),
        "from_2025_buffer_cagr_effect_pct": round(
            packed["formal"]["from_2025"]["cagr_pct"]
            - packed["strict_top20"]["from_2025"]["cagr_pct"], 2,
        ),
        "from_2025_stock_quality_cagr_effect_pct": round(
            packed["formal"]["from_2025"]["cagr_pct"]
            - packed["maturity_only"]["from_2025"]["cagr_pct"], 2,
        ),
        "from_2025_stock_quality_drawdown_improvement_pct": round(
            packed["formal"]["from_2025"]["max_drawdown_pct"]
            - packed["maturity_only"]["from_2025"]["max_drawdown_pct"], 2,
        ),
    }
    return packed, runs["formal"]


def _round_records(frame: pd.DataFrame, digits: int = 4) -> list[dict]:
    out = frame.copy()
    for column in out.select_dtypes(include=[np.number]).columns:
        out[column] = out[column].round(digits)
    return out.to_dict(orient="records")


def _safe_json(value):
    if isinstance(value, dict):
        return {str(k): _safe_json(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_safe_json(v) for v in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value) if np.isfinite(value) else None
    if isinstance(value, pd.Timestamp):
        return str(value.date())
    return value


def _fmt(value, digits=2, suffix="") -> str:
    if value is None or not np.isfinite(float(value)):
        return "—"
    return f"{float(value):.{digits}f}{suffix}"


def _model_table(models: dict[str, dict]) -> pd.DataFrame:
    rows = []
    for period, pack in models.items():
        cb = pack["cb_rate_equity"]
        cb_uncontrolled = pack["cb_rate_only"]
        strategy = pack["strategy_full"]
        active = pack["active_style"]
        cb_rate = model_term_scaled(cb, "yield_change_bp", 10.0 * 100.0)
        cb_rate_uncontrolled = model_term_scaled(
            cb_uncontrolled, "yield_change_bp", 10.0 * 100.0,
        )
        active_rate = model_term_scaled(active, "yield_change_bp", 10.0 * 100.0)
        rows.append({
            "期间": PERIOD_LABELS[period],
            "周数": cb["n"],
            "未控权益：收益率上行10bp影响": cb_rate_uncontrolled["effect"],
            "未控权益t值": cb_rate_uncontrolled["hac_t"],
            "控制权益：收益率上行10bp影响": cb_rate["effect"],
            "控制权益t值": cb_rate["hac_t"],
            "指数权益Beta": cb["terms"]["equity_return"]["coefficient"],
            "指数模型R2": cb["r_squared"],
            "策略对转债指数Beta": strategy["terms"]["cb_return"]["coefficient"],
            "策略统计Alpha年化": strategy["intercept_annualized_pct"],
            "主动超额：收益率上行10bp影响": active_rate["effect"],
            "主动利率t值": active_rate["hac_t"],
            "主动权益倾斜Beta": active["terms"]["equity_return"]["coefficient"],
            "策略模型R2": strategy["r_squared"],
        })
    return pd.DataFrame(rows)


def _counterfactual_table(counterfactuals: dict) -> pd.DataFrame:
    rows = []
    for key in VARIANT_LABELS:
        row = {"变体": VARIANT_LABELS[key]}
        for period in ("full", "from_2023", "from_2025"):
            metrics = counterfactuals[key][period]
            prefix = PERIOD_LABELS[period]
            row[f"{prefix}CAGR"] = metrics.get("cagr_pct")
            row[f"{prefix}回撤"] = metrics.get("max_drawdown_pct")
            row[f"{prefix}夏普"] = metrics.get("sharpe")
        row["全样本年换手"] = counterfactuals[key]["full"].get("annual_turnover_pct")
        rows.append(row)
    return pd.DataFrame(rows)


def _markdown_report(payload: dict, model_table: pd.DataFrame,
                     counter_table: pd.DataFrame, annual: pd.DataFrame,
                     regimes: pd.DataFrame, joint: pd.DataFrame) -> str:
    full_model = payload["models"]["full"]
    cb_controlled = full_model["cb_rate_equity"]
    cb_uncontrolled = full_model["cb_rate_only"]
    strategy_model = full_model["strategy_full"]
    strategy_simple = full_model["strategy_cb_only"]
    active_model = full_model["active_style"]
    cb_rate = model_term_scaled(cb_controlled, "yield_change_bp", 10.0 * 100.0)
    cb_rate_uncontrolled = model_term_scaled(
        cb_uncontrolled, "yield_change_bp", 10.0 * 100.0,
    )
    active_rate = model_term_scaled(active_model, "yield_change_bp", 10.0 * 100.0)
    equity_beta = cb_controlled["terms"]["equity_return"]["coefficient"]
    cb_beta = strategy_model["terms"]["cb_return"]["coefficient"]
    marginal = payload["counterfactuals"]["marginal_differences"]
    formal = payload["counterfactuals"]["formal"]["full"]

    model_show = model_table.copy()
    for column in model_show.columns[2:]:
        if "R2" in column:
            model_show[column] = model_show[column].map(lambda x: _fmt(x, 3))
        else:
            model_show[column] = model_show[column].map(lambda x: _fmt(x, 3))
    cf_show = counter_table.copy()
    for column in cf_show.columns[1:]:
        cf_show[column] = cf_show[column].map(lambda x: _fmt(x, 2))
    annual_show = annual.copy()
    annual_show.columns = [
        "年份", "周数", "年初利率%", "年末利率%", "利率变化bp",
        "转债指数%", "主策略%", "几何超额%", "对数超额贡献", "沪深300%",
    ]
    for column in annual_show.columns[2:]:
        annual_show[column] = annual_show[column].map(lambda x: _fmt(x, 2))
    regime_show = regimes.rename(columns={
        "regime": "利率情景", "weeks": "周数",
        "mean_yield_change_bp": "平均利率变化bp",
        "cb_mean_weekly_pct": "指数周均%",
        "strategy_mean_weekly_pct": "策略周均%",
        "active_mean_weekly_pct": "主动超额周均%",
        "equity_mean_weekly_pct": "沪深300周均%",
        "cb_positive_week_pct": "指数上涨周占比%",
    })
    regime_show["利率情景"] = regime_show["利率情景"].map({
        "falling": "收益率单周下行≥5bp", "stable": "收益率单周变化在±5bp内",
        "rising": "收益率单周上行≥5bp",
    })
    for column in regime_show.columns[2:]:
        regime_show[column] = regime_show[column].map(lambda x: _fmt(x, 3))
    joint_show = joint.rename(columns={
        "regime": "联合情景", "weeks": "周数",
        "mean_yield_change_bp": "平均利率变化bp",
        "cb_mean_weekly_pct": "指数周均%",
        "strategy_mean_weekly_pct": "策略周均%",
        "active_mean_weekly_pct": "主动超额周均%",
        "equity_mean_weekly_pct": "沪深300周均%",
        "cb_positive_week_pct": "指数上涨周占比%",
    })
    joint_names = {
        "rates_down_equity_up": "国债收益率下行、权益上涨",
        "rates_down_equity_down": "国债收益率下行、权益下跌",
        "rates_up_equity_up": "国债收益率上行、权益上涨",
        "rates_up_equity_down": "国债收益率上行、权益下跌",
    }
    joint_show["联合情景"] = joint_show["联合情景"].map(joint_names)
    for column in joint_show.columns[2:]:
        joint_show[column] = joint_show[column].map(lambda x: _fmt(x, 3))

    positive_years = annual.loc[annual["active_log_contribution_pct"] > 0].nlargest(
        3, "active_log_contribution_pct",
    )
    negative_years = annual.loc[annual["active_log_contribution_pct"] < 0]
    positive_text = "、".join(
        f"{int(row.year)}年（{row.active_log_contribution_pct:+.2f}）"
        for row in positive_years.itertuples()
    )
    negative_text = "、".join(
        f"{int(row.year)}年（{row.active_log_contribution_pct:+.2f}）"
        for row in negative_years.itertuples()
    ) or "无"
    recent_active = payload["active_performance"]["from_2025"]
    full_active = payload["active_performance"]["full"]

    lines = [
        "# 十年期国债利率、可转债指数与主策略归因",
        "",
        f"> 运行日期：{payload['run_date']}。完整周样本为 {payload['coverage']['weekly_start']} 至 "
        f"{payload['coverage']['weekly_end']}，共 {payload['coverage']['weeks']} 周。",
        f"> 原始序列截止：主策略 {payload['coverage']['strategy_raw_end']}，"
        f"中证转债 {payload['coverage']['cb_index_raw_end']}，"
        f"十年国债收益率 {payload['coverage']['yield_raw_end']}，"
        f"沪深300 {payload['coverage']['equity_raw_end']}。"
        f"{payload['coverage']['note']}",
        "",
        "## 结论先行",
        "",
        f"1. 若不控制权益，十年期国债收益率上行10bp与中证转债指数同期收益的估计关系为 "
        f"**{_fmt(cb_rate_uncontrolled['effect'], 3)}个百分点**；控制沪深300后，符号反转为 "
        f"**{_fmt(cb_rate['effect'], 3)}个百分点**，HAC t值 {_fmt(cb_rate['hac_t'], 2)}。"
        "这说明权益是关键遗漏变量；控制后的负敏感度符合债性方向，但2023+和2025+的t值均不足2，"
        "稳定性不够，不能拿来择时。",
        f"2. 中证转债指数对沪深300的周收益Beta为 **{_fmt(equity_beta, 3)}**。"
        "利率与权益必须一起看；只做两变量相关会把股票行情错误归给利率。",
        f"3. 主策略仅对中证转债指数回归的Beta为 "
        f"**{_fmt(strategy_simple['terms']['cb_return']['coefficient'], 3)}**，统计年化截距 "
        f"**{_fmt(strategy_simple['intercept_annualized_pct'], 2)}%**，R2 "
        f"**{_fmt(strategy_simple['r_squared'], 3)}**。加入利率和沪深300后，转债Beta为 "
        f"{_fmt(cb_beta, 3)}。截距是模型剩余项，不等同于可保证的Alpha。",
        f"4. 主策略相对指数的主动超额，对十年期收益率上行10bp的估计影响为 "
        f"**{_fmt(active_rate['effect'], 3)}个百分点**；因此策略的主要解释应先看选券和风险过滤，"
        "不能简单归为久期押注。",
        f"5. 正式主策略全样本为 CAGR **{formal['cagr_pct']}%**、最大回撤 "
        f"**{formal['max_drawdown_pct']}%**、夏普 **{formal['sharpe']}**。"
        f"零成本反事实显示10bp交易成本约拖累 CAGR **{marginal['cost_drag_cagr_pct']}个百分点**；"
        f"2倍缓冲相对严格前20贡献 **{marginal['buffer_cagr_effect_pct']}个百分点** CAGR，"
        f"并减少年换手 **{marginal['buffer_turnover_reduction_pct']}个百分点**；"
        f"正股质量筛相对仅到期过滤贡献 **{marginal['stock_quality_cagr_effect_pct']}个百分点** CAGR，"
        f"改善最大回撤 **{marginal['stock_quality_drawdown_improvement_pct']}个百分点**。"
        "这些反事实彼此重叠，不能相加。",
        f"6. 全样本主动收益来自上涨周多赚、下跌周少亏两端：上涨周策略平均 "
        f"{_fmt(full_active['up_market_strategy_mean_pct'], 3)}%，指数 {_fmt(full_active['up_market_index_mean_pct'], 3)}%；"
        f"下跌周策略 {_fmt(full_active['down_market_strategy_mean_pct'], 3)}%，指数 "
        f"{_fmt(full_active['down_market_index_mean_pct'], 3)}%。但2025年以来，上涨周策略只有 "
        f"{_fmt(recent_active['up_market_strategy_mean_pct'], 3)}%，低于指数 "
        f"{_fmt(recent_active['up_market_index_mean_pct'], 3)}%；下跌周仅小幅少跌。"
        f"近期主动收益年化为 {_fmt(recent_active['annualized_arithmetic_active_pct'], 2)}%，"
        f"信息比率 {_fmt(recent_active['information_ratio'], 2)}。近期弱化主要是跟不上上涨，而不是防守完全失效。",
        "",
        "## 研究口径",
        "",
        "- 利率：中债国债收益率曲线10年期，每周最后一个可用值；解释变量是周变化bp，不用非平稳的利率水平直接回归收益。",
        "- 可转债市场：中证转债指数000832周收益。",
        "- 权益控制：沪深300周收益，用于避免遗漏可转债的股性。",
        "- 官方来源：[中国债券信息网收益率曲线](https://yield.chinabond.com.cn/cbweb-pbc-web/pbc/more?locale=cn_ZH)、"
        "[中证转债000832说明](https://oss-ch.csindex.com.cn/static/html/csindex/public/uploads/indices/detail/files/zh_CN/000832factsheet.pdf)、"
        "[沪深300编制方案](https://oss-ch.csindex.com.cn/static/html/csindex/public/uploads/indices/detail/files/zh_CN/000300_Index_Methodology_cn.pdf)。",
        "- 主策略：N=20、周度、2倍缓冲、到期不少于1年、正股不低于2元、下一交易日开盘、单边10bp。",
        "- 回归：周频OLS，标准误使用4阶Newey-West HAC。当前未完成自然周被剔除。",
        "- 归因含义：回归是统计解释，反事实是逐项改规则重跑；都不是会计恒等式，也不是未来收益预测。",
        "",
        "## 回归结果",
        "",
        model_show.to_markdown(index=False),
        "",
        "所有“收益率上行10bp影响”的单位都是百分点；t值绝对值接近或超过2时，"
        "样本内统计证据相对更清楚，但仍不代表经济因果。",
        "",
        "## 利率情景",
        "",
        regime_show.to_markdown(index=False),
        "",
        "## 为什么必须同时控制权益",
        "",
        joint_show.to_markdown(index=False),
        "",
        "## 分年结果",
        "",
        annual_show.to_markdown(index=False),
        "",
        "2018和最新年份是部分年度。几何超额为主策略累计收益除以指数累计收益后减1；"
        "对数超额贡献可以跨年相加。最大的正贡献年份是 " + positive_text + "；负贡献年份是 "
        + negative_text + "。这说明长期超额并非每年均匀产生。",
        "",
        "## 主策略反事实归因",
        "",
        cf_show.to_markdown(index=False),
        "",
        "反事实只改一个规则，但各规则会通过持仓和后续路径互相影响，因此边际差异不能机械相加。"
        "更细的2025年以来横截面诊断仍以 `docs/recent_performance_attribution.md` 为准："
        "缓冲带不是拖累，近期主要问题是双低横截面排序力下降，市场收益更偏高转股价值、低溢价的股性券。",
        f"正股质量筛全样本改善尾部风险，但2025+ CAGR边际影响为 "
        f"{marginal['from_2025_stock_quality_cagr_effect_pct']:+.2f}个百分点，回撤改善为 "
        f"{marginal['from_2025_stock_quality_drawdown_improvement_pct']:+.2f}个百分点。"
        "这说明它近期付出了收益成本；保留它的理由是信用尾部保险，而不是近期Alpha。",
        "",
        "## 诚实边界",
        "",
        "- 十年期国债利率不是可转债的完整贴现率。信用利差、纯债底、正股波动率、供需和强赎事件都可能同时变化。",
        "- 沪深300只是权益市场控制，不等于每只转债对应正股的真实组合收益。",
        "- 同期回归不能证明利率变化导致了指数变化；尤其不能把它直接改造成交易信号。",
        "- 52周滚动系数只用于观察稳定性，没有逐点HAC显著性检验；不能根据最新一个滚动值下单。",
        "- 当前引擎没有逐券每日贡献账本，所以本报告没有伪造“每只券贡献多少净值百分点”的会计归因。",
        "- 历史强赎、回售、税后兑付和评级调整时间线仍未完全接入正式主曲线。",
    ]
    return "\n".join(lines) + "\n"


def _build_figure(frame: pd.DataFrame, rolling: pd.DataFrame):
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    fig = make_subplots(
        rows=4, cols=1, shared_xaxes=True, vertical_spacing=0.055,
        subplot_titles=(
            "归一化净值", "十年期国债收益率", "52周滚动利率敏感度",
            "主策略对中证转债指数的52周滚动Beta",
        ),
    )
    levels = frame[["strategy_nav", "cb_index", "equity_index"]]
    levels = levels / levels.iloc[0]
    colors = {"strategy_nav": "#c0392b", "cb_index": "#1f77b4", "equity_index": "#2e8b57"}
    labels = {"strategy_nav": "主策略", "cb_index": "中证转债指数", "equity_index": "沪深300"}
    for column in levels:
        fig.add_trace(go.Scatter(
            x=levels.index, y=levels[column], name=labels[column], mode="lines",
            line=dict(color=colors[column], width=2 if column == "strategy_nav" else 1.5),
        ), row=1, col=1)
    fig.add_trace(go.Scatter(
        x=frame.index, y=frame["yield_pct"], name="十年期国债收益率",
        mode="lines", line=dict(color="#222222", width=1.6),
    ), row=2, col=1)
    fig.add_trace(go.Scatter(
        x=rolling.index, y=rolling["cb_rate_beta_pct_per_10bp"],
        name="指数：收益率上行10bp影响（控权益）", mode="lines", line=dict(color="#1f77b4"),
    ), row=3, col=1)
    fig.add_trace(go.Scatter(
        x=rolling.index, y=rolling["active_rate_beta_pct_per_10bp"],
        name="主动超额：收益率上行10bp影响（控权益）", mode="lines", line=dict(color="#d28b26"),
    ), row=3, col=1)
    fig.add_hline(y=0, line_width=1, line_color="#888", row=3, col=1)
    fig.add_trace(go.Scatter(
        x=rolling.index, y=rolling["strategy_cb_beta"], name="策略转债Beta",
        mode="lines", line=dict(color="#c0392b"),
    ), row=4, col=1)
    fig.add_hline(y=1, line_width=1, line_dash="dash", line_color="#888", row=4, col=1)
    fig.update_yaxes(title_text="净值", row=1, col=1)
    fig.update_yaxes(title_text="%", row=2, col=1)
    fig.update_yaxes(title_text="百分点/10bp", row=3, col=1)
    fig.update_yaxes(title_text="Beta", row=4, col=1)
    fig.update_layout(
        height=1050, margin=dict(l=65, r=30, t=70, b=40),
        template="plotly_white", hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        font=dict(family="Microsoft YaHei, Arial", size=13),
    )
    return fig


def _html_report(markdown: str, figure, tables: list[tuple[str, pd.DataFrame]]) -> str:
    from html import escape
    from plotly.offline import get_plotlyjs, plot

    figure_html = plot(figure, include_plotlyjs=False, output_type="div")
    table_html = "".join(
        f"<h2>{escape(title)}</h2>{frame.to_html(index=False, border=0, classes='data')}"
        for title, frame in tables
    )
    return f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>利率与主策略归因</title>
<style>
body{{font-family:"Microsoft YaHei",Arial,sans-serif;color:#202124;margin:0;background:#f6f7f8;}}
main{{max-width:1180px;margin:0 auto;padding:28px 34px 60px;background:white;}}
h1{{font-size:28px;margin:0 0 12px;}} h2{{font-size:20px;margin-top:30px;}}
.note{{color:#5f6368;margin-bottom:22px}} .chart{{border-top:1px solid #ddd;margin-top:22px;padding-top:8px;}}
table.data{{border-collapse:collapse;width:100%;font-size:13px;margin:12px 0 24px;}}
table.data th,table.data td{{padding:8px 9px;border-bottom:1px solid #e5e7eb;text-align:right;}}
table.data th:first-child,table.data td:first-child{{text-align:left;}}
pre{{white-space:pre-wrap;line-height:1.65;background:#fafafa;border:1px solid #e5e7eb;padding:18px;overflow:auto;}}
</style><script>{get_plotlyjs()}</script></head><body><main>
<h1>十年期国债利率、可转债指数与主策略归因</h1>
<div class="note">独立研究页，不改变正式策略、纸面账户或主仪表盘。</div>
<div class="chart">{figure_html}</div>{table_html}
<h2>完整研究报告</h2><pre>{escape(markdown)}</pre>
</main></body></html>"""


def main() -> None:
    ensure_dirs()
    score, open_w, close_w = aligned_wides()
    raw = make_score("raw").reindex(index=score.index, columns=score.columns)
    counterfactuals, formal_result = _run_counterfactuals(raw, open_w, close_w)

    cb_index = load_cbond_index()
    if cb_index is None or cb_index.empty:
        raise RuntimeError("中证转债指数不可用，无法做归因")
    cgb_10y = load_cgb_10y_yield(start=formal_result.nav.index.min(), end=dt.date.today())
    csi300 = load_csi300_index()
    weekly = build_weekly_frame(formal_result.nav, cb_index, cgb_10y, csi300)
    raw_ends = {
        "主策略": pd.Timestamp(formal_result.nav.index.max()).normalize(),
        "中证转债": pd.Timestamp(cb_index.index.max()).normalize(),
        "十年国债收益率": pd.Timestamp(cgb_10y.index.max()).normalize(),
        "沪深300": pd.Timestamp(csi300.index.max()).normalize(),
    }
    limiting_name, limiting_end, coverage_note = _raw_coverage_limit(raw_ends)

    models = {}
    active = {}
    for period, (start, end) in PERIODS.items():
        sample = _period_slice(weekly, start, end)
        models[period] = _model_pack(sample)
        active[period] = active_performance(sample)

    annual = annual_attribution(weekly)
    regimes = rate_regime_summary(weekly, threshold_bp=5.0)
    joint = joint_regime_summary(weekly)
    rolling = rolling_exposures(weekly, window=52)
    model_table = _model_table(models)
    counter_table = _counterfactual_table(counterfactuals)

    payload = {
        "run_date": str(dt.date.today()),
        "status": "descriptive_attribution_not_trading_signal",
        "coverage": {
            "strategy_raw_start": str(formal_result.nav.index.min().date()),
            "strategy_raw_end": str(formal_result.nav.index.max().date()),
            "cb_index_raw_start": str(cb_index.index.min().date()),
            "cb_index_raw_end": str(cb_index.index.max().date()),
            "yield_raw_start": str(cgb_10y.index.min().date()),
            "yield_raw_end": str(cgb_10y.index.max().date()),
            "equity_raw_start": str(csi300.index.min().date()),
            "equity_raw_end": str(csi300.index.max().date()),
            "limiting_raw_series": limiting_name,
            "limiting_raw_end": str(limiting_end.date()),
            "weekly_start": str(weekly.index.min().date()),
            "weekly_end": str(weekly.index.max().date()),
            "weeks": int(len(weekly)),
            "note": coverage_note,
        },
        "sources": {
            "cgb_10y": {
                "name": "ChinaBond government bond yield curve, 10-year, percent",
                "url": "https://yield.chinabond.com.cn/cbweb-pbc-web/pbc/more?locale=cn_ZH",
            },
            "cb_index": {
                "name": "CSI Convertible Bond Index 000832 close",
                "url": "https://www.csindex.com.cn/#/indices/family/detail?indexCode=000832",
            },
            "equity_control": {
                "name": "CSI 300 000300 close",
                "url": "https://www.csindex.com.cn/#/indices/family/detail?indexCode=000300",
            },
        },
        "method": {
            "frequency": "weekly W-FRI last observation",
            "rate_factor": "weekly change in 10-year yield, basis points",
            "hac_lag": HAC_LAG,
            "regime_threshold_bp": 5.0,
            "main_strategy": {
                "n_hold": N_HOLD, "freq": FREQ, "buffer_mult": BUFFER,
                "cost_bps_one_side": COST_BPS,
                "eligibility": "maturity>=1y and underlying close>=2",
                "execution": "signal close, next trading day open",
            },
        },
        "models": models,
        "active_performance": active,
        "annual": _round_records(annual),
        "rate_regimes": _round_records(regimes),
        "joint_regimes": _round_records(joint),
        "counterfactuals": counterfactuals,
    }
    payload = _safe_json(payload)
    markdown = _markdown_report(payload, model_table, counter_table, annual, regimes, joint)
    figure = _build_figure(weekly, rolling)

    stamp = dt.date.today().isoformat()
    report_md = REPORTS_DIR / f"rate_attribution_{stamp}.md"
    report_json = REPORTS_DIR / f"rate_attribution_{stamp}.json"
    report_html = REPORTS_DIR / f"rate_attribution_{stamp}.html"
    report_md.write_text(markdown, encoding="utf-8")
    report_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    report_html.write_text(_html_report(markdown, figure, [
        ("回归摘要", model_table.round(4)),
        ("分年归因", annual.round(4)),
        ("主策略反事实", counter_table.round(4)),
        ("利率情景", regimes.round(4)),
        ("利率与权益联合情景", joint.round(4)),
    ]), encoding="utf-8")
    weekly.to_csv(REPORTS_DIR / f"rate_attribution_weekly_{stamp}.csv", encoding="utf-8-sig")
    rolling.to_csv(REPORTS_DIR / f"rate_attribution_rolling_{stamp}.csv", encoding="utf-8-sig")
    print(markdown)
    print(f"[rate_attribution] wrote {report_md.name}, {report_json.name}, {report_html.name}")


if __name__ == "__main__":
    main()
