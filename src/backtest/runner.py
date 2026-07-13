"""统一可转债回测入口（门面）。

项目里任何涉及历史绩效评估的场景，策略评估、参数优化、批量/组合回测、报告生成，
都应通过本模块的 run_cb_backtest 调用同一个真实回测引擎 src.backtest.engine.run_backtest，
不允许任何模块自行用 close-to-close 收益率累乘替代真实回测。

本模块是薄封装：内部就是 run_backtest + compute_metrics，把"信号 wide → 回测结果 → 绩效"
收敛成一个入口，并对当前数据不支持的回测模式显式报错（见 assert_supported），
不静默退化成简化假设。
"""
from __future__ import annotations

import pandas as pd

from src.backtest.engine import BacktestResult, run_backtest
from src.backtest.metrics import avg_holding_days, compute_metrics, trade_metrics
from src.backtest.trading_rules import DEFAULT_CB_RULES, CBTradingRules

# 当前日线数据能真实支撑的回测模式
SUPPORTED_MODES = {
    "daily_rotation",   # 日线轮动（双低/低价/低溢价/动量/均线/正股联动/下修预判等打分轮动）
}

# 数据缺口导致暂不能真实模拟的模式 → 请求时显式报错，附缺什么数据
UNSUPPORTED_MODES = {
    "intraday_minute": "缺分钟/tick 行情，无法做 bar 级撮合。",
    "orderbook": "缺 bid/ask 盘口与逐笔数据，无法做队列成交模拟。",
    "t0_intraday": "缺日内行情，无法模拟可转债 T+0 日内多次回转；日线引擎按 t+1 开盘成交。",
    "conversion_arbitrage": "缺转股申请日/到账日/正股 T+1 撮合链路，无法真实模拟转股套利。",
    "redemption_timeline": "已有标题级公司行为历史侧车和审计预览，但公告正文金额/最后交易日尚未全量复核，正式 runner 入口未默认启用。",
    "rating_timeline": "缺评级调整的历史时间线，仅有最新快照。",
}


def assert_supported(mode: str) -> None:
    """请求一个回测模式前先校验。未支持模式直接 raise，绝不静默用简化假设。"""
    if mode in SUPPORTED_MODES:
        return
    if mode in UNSUPPORTED_MODES:
        raise NotImplementedError(
            f"回测模式 '{mode}' 暂不支持：{UNSUPPORTED_MODES[mode]} "
            f"详见 docs/engine_realism.md。请补齐相应数据后再启用，不要用简化假设替代。"
        )
    raise ValueError(f"未知回测模式 '{mode}'，已知支持：{sorted(SUPPORTED_MODES)}。")


def run_cb_backtest(
    score_wide: pd.DataFrame,
    open_wide: pd.DataFrame,
    close_wide: pd.DataFrame,
    *,
    mode: str = "daily_rotation",
    rules: CBTradingRules | None = None,
    **kwargs,
) -> BacktestResult:
    """统一可转债回测入口。mode 默认日线轮动；其它策略类型只是换 score_wide / 过滤 / 权重，
    都走同一引擎。rules 默认 None 保持历史 bp 成本口径；传 CBTradingRules 启用真实成交模型。
    其余参数（n_hold/freq/cost_bps/eligible_wide/buffer_mult/target_weight_wide/
    volume_wide/initial_capital 等）透传给 run_backtest。
    """
    assert_supported(mode)
    return run_backtest(score_wide, open_wide, close_wide, rules=rules, **kwargs)


def summarize(result: BacktestResult, benchmark: pd.Series | None = None) -> dict:
    """把回测结果汇总成统一报告口径：净值绩效 + 成交层面绩效 + 执行/风险统计 + 基准对比。"""
    out = compute_metrics(result.nav, result.turnover, benchmark)
    out["params"] = result.params
    out["avg_holding_days"] = avg_holding_days(result)
    out["trade_metrics"] = trade_metrics(result)
    out["risk_events"] = len(result.risk_log)
    if len(result.cost):
        out["total_cost_incl_slippage"] = round(float(result.cost.sum()), 6)
    return out
