"""择时降仓：用中证转债指数趋势决定整体曝险，砍回撤。

机制：转债市场跌破均线时降低仓位（剩余放现金），削平系统性回撤，靠少亏 + 复利抬净值。
无泄漏：第 t 日的曝险只用 ≤t-1 的基准信息（信号 shift 一日）。

正确接入方式：把曝险转成逐日目标权重（exposure_to_target_weight），喂给统一回测引擎执行，
让降仓/回补的真实成交、费用、现金口径都进引擎。apply_overlay 是旧的"事后净值缩放"，
绕过引擎、不含降仓交易成本，已标注为仅供演示，不要再用于绩效评估。
"""
from __future__ import annotations

import pandas as pd


def exposure_from_trend(bench_close: pd.Series, calendar: pd.DatetimeIndex,
                        ma_window: int = 100, low_exposure: float = 0.5) -> pd.Series:
    """基准在其均线上方则满仓，下方则降到 low_exposure。信号滞后一日，避免未来函数。

    均线在完整基准序列上先算再对齐日历：日历若从面板起点开始，reindex 后再算
    均线会丢掉日历前的基准历史、白白拉长预热期。预热期（均线 NaN）按中性满仓处理，
    不当成"跌破均线"降仓（NaN 比较为 False，旧实现把开头一段误判成降仓）。
    """
    ma_full = bench_close.rolling(ma_window, min_periods=ma_window // 2).mean()
    b = bench_close.reindex(calendar).ffill()
    ma = ma_full.reindex(calendar).ffill()
    raw = pd.Series(1.0, index=calendar)
    raw[ma.notna() & (b < ma)] = low_exposure
    return raw.shift(1).reindex(calendar).fillna(1.0)


def exposure_to_target_weight(base_weights: pd.DataFrame, exposure: pd.Series) -> pd.DataFrame:
    """把择时曝险叠加到逐日目标权重上：曝险<1 的日子整体缩仓，剩余留现金。

    返回的权重表交给 run_backtest 的 target_weight_wide，降仓与回补会作为真实交易
    进入引擎（含成本、停牌处理），而不是事后对净值做无成本缩放。

    注意：末尾 fillna(0.0) 会把 base_weights 里的 NaN 改写成显式 0（引擎语义=清仓）。
    本函数只适合 topn_weights 这类显式 0 打底的稠密权重表；用 NaN 表达
    "无指令保持持仓"的稀疏权重表不要走这里。
    """
    exp = exposure.reindex(base_weights.index).ffill().fillna(1.0).clip(lower=0.0, upper=1.0)
    return base_weights.mul(exp, axis=0).fillna(0.0)


def apply_overlay(nav: pd.Series, exposure: pd.Series) -> pd.Series:
    """[已废弃，仅供演示] 把曝险序列事后缩放到策略净值上。

    警告：这是绕过回测引擎的净值缩放，降仓/回补不计交易成本，会高估择时收益。
    评估择时策略请改用 exposure_to_target_weight + run_backtest。本函数保留只为兼容
    历史图表脚本，不应再用于任何绩效结论。
    """
    r = nav.pct_change().fillna(0.0)
    exp = exposure.reindex(nav.index).fillna(1.0)
    overlaid = exp * r
    out = (1.0 + overlaid).cumprod()
    out.iloc[0] = 1.0
    return out
