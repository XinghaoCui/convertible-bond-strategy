"""交易日历与调仓日生成。"""
from __future__ import annotations

import pandas as pd


def rebalance_dates(calendar: pd.DatetimeIndex, freq: str) -> list[pd.Timestamp]:
    """生成调仓信号日（在该交易日收盘打分，下一交易日开盘成交）。

    freq='D' 取每个交易日，'W' 取每个自然周的最后一个交易日，
    'M' 取每个自然月的最后一个交易日。
    """
    cal = pd.DatetimeIndex(sorted(pd.DatetimeIndex(calendar).unique()))
    s = pd.Series(cal, index=cal)
    if freq.upper().startswith("D"):
        return list(cal)
    if freq.upper().startswith("W"):
        key = s.index.to_period("W")
    elif freq.upper().startswith("M"):
        key = s.index.to_period("M")
    else:
        raise ValueError(f"未知调仓频率：{freq}")
    last = s.groupby(key).max()
    return list(pd.DatetimeIndex(last.values))


def next_trading_day(calendar: pd.DatetimeIndex, day: pd.Timestamp) -> pd.Timestamp | None:
    """返回日历中严格晚于 day 的第一个交易日；没有则 None。"""
    cal = pd.DatetimeIndex(sorted(pd.DatetimeIndex(calendar).unique()))
    pos = cal.searchsorted(day, side="right")
    return cal[pos] if pos < len(cal) else None
