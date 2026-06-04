"""历史双低分重算。

把当前快照的双低分扩展成完整历史序列，作为回测的直接输入。

每个交易日 t：
    转股价值(t) = 100 / 转股价(t) * 正股收盘价(t)
    转股溢价率(t)% = 转债收盘价(t) / 转股价值(t) - 1
    双低分(t) = 转债收盘价(t) + 转股溢价率(t)%

难点是转股价(t)会因下修变动。用集思录下修记录把转股价重建成阶梯函数：
首次下修前用「下修前转股价」，每次下修生效日起用「下修后转股价」；无下修的券全程用当前转股价。

已知局限：下修记录不含每年分红导致的转股价微调，故有下修历史的券在早期会有小幅误差，
验证步骤会量化这个误差。正股用不复权价，与转股价值定义一致。
"""
from __future__ import annotations

import time

import akshare as ak
import numpy as np
import pandas as pd

from src.config import (
    ADJ_LOGS_DIR,
    DAILY_SLEEP_SEC,
    REQUEST_RETRY,
    REQUEST_SLEEP_SEC,
    VALUE_ANALYSIS_DIR,
)
from src.data.storage import load_daily

ADJ_RENAME = {
    "股东大会日": "meeting_date",
    "下修前转股价": "price_before",
    "下修后转股价": "price_after",
    "新转股价生效日期": "eff_date",
    "下修底价": "floor_price",
}

# 东财历史价值分析：官方历史序列，做主口径并白送债底
VALUE_ANALYSIS_RENAME = {
    "日期": "date",
    "纯债价值": "bond_floor",        # 债底，后续 YTM/债底过滤可用
    "转股价值": "conv_value_em",
    "纯债溢价率": "bond_floor_premium_pct",
    "转股溢价率": "premium_em_pct",   # 官方转股溢价率，主口径
}


def fetch_value_analysis(bond_code: str, use_cache: bool = True) -> pd.DataFrame:
    """抓单只转债的历史价值分析（转股价值/溢价率/债底序列），带缓存。失败返回空表。"""
    VALUE_ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    path = VALUE_ANALYSIS_DIR / f"{bond_code}.csv"
    if use_cache and path.exists():
        try:
            return pd.read_csv(path, parse_dates=["date"]) if path.stat().st_size > 5 else pd.DataFrame()
        except Exception:  # noqa: BLE001 - 空/损坏缓存当无数据处理
            return pd.DataFrame()

    df = None
    last = None
    for attempt in range(1, REQUEST_RETRY + 1):
        try:
            df = ak.bond_zh_cov_value_analysis(symbol=str(bond_code).zfill(6))
            break
        except Exception as exc:  # noqa: BLE001
            last = exc
            if attempt < REQUEST_RETRY:
                time.sleep(REQUEST_SLEEP_SEC * attempt)
    if df is None or df.empty:
        pd.DataFrame().to_csv(path, index=False)
        return pd.DataFrame()
    df = df.rename(columns=VALUE_ANALYSIS_RENAME)
    keep = [c for c in VALUE_ANALYSIS_RENAME.values() if c in df.columns]
    df = df[keep].copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return df


def fetch_adj_logs(bond_code: str, use_cache: bool = True) -> pd.DataFrame:
    """抓单只转债的下修记录，带本地缓存。无下修返回空表。"""
    ADJ_LOGS_DIR.mkdir(parents=True, exist_ok=True)
    path = ADJ_LOGS_DIR / f"{bond_code}.csv"
    if use_cache and path.exists():
        try:
            return pd.read_csv(path)
        except Exception:  # noqa: BLE001 - 空/损坏缓存当无下修处理
            return pd.DataFrame(columns=list(ADJ_RENAME.values()))

    last = None
    for attempt in range(1, REQUEST_RETRY + 1):
        try:
            df = ak.bond_cb_adj_logs_jsl(symbol=str(bond_code).zfill(6))
            break
        except Exception as exc:  # noqa: BLE001
            last = exc
            df = None
            if attempt < REQUEST_RETRY:
                time.sleep(REQUEST_SLEEP_SEC * attempt)
    else:
        df = None
    if df is None:
        df = pd.DataFrame(columns=list(ADJ_RENAME.values()))
    else:
        df = df.rename(columns=ADJ_RENAME)
        keep = [c for c in ADJ_RENAME.values() if c in df.columns]
        df = df[keep]
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return df


def build_conv_price_series(dates: pd.DatetimeIndex, snapshot_price: float,
                            adj_df: pd.DataFrame) -> pd.Series:
    """把转股价重建成对齐到 dates 的阶梯序列。"""
    s = pd.Series(np.nan, index=dates, dtype=float)
    recs = adj_df.copy() if adj_df is not None else pd.DataFrame()
    if not recs.empty:
        recs["eff_date"] = pd.to_datetime(recs.get("eff_date"), errors="coerce")
        recs["price_after"] = pd.to_numeric(recs.get("price_after"), errors="coerce")
        recs["price_before"] = pd.to_numeric(recs.get("price_before"), errors="coerce")
        recs = recs.dropna(subset=["eff_date", "price_after"]).sort_values("eff_date")

    if recs.empty:
        s[:] = snapshot_price
        return s

    # 首次下修前：用第一条的「下修前转股价」，缺失则回退当前转股价
    first_before = recs.iloc[0]["price_before"]
    s[:] = first_before if pd.notna(first_before) else snapshot_price
    # 每次下修生效日起置为「下修后转股价」；最后一段锚定到当前快照转股价，
    # 以吸收末次下修之后的分红微调，保证最新交易日重算值与快照一致。
    n = len(recs)
    for k, r in enumerate(recs.itertuples(index=False)):
        price = snapshot_price if k == n - 1 else r.price_after
        s[dates >= r.eff_date] = price
    return s


def reconstruct_bond(bond_code: str, stock_code: str, snapshot_conv_price: float,
                     adj_df: pd.DataFrame) -> pd.DataFrame | None:
    """重算单只转债的历史双低面板。需要转债日线与正股日线都存在。"""
    cb = load_daily("cb", str(bond_code).zfill(6))
    stk = load_daily("stock", str(stock_code).zfill(6))
    if cb is None or cb.empty or stk is None or stk.empty:
        return None

    cb = cb[["date", "close"]].rename(columns={"close": "bond_price"})
    stk = stk[["date", "close"]].rename(columns={"close": "stock_price"})
    df = cb.merge(stk, on="date", how="inner").sort_values("date")
    if df.empty:
        return None

    dates = pd.DatetimeIndex(df["date"])
    df["conv_price"] = build_conv_price_series(dates, snapshot_conv_price, adj_df).values
    df["conv_value"] = 100.0 / df["conv_price"] * df["stock_price"]
    df["premium_pct"] = (df["bond_price"] / df["conv_value"] - 1.0) * 100.0
    df["double_low"] = df["bond_price"] + df["premium_pct"]
    df["bond_code"] = str(bond_code).zfill(6)
    df["n_downward_revisions"] = 0 if adj_df is None else int(
        pd.to_datetime(adj_df.get("eff_date"), errors="coerce").notna().sum()
    ) if not adj_df.empty else 0
    return df[["date", "bond_code", "bond_price", "stock_price", "conv_price",
               "conv_value", "premium_pct", "double_low", "n_downward_revisions"]]


def polite_sleep() -> None:
    time.sleep(DAILY_SLEEP_SEC)
