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


def _read_value_cache(path) -> pd.DataFrame:
    try:
        return pd.read_csv(path, parse_dates=["date"]) if path.stat().st_size > 5 else pd.DataFrame()
    except Exception:  # noqa: BLE001 - 空/损坏缓存当无数据处理
        return pd.DataFrame()


def _cache_last_date(path) -> pd.Timestamp | None:
    try:
        if path.stat().st_size <= 5:
            return None
        df = pd.read_csv(path, usecols=["date"])
        last = pd.to_datetime(df["date"], errors="coerce").max()
        return last if pd.notna(last) else None
    except Exception:  # noqa: BLE001
        return None


def fetch_value_analysis(bond_code: str, use_cache: bool = True,
                         min_last_date: str | None = None) -> pd.DataFrame:
    """抓单只转债的历史价值分析（转股价值/溢价率/债底序列），带缓存。失败返回空表。

    min_last_date 是数据源新鲜度下限（通常由 build_double_low 探测活跃券得到）：
    缓存最新日期达标就直接用，落后就重抓覆盖。传 None 保持旧的永久缓存行为，
    供离线复现研究用。

    2026-07-03 教训：这里的缓存原本是永久的，premium/bond_floor 字段因此冻结在
    6 月初，正是 rp_three 信号日回退到 06-04、layered 塌缩事故的共同根源，
    与 fetch_daily 06-10 修过的新鲜度 bug 同类。字段"滞后两周"大半不是东财慢，
    是我们自己的缓存不更新。
    """
    VALUE_ANALYSIS_DIR.mkdir(parents=True, exist_ok=True)
    path = VALUE_ANALYSIS_DIR / f"{bond_code}.csv"
    if use_cache and path.exists():
        if min_last_date is None:
            return _read_value_cache(path)
        last = _cache_last_date(path)
        if last is not None and last >= pd.to_datetime(min_last_date):
            return _read_value_cache(path)
        # 缓存落后于数据源真实进度（或为空）→ 重抓覆盖

    df = None
    failed = None
    for attempt in range(1, REQUEST_RETRY + 1):
        try:
            df = ak.bond_zh_cov_value_analysis(symbol=str(bond_code).zfill(6))
            failed = None
            break
        except Exception as exc:  # noqa: BLE001
            failed = exc
            if attempt < REQUEST_RETRY:
                time.sleep(REQUEST_SLEEP_SEC * attempt)
    if failed is not None:
        # 抓取失败绝不落盘：历史券走 min_last_date=None 的永久缓存口径，
        # 一次网络抖动写下的空文件会被当成"该券永久无数据"，断点续跑再也不重试
        # （2026-07-05 审查发现）。失败留洞，让下次运行有机会补上。
        print(f"[value_analysis] 警告：{bond_code} 抓取失败（{failed!r}），本次不写缓存，下次重试")
        return _read_value_cache(path) if path.exists() else pd.DataFrame()
    if df is None or df.empty:
        # 数据源明确返回空（非网络失败）：记为"确无数据"，避免每轮重抓私募/无价值序列券
        pd.DataFrame().to_csv(path, index=False)
        return pd.DataFrame()
    df = df.rename(columns=VALUE_ANALYSIS_RENAME)
    keep = [c for c in VALUE_ANALYSIS_RENAME.values() if c in df.columns]
    df = df[keep].copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"])
    df.to_csv(path, index=False, encoding="utf-8-sig")
    return df


# 下修记录缓存的有效期（自然日）。用 mtime TTL 而不是固定日期窗口：mtime 恒增长，
# 过期必然触发重抓，不会像 06-10 那种固定窗口一样把更新冻死；代价是新下修事件
# 最多晚 TTL 天进入校验口径（主口径溢价率不受影响）。
ADJ_CACHE_TTL_DAYS = 7.0


def _file_age_days(path) -> float:
    try:
        return (time.time() - path.stat().st_mtime) / 86400.0
    except Exception:  # noqa: BLE001
        return float("inf")


def fetch_adj_logs(bond_code: str, use_cache: bool = True,
                   max_age_days: float | None = ADJ_CACHE_TTL_DAYS) -> pd.DataFrame:
    """抓单只转债的下修记录，带本地缓存（mtime TTL，默认 7 天）。无下修返回空表。

    max_age_days=None 表示缓存永久有效（离线复现用）。缓存过期就重抓覆盖，
    这样新发生的下修最多晚 TTL 天进入自建转股价阶梯（2026-07-03 之前缓存永久
    有效，6 月之后的下修事件从未进来过）。
    """
    ADJ_LOGS_DIR.mkdir(parents=True, exist_ok=True)
    path = ADJ_LOGS_DIR / f"{bond_code}.csv"
    if use_cache and path.exists() and (
            max_age_days is None or _file_age_days(path) <= max_age_days):
        try:
            return pd.read_csv(path)
        except Exception:  # noqa: BLE001 - 空/损坏缓存当无下修处理
            return pd.DataFrame(columns=list(ADJ_RENAME.values()))

    df = None
    failed = None
    for attempt in range(1, REQUEST_RETRY + 1):
        try:
            df = ak.bond_cb_adj_logs_jsl(symbol=str(bond_code).zfill(6))
            failed = None
            break
        except Exception as exc:  # noqa: BLE001
            failed = exc
            df = None
            if attempt < REQUEST_RETRY:
                time.sleep(REQUEST_SLEEP_SEC * attempt)
    if failed is not None:
        # 抓取失败不落盘、不覆盖：过期旧缓存里的真实下修记录比空表有价值，
        # 且历史券走 max_age_days=None 永久口径，空表一旦写下就永久留洞。
        print(f"[adj_logs] 警告：{bond_code} 下修记录抓取失败（{failed!r}），"
              "退回旧缓存（若有），下次重试")
        if path.exists():
            try:
                return pd.read_csv(path)
            except Exception:  # noqa: BLE001
                return pd.DataFrame(columns=list(ADJ_RENAME.values()))
        return pd.DataFrame(columns=list(ADJ_RENAME.values()))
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
