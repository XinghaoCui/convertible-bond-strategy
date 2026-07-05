"""基准：中证转债指数（000832）。best-effort，取不到不影响回测。"""
from __future__ import annotations

import time

import akshare as ak
import pandas as pd

from src.config import DATA_DIR

# 缓存 mtime 有效期（自然日）。旧实现文件存在就永久直读，基准从写入日起冻结
# （2026-07-05 审查实测冻结在 06-04，超额收益对比全部静默失真）——与
# fetch_value_analysis 曾经的永久缓存同类病。mtime 恒增长，过期必然重抓。
CACHE_TTL_DAYS = 1.0

# 新抓序列的可信下限：最新日期距今不超过这么多天才算有效源
# （旧实现锚定固定日期 2025-01-01，护栏随时间流逝持续退化）。
FRESH_WINDOW_DAYS = 30


def _read_cache(cache) -> pd.Series | None:
    try:
        df = pd.read_csv(cache, parse_dates=["date"])
        return df.set_index("date")["close"]
    except Exception:  # noqa: BLE001
        return None


def load_cbond_index() -> pd.Series | None:
    """中证转债指数日收盘，带本地缓存（mtime TTL）。失败退回旧缓存，再失败返回 None。"""
    cache = DATA_DIR / "benchmark_cbond_index.csv"
    cached = _read_cache(cache) if cache.exists() else None
    if cached is not None:
        try:
            age_days = (time.time() - cache.stat().st_mtime) / 86400.0
        except Exception:  # noqa: BLE001
            age_days = float("inf")
        if age_days <= CACHE_TTL_DAYS:
            return cached

    # 腾讯源覆盖完整且本机可用，优先；新浪源数据陈旧（曾只到 2018），仅兜底并校验新鲜度
    floor = pd.Timestamp.today().normalize() - pd.Timedelta(days=FRESH_WINDOW_DAYS)
    for fetch in (_via_tx, _via_stock_index):
        s = fetch()
        if s is not None and len(s) and s.index.max() >= floor:
            s.rename("close").reset_index().rename(columns={"index": "date"}).to_csv(
                cache, index=False, encoding="utf-8-sig")
            return s
    if cached is not None:
        print(f"[benchmark] 警告：基准指数重抓失败，退回旧缓存（最新 {cached.index.max().date()}），"
              "超额对比按旧基准口径看待")
        return cached
    return None


def _via_tx() -> pd.Series | None:
    try:
        df = ak.stock_zh_index_daily_tx(symbol="sh000832")
        df["date"] = pd.to_datetime(df["date"])
        return df.set_index("date")["close"]
    except Exception:  # noqa: BLE001
        return None


def _via_stock_index() -> pd.Series | None:
    try:
        df = ak.stock_zh_index_daily(symbol="sh000832")
        df["date"] = pd.to_datetime(df["date"])
        return df.set_index("date")["close"]
    except Exception:  # noqa: BLE001
        return None
