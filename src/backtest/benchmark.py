"""基准：中证转债指数（000832）。best-effort，取不到不影响回测。"""
from __future__ import annotations

import time

import akshare as ak
import pandas as pd

from src.config import DATA_DIR

# 缓存 mtime 有效期（自然日）。旧实现文件存在就永久直读，基准从写入日起冻结
# （2026-07-05 审查实测冻结在 06-04，超额收益对比全部静默失真），与
# fetch_value_analysis 曾经的永久缓存同类病。mtime 恒增长，过期必然重抓。
CACHE_TTL_DAYS = 1.0

# 新抓序列的可信下限：最新日期距今不超过这么多天才算有效源
# （旧实现锚定固定日期 2025-01-01，护栏随时间流逝持续退化）。
FRESH_WINDOW_DAYS = 30
TX_RETRY_DELAYS = (2.0, 5.0)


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

    # 腾讯源覆盖完整且本机可用，优先；已有缓存时只抓末日前14天的重叠窗口。
    # 旧实现每次从2012年分15段重抓，任一历史分段断线都会把最新5天一起作废。
    floor = pd.Timestamp.today().normalize() - pd.Timedelta(days=FRESH_WINDOW_DAYS)
    tx_start = ""
    if cached is not None and len(cached):
        cached.index = pd.to_datetime(cached.index)
        tx_start = (cached.index.max() - pd.Timedelta(days=14)).strftime("%Y%m%d")
    sources = (
        ("腾讯", lambda: _via_tx(start_date=tx_start), True),
        ("新浪", _via_stock_index, False),
    )
    for source, fetch, incremental in sources:
        s = fetch()
        if s is not None and len(s) and s.index.max() >= floor:
            s.index = pd.to_datetime(s.index)
            if incremental and cached is not None:
                s = pd.concat([cached, s]).sort_index()
                s = s[~s.index.duplicated(keep="last")]
            if s.index.has_duplicates or not s.index.is_monotonic_increasing:
                print(f"[benchmark] {source}源合并后日期索引异常，拒绝覆盖缓存")
                continue
            s.rename("close").reset_index().rename(columns={"index": "date"}).to_csv(
                cache, index=False, encoding="utf-8-sig")
            return s
    if cached is not None:
        print(f"[benchmark] 警告：基准指数重抓失败，退回旧缓存（最新 {cached.index.max().date()}），"
              "超额对比按旧基准口径看待")
        return cached
    return None


def _via_tx(start_date: str = "") -> pd.Series | None:
    for attempt in range(len(TX_RETRY_DELAYS) + 1):
        try:
            df = ak.stock_zh_index_daily_tx(
                symbol="sh000832", start_date=start_date,
            )
            if df is None or df.empty or not {"date", "close"}.issubset(df.columns):
                raise ValueError("腾讯中证转债指数返回空表或缺列")
            df["date"] = pd.to_datetime(df["date"])
            return df.set_index("date")["close"]
        except Exception as exc:  # noqa: BLE001 - 腾讯分段请求会瞬时失败
            if attempt >= len(TX_RETRY_DELAYS):
                print(f"[benchmark] 腾讯源连续失败：{exc!r}")
                return None
            delay = TX_RETRY_DELAYS[attempt]
            print(
                f"[benchmark] 腾讯源失败（第{attempt + 1}次）：{exc!r}；"
                f"{delay:g}秒后重试"
            )
            time.sleep(delay)
    return None


def _via_stock_index() -> pd.Series | None:
    try:
        df = ak.stock_zh_index_daily(symbol="sh000832")
        df["date"] = pd.to_datetime(df["date"])
        return df.set_index("date")["close"]
    except Exception:  # noqa: BLE001
        return None
