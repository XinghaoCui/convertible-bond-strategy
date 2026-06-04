"""基准：中证转债指数（000832）。best-effort，取不到不影响回测。"""
from __future__ import annotations

import akshare as ak
import pandas as pd

from src.config import DATA_DIR


def load_cbond_index() -> pd.Series | None:
    """中证转债指数日收盘，带本地缓存。失败返回 None。"""
    cache = DATA_DIR / "benchmark_cbond_index.csv"
    if cache.exists():
        try:
            df = pd.read_csv(cache, parse_dates=["date"])
            return df.set_index("date")["close"]
        except Exception:  # noqa: BLE001
            pass
    # 腾讯源覆盖完整且本机可用，优先；新浪源数据陈旧（曾只到 2018），仅兜底并校验新鲜度
    for fetch in (_via_tx, _via_stock_index):
        s = fetch()
        if s is not None and len(s) and s.index.max() >= pd.Timestamp("2025-01-01"):
            s.rename("close").reset_index().rename(columns={"index": "date"}).to_csv(
                cache, index=False, encoding="utf-8-sig")
            return s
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
