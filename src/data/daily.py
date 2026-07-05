"""日线抓取：转债日线（新浪）与正股日线（新浪主、腾讯备）。

避开本机会 SSL 失败的 eastmoney 行情主机。转债日线用 bond_zh_hs_cov_daily，
正股日线优先 stock_zh_a_daily（新浪，含量额、历史长），失败回退 stock_zh_a_hist_tx（腾讯）。
所有函数返回规范列：date, open, high, low, close, volume, amount(可选)。
"""
from __future__ import annotations

import time

import akshare as ak
import pandas as pd

from src.config import DAILY_SLEEP_SEC, REQUEST_RETRY, REQUEST_SLEEP_SEC, STOCK_ADJUST


def cb_symbol(bond_code: str) -> str | None:
    """转债 6 位代码 → 带交易所前缀。沪 11x，深 12x。其它（如 404 历史/私募）返回 None。"""
    code = str(bond_code).zfill(6)
    if code.startswith("11"):
        return "sh" + code
    if code.startswith("12"):
        return "sz" + code
    return None


def stock_symbol(stock_code: str) -> str | None:
    """正股 6 位代码 → 带交易所前缀。沪 6，深 0/3，北交所 4/8。"""
    code = str(stock_code).zfill(6)
    if code.startswith("6"):
        return "sh" + code
    if code.startswith(("0", "3")):
        return "sz" + code
    if code.startswith(("4", "8")):
        return "bj" + code
    return None


def _retry(func, what: str):
    last = None
    for attempt in range(1, REQUEST_RETRY + 1):
        try:
            return func()
        except Exception as exc:  # noqa: BLE001
            last = exc
            if attempt < REQUEST_RETRY:
                time.sleep(REQUEST_SLEEP_SEC * attempt)
    raise RuntimeError(f"{what} 抓取失败：{last!r}")


def fetch_cb_daily(bond_code: str) -> pd.DataFrame | None:
    """抓单只转债日线。无法映射交易所或无数据返回 None。"""
    sym = cb_symbol(bond_code)
    if sym is None:
        return None
    df = _retry(lambda: ak.bond_zh_hs_cov_daily(symbol=sym), f"转债日线 {sym}")
    if df is None or df.empty or "date" not in df.columns:
        return None
    df = df.rename(columns={"date": "date"}).copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date")
    df["bond_code"] = str(bond_code).zfill(6)
    keep = ["date", "open", "high", "low", "close", "volume", "bond_code"]
    return df[[c for c in keep if c in df.columns]].reset_index(drop=True)


def fetch_stock_daily(stock_code: str, start_date: str = "20180101",
                      end_date: str = "20991231") -> pd.DataFrame | None:
    # end_date 默认给远期上限而不是写死当年年底：旧值 "20261231" 是颗定时炸弹，
    # 2027-01-01 起正股新数据会被静默裁掉（2026-07-05 审查发现）。
    """抓单只正股日线（不复权，用于历史溢价率重算）。新浪主，腾讯备。"""
    sym = stock_symbol(stock_code)
    if sym is None:
        return None

    # 主：新浪，字段全、历史长
    try:
        df = _retry(
            lambda: ak.stock_zh_a_daily(symbol=sym, adjust=STOCK_ADJUST),
            f"正股日线(新浪) {sym}",
        )
        df = _normalize_stock(df, stock_code)
        if df is not None:
            df = df[(df["date"] >= pd.to_datetime(start_date)) &
                    (df["date"] <= pd.to_datetime(end_date))].reset_index(drop=True)
            if not df.empty:
                return df
    except Exception:  # noqa: BLE001 - 降级到腾讯
        pass

    # 备：腾讯
    try:
        adj = STOCK_ADJUST if STOCK_ADJUST in ("qfq", "hfq") else ""
        df = _retry(
            lambda: ak.stock_zh_a_hist_tx(symbol=sym, start_date=start_date,
                                          end_date=end_date, adjust=adj),
            f"正股日线(腾讯) {sym}",
        )
        return _normalize_stock(df, stock_code)
    except Exception:  # noqa: BLE001
        return None


def _normalize_stock(df: pd.DataFrame | None, stock_code: str) -> pd.DataFrame | None:
    if df is None or df.empty or "date" not in df.columns:
        return None
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    df = df.dropna(subset=["date"]).sort_values("date")
    df["stock_code"] = str(stock_code).zfill(6)
    keep = ["date", "open", "high", "low", "close", "volume", "amount", "stock_code"]
    return df[[c for c in keep if c in df.columns]].reset_index(drop=True)


def polite_sleep() -> None:
    """批量抓取时相邻请求间礼貌停顿。"""
    time.sleep(DAILY_SLEEP_SEC)
