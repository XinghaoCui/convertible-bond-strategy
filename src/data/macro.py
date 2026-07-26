"""Macro series used by attribution research.

The ChinaBond endpoint limits each request to less than one year.  The loader
therefore fetches deterministic chunks, validates the exact government curve,
and only replaces the cache after every requested chunk succeeds.
"""
from __future__ import annotations

import datetime as dt
from collections.abc import Callable
from pathlib import Path

import akshare as ak
import pandas as pd

from src.config import DATA_DIR, PANEL_START

CGB_CACHE = "cgb_10y_yield.csv"
CSI300_CACHE = "benchmark_csi300_index.csv"
CHINABOND_CURVE = "中债国债收益率曲线"
CHUNK_DAYS = 330
MARKET_DATA_MAX_AGE_DAYS = 7


def _chunk_ranges(start: pd.Timestamp, end: pd.Timestamp) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Split an inclusive range into endpoint-safe, gap-free chunks."""
    start = pd.Timestamp(start).normalize()
    end = pd.Timestamp(end).normalize()
    if end < start:
        return []
    out: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    cursor = start
    while cursor <= end:
        chunk_end = min(cursor + pd.Timedelta(days=CHUNK_DAYS), end)
        out.append((cursor, chunk_end))
        cursor = chunk_end + pd.Timedelta(days=1)
    return out


def _parse_cgb_10y(raw: pd.DataFrame) -> pd.Series:
    """Extract the exact ChinaBond government 10-year yield, in percent."""
    required = {"曲线名称", "日期", "10年"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"ChinaBond response missing columns: {sorted(missing)}")
    frame = raw.loc[raw["曲线名称"].astype(str).eq(CHINABOND_CURVE), ["日期", "10年"]].copy()
    frame["date"] = pd.to_datetime(frame["日期"], errors="coerce")
    frame["yield_pct"] = pd.to_numeric(frame["10年"], errors="coerce")
    frame = frame.dropna(subset=["date", "yield_pct"])
    frame = frame[frame["yield_pct"].between(0.0, 20.0)]
    if frame.empty:
        raise ValueError("ChinaBond response contains no valid government 10-year yields")
    series = (frame.drop_duplicates("date", keep="last")
              .set_index("date")["yield_pct"].sort_index())
    series.name = "cgb_10y_yield_pct"
    return series


def _read_series(path: Path, value: str) -> pd.Series | None:
    if not path.exists():
        return None
    try:
        frame = pd.read_csv(path, parse_dates=["date"])
        values = pd.to_numeric(frame[value], errors="coerce")
        series = pd.Series(values.to_numpy(), index=frame["date"], name=value).dropna()
        return series[~series.index.duplicated(keep="last")].sort_index()
    except (OSError, ValueError, KeyError):
        return None


def _write_series(series: pd.Series, path: Path, value: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    series.rename(value).rename_axis("date").reset_index().to_csv(
        path, index=False, encoding="utf-8-sig",
    )


def load_cgb_10y_yield(
    start: str | pd.Timestamp = PANEL_START,
    end: str | pd.Timestamp | None = None,
    *,
    refresh: bool = False,
    fetcher: Callable[..., pd.DataFrame] | None = None,
) -> pd.Series:
    """Load the ChinaBond government 10-year yield with incremental caching.

    A failed refresh falls back to the existing cache only when the cache covers
    the requested start.  Partial network results are never committed.
    """
    start_ts = pd.Timestamp(start).normalize()
    end_ts = pd.Timestamp(end or dt.date.today()).normalize()
    cache_path = DATA_DIR / CGB_CACHE
    cached = _read_series(cache_path, "yield_pct")
    if cached is not None and not refresh:
        last_needed = end_ts - pd.Timedelta(days=7)
        if cached.index.min() <= start_ts + pd.Timedelta(days=7) and cached.index.max() >= last_needed:
            return cached.loc[(cached.index >= start_ts) & (cached.index <= end_ts)].rename(
                "cgb_10y_yield_pct",
            )

    fetch = fetcher or ak.bond_china_yield
    fetch_start = start_ts
    if cached is not None and not refresh:
        fetch_start = max(start_ts, cached.index.max() - pd.Timedelta(days=10))
    pieces: list[pd.Series] = []
    try:
        for left, right in _chunk_ranges(fetch_start, end_ts):
            raw = fetch(start_date=left.strftime("%Y%m%d"), end_date=right.strftime("%Y%m%d"))
            pieces.append(_parse_cgb_10y(raw))
        if not pieces:
            raise ValueError("No ChinaBond request ranges were generated")
        fresh = pd.concat(pieces).sort_index()
        fresh = fresh[~fresh.index.duplicated(keep="last")]
        combined = fresh if cached is None else pd.concat([cached, fresh]).sort_index()
        combined = combined[~combined.index.duplicated(keep="last")]
        if (combined.index.min() > start_ts + pd.Timedelta(days=7)
                or combined.index.max() < end_ts - pd.Timedelta(days=7)):
            raise ValueError("ChinaBond refresh did not cover the requested attribution window")
        _write_series(combined, cache_path, "yield_pct")
        return combined.loc[(combined.index >= start_ts) & (combined.index <= end_ts)].rename(
            "cgb_10y_yield_pct",
        )
    except Exception:
        if cached is not None and cached.index.min() <= start_ts + pd.Timedelta(days=7):
            return cached.loc[(cached.index >= start_ts) & (cached.index <= end_ts)].rename(
                "cgb_10y_yield_pct",
            )
        raise


def load_csi300_index(
    *,
    refresh: bool = False,
    fetcher: Callable[..., pd.DataFrame] | None = None,
) -> pd.Series:
    """Load CSI 300 close levels, used only as an equity-market control."""
    cache_path = DATA_DIR / CSI300_CACHE
    cached = _read_series(cache_path, "close")
    recent_floor = (
        pd.Timestamp.today().normalize()
        - pd.Timedelta(days=MARKET_DATA_MAX_AGE_DAYS)
    )
    if cached is not None and not refresh and cached.index.max() >= recent_floor:
        return cached.rename("csi300_close")

    fetch = fetcher or ak.stock_zh_index_daily_tx
    try:
        raw = fetch(symbol="sh000300")
        if not {"date", "close"}.issubset(raw.columns):
            raise ValueError("CSI 300 response missing date/close")
        dates = pd.to_datetime(raw["date"], errors="coerce")
        values = pd.to_numeric(raw["close"], errors="coerce")
        series = pd.Series(values.to_numpy(), index=dates, name="close").dropna()
        series = series[~series.index.duplicated(keep="last")].sort_index()
        if series.empty or series.index.max() < recent_floor:
            raise ValueError("CSI 300 response is empty or stale")
        _write_series(series, cache_path, "close")
        return series.rename("csi300_close")
    except Exception as exc:
        if cached is not None:
            print(
                "[macro] 警告：沪深300刷新失败，退回缓存"
                f"（最新 {cached.index.max().date()}）：{exc!r}"
            )
            return cached.rename("csi300_close")
        raise
