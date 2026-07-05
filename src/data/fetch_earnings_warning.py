"""抓业绩预告（东财 stock_yjyg_em）并缓存，供无前视困境掩码使用。

每个报告期一份缓存 data/earnings_warning/<period>.csv，列 [股票代码, 预告类型, 公告日期,
report_period]。困境掩码用【公告日期】把信号 lag 到披露日才生效，做到逐时点无前视。

缓存纪律（同类病 #1）：
  - 已定稿的老报告期（预告窗口关闭）永久缓存、直接跳过。
  - 未定稿的近期报告期每次重抓（年报预告到次年 4 月底仍在陆续披露）。
  - 抓失败不写空缓存、退回旧缓存并告警（一次网络抖动不能把该期永久钉成空）。

用法（仓库根）：
    python -m src.data.fetch_earnings_warning            # 增量抓 2017 至今全部报告期
    python -m src.data.fetch_earnings_warning --refresh  # 忽略缓存强制重抓
"""
from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import akshare as ak
import pandas as pd

from src.config import DATA_DIR
from src.data.daily import _retry, polite_sleep

EW_DIR = DATA_DIR / "earnings_warning"
# 真恶化困境类：首亏（首次亏损）、续亏（持续亏损）、增亏（亏损扩大）。
# 刻意排除扭亏（转为盈利）、减亏（亏损收窄）、预减（下降但仍盈利），它们不是恶化。
DISTRESS_TYPES = ("首亏", "续亏", "增亏")
# 预告窗口关闭天数：年报预告到次年 4 月底（约期末后 120 天）才出齐，给到 150 天留余量
_WINDOW_DAYS = 150


def report_periods(start_year: int = 2017, until: dt.date | None = None) -> list[str]:
    """生成季度报告期串 YYYYMMDD（0331/0630/0930/1231），到 until（含）为止。"""
    if until is None:
        until = dt.date.today()
    out = []
    for year in range(start_year, until.year + 1):
        for month, day in ((3, 31), (6, 30), (9, 30), (12, 31)):
            qe = dt.date(year, month, day)
            if qe <= until:
                out.append(qe.strftime("%Y%m%d"))
    return out


def _finalized(period: str, today: dt.date | None = None) -> bool:
    """该报告期的预告披露窗口是否已关闭（关闭才可永久缓存、直接跳过）。"""
    if today is None:
        today = dt.date.today()
    period_end = dt.datetime.strptime(period, "%Y%m%d").date()
    return period_end + dt.timedelta(days=_WINDOW_DAYS) < today


def fetch_period(date: str) -> pd.DataFrame | None:
    """抓单个报告期的业绩预告。无数据或缺公告日期列返回 None。"""
    df = _retry(lambda: ak.stock_yjyg_em(date=date), f"业绩预告 {date}")
    if df is None or df.empty or "公告日期" not in df.columns or "预告类型" not in df.columns:
        return None
    out = df[["股票代码", "预告类型", "公告日期"]].copy()
    out["股票代码"] = out["股票代码"].astype(str).str.zfill(6)
    out["公告日期"] = pd.to_datetime(out["公告日期"], errors="coerce")
    out = out.dropna(subset=["公告日期"])
    out["report_period"] = str(date)
    return out.reset_index(drop=True)


def run(refresh: bool = False, today: dt.date | None = None, start_year: int = 2017) -> dict:
    EW_DIR.mkdir(parents=True, exist_ok=True)
    if today is None:
        today = dt.date.today()
    periods = report_periods(start_year, today)
    ok = skip = fail = 0
    failed = []
    for period in periods:
        path = EW_DIR / f"{period}.csv"
        if not refresh and path.exists() and _finalized(period, today):
            skip += 1
            continue
        df = None
        try:
            df = fetch_period(period)
        except Exception as exc:  # noqa: BLE001 - 单期失败不致命，记下继续
            print(f"[earnings_warning] {period} 抓取失败：{exc!r}（保留旧缓存）")
        if df is None or df.empty:
            # 抓失败不写空缓存：有旧缓存就留着，没有就下次再补
            fail += 1
            failed.append(period)
            continue
        tmp = path.with_suffix(".tmp")
        df.to_csv(tmp, index=False, encoding="utf-8-sig")
        tmp.replace(path)
        ok += 1
        polite_sleep()
    print(f"[earnings_warning] 完成：新抓 {ok}、跳过（已定稿）{skip}、失败 {fail}，共 {len(periods)} 期")
    if failed:
        print(f"[earnings_warning] 失败报告期（保留旧缓存，下次重试）：{failed}")
    return {"ok": ok, "skip": skip, "fail": fail, "failed": failed, "periods": periods}


def load_distress_events(cache_dir: Path | None = None,
                         distress_types: tuple[str, ...] = DISTRESS_TYPES) -> pd.DataFrame:
    """读全部缓存，拼成困境事件长表 [股票代码, 公告日期, 预告类型, report_period]。

    只保留真恶化类（默认首亏/续亏/增亏），公告日期解析为 datetime，用于无前视掩码。
    """
    cache_dir = Path(cache_dir) if cache_dir is not None else EW_DIR
    cols = ["股票代码", "公告日期", "预告类型", "report_period"]
    frames = []
    if cache_dir.exists():
        for f in sorted(cache_dir.glob("*.csv")):
            try:
                frames.append(pd.read_csv(f, dtype={"股票代码": str}))
            except Exception:  # noqa: BLE001 - 损坏缓存跳过
                continue
    if not frames:
        return pd.DataFrame(columns=cols)
    ev = pd.concat(frames, ignore_index=True)
    if "预告类型" not in ev.columns:
        return pd.DataFrame(columns=cols)
    ev = ev[ev["预告类型"].isin(distress_types)].copy()
    ev["股票代码"] = ev["股票代码"].astype(str).str.zfill(6)
    ev["公告日期"] = pd.to_datetime(ev["公告日期"], errors="coerce")
    ev = ev.dropna(subset=["公告日期"])
    if "report_period" not in ev.columns:
        ev["report_period"] = ""
    return ev[cols].reset_index(drop=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--refresh", action="store_true", help="忽略缓存强制重抓全部报告期")
    parser.add_argument("--start-year", default=2017, type=int)
    args = parser.parse_args()
    run(refresh=args.refresh, start_year=args.start_year)


if __name__ == "__main__":
    main()
