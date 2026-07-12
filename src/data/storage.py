"""本地存储：按日期保存可转债全域快照。

同时存 CSV（utf-8-sig，Excel 直接能开）和 parquet（若有引擎，体积小、类型稳）。
快照按日期分目录，便于以后做时间序列和复盘。数据默认不进 Git。
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import CB_DAILY_DIR, CB_UNIVERSE_DIR, STOCK_DAILY_DIR, ensure_dirs


def _atomic_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        df.to_csv(tmp, index=False, encoding="utf-8-sig")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def save_universe_snapshot(df: pd.DataFrame, snapshot_date: str) -> dict[str, Path]:
    """保存一份全域快照，返回写出的文件路径。"""
    ensure_dirs()
    day_dir = CB_UNIVERSE_DIR / snapshot_date
    day_dir.mkdir(parents=True, exist_ok=True)

    written: dict[str, Path] = {}

    csv_path = day_dir / f"cb_universe_{snapshot_date}.csv"
    df.to_csv(csv_path, index=False, encoding="utf-8-sig")
    written["csv"] = csv_path

    # parquet 需要 pyarrow/fastparquet，没有就跳过，不让整个流程失败
    try:
        pq_path = day_dir / f"cb_universe_{snapshot_date}.parquet"
        df.to_parquet(pq_path, index=False)
        written["parquet"] = pq_path
    except Exception:  # noqa: BLE001 - 缺引擎时优雅跳过
        pass

    # 同时维护一份"最新"快捷方式，下游默认读它
    latest = CB_UNIVERSE_DIR / "cb_universe_latest.csv"
    _atomic_csv(df, latest)
    written["latest"] = latest

    return written


def load_latest_universe() -> pd.DataFrame:
    """读最新一份全域快照。"""
    latest = CB_UNIVERSE_DIR / "cb_universe_latest.csv"
    if not latest.exists():
        raise FileNotFoundError(f"未找到全域快照：{latest}，请先运行 fetch_cb_list。")
    return pd.read_csv(latest, dtype={"bond_code": str, "stock_code": str})


# ---- 日线存取 ----

def _daily_path(kind: str, code: str) -> Path:
    base = CB_DAILY_DIR if kind == "cb" else STOCK_DAILY_DIR
    return base / f"{code}.csv"


def save_daily(kind: str, code: str, df: pd.DataFrame) -> Path:
    """保存单只日线（kind=cb 或 stock）。

    先写临时文件再原子替换：直写被中断会留下截断的 CSV，而存在性/新鲜度检查
    会永久信任这个半截文件（与 positions.csv 2026-07-03 修过的问题同类）。
    """
    ensure_dirs()
    path = _daily_path(kind, code)
    tmp = path.with_suffix(".tmp")
    df.to_csv(tmp, index=False, encoding="utf-8-sig")
    tmp.replace(path)
    return path


def daily_exists_fresh(kind: str, code: str, min_last_date: str | None = None) -> bool:
    """该标的日线是否已存在且足够新（最后日期 >= min_last_date）。用于增量跳过。"""
    path = _daily_path(kind, code)
    if not path.exists():
        return False
    if min_last_date is None:
        return True
    try:
        tail = pd.read_csv(path, usecols=["date"])
        last = pd.to_datetime(tail["date"], errors="coerce").max()
        return pd.notna(last) and last >= pd.to_datetime(min_last_date)
    except Exception:  # noqa: BLE001
        return False


def load_daily(kind: str, code: str) -> pd.DataFrame | None:
    path = _daily_path(kind, code)
    if not path.exists():
        return None
    code_col = "bond_code" if kind == "cb" else "stock_code"
    return pd.read_csv(path, parse_dates=["date"], dtype={code_col: str})
