"""本地存储：按日期保存可转债全域快照。

同时存 CSV（utf-8-sig，Excel 直接能开）和 parquet（若有引擎，体积小、类型稳）。
快照按日期分目录，便于以后做时间序列和复盘。数据默认不进 Git。
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import CB_UNIVERSE_DIR, ensure_dirs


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
    df.to_csv(latest, index=False, encoding="utf-8-sig")
    written["latest"] = latest

    return written


def load_latest_universe() -> pd.DataFrame:
    """读最新一份全域快照。"""
    latest = CB_UNIVERSE_DIR / "cb_universe_latest.csv"
    if not latest.exists():
        raise FileNotFoundError(f"未找到全域快照：{latest}，请先运行 fetch_cb_list。")
    return pd.read_csv(latest, dtype={"bond_code": str, "stock_code": str})
