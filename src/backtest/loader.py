"""把历史面板转成回测引擎要的 wide 表（date × bond_code）。"""
from __future__ import annotations

import pandas as pd

from src.config import DATA_DIR
from src.data.panel import load_all


def load_score_wide() -> pd.DataFrame:
    """双低分 wide 表，来自历史双低面板。"""
    path = DATA_DIR / "daily" / "double_low_panel.csv"
    if not path.exists():
        raise FileNotFoundError(f"未找到双低面板：{path}，请先运行 build_double_low。")
    df = pd.read_csv(path, dtype={"bond_code": str}, parse_dates=["date"])
    return df.pivot_table(index="date", columns="bond_code", values="double_low")


def load_price_wide() -> tuple[pd.DataFrame, pd.DataFrame]:
    """转债开盘价、收盘价 wide 表，来自转债日线。"""
    cb = load_all("cb")
    if cb.empty:
        raise FileNotFoundError("未找到转债日线，请先运行 fetch_daily。")
    cb["bond_code"] = cb["bond_code"].astype(str).str.zfill(6)
    open_wide = cb.pivot_table(index="date", columns="bond_code", values="open")
    close_wide = cb.pivot_table(index="date", columns="bond_code", values="close")
    return open_wide, close_wide


def aligned_wides() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """返回对齐到同一日历与券集合的 (score, open, close)。"""
    score = load_score_wide()
    open_wide, close_wide = load_price_wide()
    cols = sorted(set(score.columns) & set(close_wide.columns))
    cal = close_wide.index.union(score.index).sort_values()
    score = score.reindex(index=cal, columns=cols)
    open_wide = open_wide.reindex(index=cal, columns=cols)
    close_wide = close_wide.reindex(index=cal, columns=cols)
    return score, open_wide, close_wide
