"""把历史面板转成回测引擎要的 wide 表（date × bond_code）。"""
from __future__ import annotations

import pandas as pd

from src.config import DATA_DIR, PANEL_START
from src.data.panel import load_all
from src.data.quality import is_active
from src.data.storage import load_latest_universe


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
    """返回对齐到同一日历与券集合的 (score, open, close)。

    日历统一从 PANEL_START 起：退市老券的日线可回溯到 2015，若不裁剪，
    价格侧会把回测日历拖回横截面极薄的早年（前几年全空仓、年化被稀释）。
    """
    score = load_score_wide()
    open_wide, close_wide = load_price_wide()
    cols = sorted(set(score.columns) & set(close_wide.columns))
    cal = close_wide.index.union(score.index).sort_values()
    cal = cal[cal >= pd.Timestamp(PANEL_START)]
    score = score.reindex(index=cal, columns=cols)
    open_wide = open_wide.reindex(index=cal, columns=cols)
    close_wide = close_wide.reindex(index=cal, columns=cols)
    return score, open_wide, close_wide


def coverage_summary(score_wide: pd.DataFrame) -> dict:
    """回测历史面板相对最新全域快照的覆盖摘要。"""
    out = {
        "panel_bonds": int(score_wide.dropna(axis=1, how="all").shape[1]),
        "panel_start": str(score_wide.index.min().date()) if len(score_wide.index) else None,
        "panel_end": str(score_wide.index.max().date()) if len(score_wide.index) else None,
        "note": "历史双低面板来自当前可获取历史数据的转债集合，不等同于完整历史上市/退市全域。",
    }
    try:
        uni = load_latest_universe()
    except FileNotFoundError:
        return out
    active = uni[is_active(uni)]
    out.update({
        "latest_universe_bonds": int(len(uni)),
        "latest_active_bonds": int(len(active)),
        "panel_vs_latest_universe_pct": round(out["panel_bonds"] / max(len(uni), 1) * 100, 2),
        "panel_vs_latest_active_pct": round(out["panel_bonds"] / max(len(active), 1) * 100, 2),
    })
    return out
