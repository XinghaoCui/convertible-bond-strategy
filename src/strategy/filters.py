"""可组合风控过滤器，输出逐日 eligibility 掩码（date × bond 的布尔表）。

每个过滤器独立、可单独开关，便于"逐个加，单独评估"。对齐到传入的 score_wide。

无泄漏说明：
    到期过滤   用到期日（发行时即确定，静态），距到期天数当日可算，无泄漏
    强赎过滤   用历史转股价值≥阈值（正股价≥转股价×1.3 即触发强赎），由历史价重建，无泄漏
    流动性过滤 用历史成交量的滚动均值做截面分位，无泄漏
    价格过滤   用当日价格，无泄漏
    评级过滤   评级只有当前快照、非历史值，对历史回测有前视偏差，已单独标注，默认可关
"""
from __future__ import annotations

import pandas as pd

from src.config import THRESHOLDS
from src.data.panel import load_all
from src.data.storage import load_latest_universe

# 评级打分：AA- 及以上视为合格（min_rating=AA-）
_RATING_RANK = {"AAA": 7, "AA+": 6, "AA": 5, "AA-": 4, "A+": 3, "A": 2, "A-": 1}


def _rating_rank(r) -> int:
    if not isinstance(r, str):
        return 0
    r = r.strip().replace("sti", "").strip()
    return _RATING_RANK.get(r, 0)


def build_filter_masks(score_wide: pd.DataFrame,
                       thresholds: dict | None = None) -> dict[str, pd.DataFrame]:
    """为每个过滤器生成一张对齐到 score_wide 的布尔掩码（True=通过）。"""
    th = {**THRESHOLDS, **(thresholds or {})}
    idx, cols = score_wide.index, score_wide.columns
    panel = _load_panel()
    uni = load_latest_universe()

    masks: dict[str, pd.DataFrame] = {}

    # 1) 价格上限：偏股高价券上行空间有限（默认 130）
    price = _pivot(panel, "bond_price", idx, cols)
    masks["max_price"] = price <= th["max_bond_price"]

    # 2) 强赎过滤：转股价值≥触发线×(1-缓冲) 视为强赎风险区，剔除
    #    强赎触发 = 正股价≥转股价×1.3 ⟺ 转股价值≥130
    #    conv_value 缺失＝无法证明它在风险区 → 从宽放行（与到期过滤"未知不剔除"同口径）。
    #    旧写法 NaN 比较为 False＝剔除：东财价值序列尾部一旦滞后，启用该掩码会把
    #    最近两周几乎全场误杀（2026-07-05 审查发现）。
    conv_value = _pivot(panel, "conv_value_em", idx, cols)
    redeem_line = 130.0 * (1.0 - th["redeem_buffer_pct"])
    masks["redeem"] = ~(conv_value >= redeem_line)

    # 3) 到期过滤：距到期不足 min_remaining_years 剔除（到期日静态，无泄漏）
    masks["maturity"] = _maturity_mask(uni, idx, cols, th["min_remaining_years"])

    # 4) 流动性过滤：20 日均量在当日截面分位以下剔除
    masks["liquidity"] = _liquidity_mask(idx, cols, q=0.2)

    # 5) 评级过滤（当前快照，前视偏差，默认可关）：低于 AA- 剔除
    masks["credit"] = _credit_mask(uni, idx, cols)

    return masks


def combine(masks: dict[str, pd.DataFrame], names: list[str]) -> pd.DataFrame | None:
    """按名字 AND 组合若干掩码。names 为空返回 None（即不过滤）。"""
    chosen = [masks[n] for n in names if n in masks]
    if not chosen:
        return None
    out = chosen[0]
    for m in chosen[1:]:
        out = out & m
    return out


# ---- 内部工具 ----

def _load_panel() -> pd.DataFrame:
    from src.config import DATA_DIR
    path = DATA_DIR / "daily" / "double_low_panel.csv"
    return pd.read_csv(path, dtype={"bond_code": str}, parse_dates=["date"])


def _pivot(panel: pd.DataFrame, value: str, idx, cols) -> pd.DataFrame:
    w = panel.pivot_table(index="date", columns="bond_code", values=value)
    return w.reindex(index=idx, columns=cols)


def _maturity_mask(uni, idx, cols, min_years) -> pd.DataFrame:
    mat = pd.to_datetime(uni.set_index("bond_code").get("maturity_date"), errors="coerce")
    mat = mat.reindex(cols)
    # 距到期年数 = (到期日 - 当日)/365.25，按列广播
    days = pd.DataFrame(index=idx, columns=cols, dtype=float)
    for b in cols:
        m = mat.get(b)
        if pd.isna(m):
            days[b] = 1e9  # 到期日未知则不因到期剔除（从宽）
        else:
            days[b] = (m - idx).days
    return (days / 365.25) >= min_years


def _liquidity_mask(idx, cols, q=0.2) -> pd.DataFrame:
    cb = load_all("cb")
    if cb.empty or "volume" not in cb.columns:
        return pd.DataFrame(True, index=idx, columns=cols)
    cb["bond_code"] = cb["bond_code"].astype(str).str.zfill(6)
    vol = cb.pivot_table(index="date", columns="bond_code", values="volume").reindex(index=idx, columns=cols)
    vol20 = vol.rolling(20, min_periods=5).mean()
    # 每日截面分位阈值，低于则剔除；无量的日子（NaN）视为不通过
    thresh = vol20.quantile(q, axis=1)
    mask = vol20.ge(thresh, axis=0)
    return mask.fillna(False)


def _credit_mask(uni, idx, cols) -> pd.DataFrame:
    rank = uni.set_index("bond_code").get("rating").reindex(cols).map(_rating_rank)
    ok = (rank >= _RATING_RANK["AA-"]).reindex(cols).fillna(False)
    # 静态评级按列广播到所有日期
    return pd.DataFrame({b: bool(ok.get(b, False)) for b in cols}, index=idx)
