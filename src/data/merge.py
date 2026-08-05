"""把多个数据源的 DataFrame 合并成一张规范的可转债全域表。

合并策略：以东财(akshare)为基准全域，左接集思录补风控字段、新浪补流动性。
字段冲突时按 SOURCE_PRIORITY 决定谁优先，并记录每条记录由哪些源覆盖。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from src.data.schema import CANONICAL_COLUMNS, META_COLUMNS

# 集思录优先提供的风控/到期字段（东财没有）
_JISILU_FILL = [
    "outstanding_size",
    "maturity_date",
    "conv_start_date",
    "last_trade_date",
    "redeem_trigger_price",
    "redeem_status",
    "redeem_count_days",
]


def merge_universe(
    akshare_df: pd.DataFrame,
    jisilu_df: pd.DataFrame | None,
    snapshot_date: str,
) -> pd.DataFrame:
    """合并各源，返回带规范列的全域表。akshare_df 必须有，jisilu_df 可为空。"""
    base = akshare_df.copy()
    base["in_redeem_universe"] = False
    base["outstanding_size_source"] = "MISSING"
    base["outstanding_size_is_fallback"] = False

    if jisilu_df is not None and not jisilu_df.empty:
        jsl = jisilu_df.copy()
        # 集思录补充列：只取东财缺的风控字段 + 覆盖标记
        add_cols = ["bond_code"] + [c for c in _JISILU_FILL if c in jsl.columns]
        add_cols += ["in_redeem_universe"]
        jsl_slim = jsl[[c for c in add_cols if c in jsl.columns]].drop_duplicates("bond_code")
        base = base.drop(columns=["in_redeem_universe"]).merge(
            jsl_slim, on="bond_code", how="left"
        )
        base["in_redeem_universe"] = base["in_redeem_universe"].fillna(False)

        # 剩余规模缺失时用发行规模兜底，但来源必须逐行显式保留。
        # 否则下游会把“非空”误读成真实余额覆盖，历史因子尤其危险。
        if "outstanding_size" in base.columns and "issue_size" in base.columns:
            observed = base["outstanding_size"].notna()
            base.loc[observed, "outstanding_size_source"] = "JISILU_CURRENT"
            fallback = ~observed & base["issue_size"].notna()
            base["outstanding_size"] = base["outstanding_size"].where(
                base["outstanding_size"].notna(), base["issue_size"]
            )
            base.loc[fallback, "outstanding_size_source"] = "ISSUE_SIZE_FALLBACK"
            base.loc[fallback, "outstanding_size_is_fallback"] = True
    else:
        # 集思录整表缺失时 in_redeem_universe 全为 False，可交易性判断只剩
        # 溢价率/新浪两条通道。打印警告让人知道这份快照的该字段不可信。
        print("[merge] 警告：本轮集思录数据缺失，in_redeem_universe 全为 False，"
              "到期/强赎/剩余规模字段未补充，本快照相关判断按降级口径看待")

    # 计算双低分：现价 + 转股溢价率（溢价率已是百分数）
    base["double_low_score"] = _compute_double_low(base)

    # 派生标记
    if "list_date" in base.columns:
        base["is_listed"] = base["list_date"].notna() & (base["list_date"].astype(str).str.len() > 0)
    else:
        base["is_listed"] = np.nan
    if "in_spot_universe" not in base.columns:
        base["in_spot_universe"] = False
    base["snapshot_date"] = snapshot_date

    # 补齐所有规范列，统一列顺序
    for col in CANONICAL_COLUMNS + META_COLUMNS:
        if col not in base.columns:
            base[col] = np.nan
    ordered = CANONICAL_COLUMNS + META_COLUMNS
    base = base[ordered].sort_values("double_low_score", na_position="last").reset_index(drop=True)
    return base


def _compute_double_low(df: pd.DataFrame) -> pd.Series:
    price = pd.to_numeric(df.get("bond_price"), errors="coerce")
    prem = pd.to_numeric(df.get("conv_premium_rate"), errors="coerce")
    return price + prem
