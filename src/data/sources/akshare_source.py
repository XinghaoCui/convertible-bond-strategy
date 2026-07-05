"""akshare 数据源：东财全域一览表 + 新浪实时行情。

- 东财 bond_zh_cov：覆盖最广（含待发、已上市），带转股溢价率、转股价值、发行规模、评级。
  作为合并基准。注意这些是快照值，且免费接口默认不含已退市券（幸存者偏差，见 docs）。
- 新浪 bond_zh_hs_cov_spot：当前可交易券的实时价、成交量、成交额，用来补流动性字段。
"""
from __future__ import annotations

import akshare as ak
import pandas as pd

from src.data.schema import (
    AKSHARE_COV_RENAME,
    SINA_SPOT_RENAME,
    normalize_bond_code,
)
from src.data.sources.base import DataSource


class AkshareSource(DataSource):
    name = "akshare"
    available = True

    def fetch_universe(self) -> pd.DataFrame:
        """东财一览表为基准，左接新浪实时行情补流动性。"""
        cov = self._retry(ak.bond_zh_cov, "bond_zh_cov 全域一览表")
        cov = cov.rename(columns=AKSHARE_COV_RENAME)
        keep = [c for c in AKSHARE_COV_RENAME.values() if c in cov.columns]
        cov = cov[keep].copy()
        cov["bond_code"] = cov["bond_code"].map(normalize_bond_code)
        cov = cov[cov["bond_code"].str.fullmatch(r"\d{6}")].copy()

        spot = self._fetch_spot()
        if spot is not None and not spot.empty:
            # 只用新浪补行情列，避免重复列覆盖基准；去重防止 merge 扇出把全域表整行翻倍
            #（集思录通道同位置一直有 drop_duplicates 护栏，这里补齐）
            spot_cols = ["bond_code", "volume", "amount", "bond_price"]
            spot = spot[[c for c in spot_cols if c in spot.columns]].drop_duplicates("bond_code")
            spot = spot.rename(columns={"bond_price": "bond_price_spot"})
            cov = cov.merge(spot, on="bond_code", how="left")
            # 实时价优先用新浪，缺失再回退东财一览表
            if "bond_price_spot" in cov.columns:
                cov["bond_price"] = cov["bond_price_spot"].where(
                    cov["bond_price_spot"].notna(), cov.get("bond_price")
                )
                cov = cov.drop(columns=["bond_price_spot"])
            cov["in_spot_universe"] = cov["bond_code"].isin(spot["bond_code"])
        else:
            cov["in_spot_universe"] = False

        return cov

    def _fetch_spot(self) -> pd.DataFrame | None:
        """新浪实时行情，失败不致命，返回 None 让上层降级。"""
        try:
            spot = self._retry(ak.bond_zh_hs_cov_spot, "bond_zh_hs_cov_spot 实时行情")
        except Exception:  # noqa: BLE001
            return None
        spot = spot.rename(columns=SINA_SPOT_RENAME)
        if "bond_code" not in spot.columns:
            return None
        spot["bond_code"] = spot["bond_code"].map(normalize_bond_code)
        for col in ("bond_price", "volume", "amount"):
            if col in spot.columns:
                spot[col] = pd.to_numeric(spot[col], errors="coerce")
        return spot
