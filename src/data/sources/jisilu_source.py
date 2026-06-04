"""集思录数据源。

两条通道：
- bond_cb_redeem_jsl：免登录可用，提供到期日、剩余规模、强赎触发价/状态/天计数，
  正好补齐东财一览表缺的风控字段。这是当前的主用通道。
- bond_cb_jsl：需要集思录登录 cookie（环境变量 JISILU_COOKIE），字段更全。
  没配 cookie 时自动跳过，不报错。

集思录对强赎、双低、溢价率的口径在业内是事实标准，适合做交叉校验。
"""
from __future__ import annotations

import akshare as ak
import pandas as pd

from src.config import JISILU_COOKIE
from src.data.schema import JISILU_REDEEM_RENAME, normalize_bond_code
from src.data.sources.base import DataSource


class JisiluSource(DataSource):
    name = "jisilu"
    available = True

    def fetch_universe(self) -> pd.DataFrame:
        """以免登录强赎表为主，返回带风控字段的 DataFrame。"""
        redeem = self._retry(ak.bond_cb_redeem_jsl, "bond_cb_redeem_jsl 强赎表")
        redeem = redeem.rename(columns=JISILU_REDEEM_RENAME)
        keep = [c for c in JISILU_REDEEM_RENAME.values() if c in redeem.columns]
        redeem = redeem[keep].copy()
        redeem["bond_code"] = redeem["bond_code"].map(normalize_bond_code)
        redeem = redeem[redeem["bond_code"].str.fullmatch(r"\d{6}")].copy()
        redeem["in_redeem_universe"] = True

        # 数值列清洗
        for col in ("outstanding_size", "issue_size", "redeem_trigger_price",
                    "bond_price", "stock_price", "conv_price", "redeem_count_days"):
            if col in redeem.columns:
                redeem[col] = pd.to_numeric(redeem[col], errors="coerce")
        return redeem

    def fetch_full(self) -> pd.DataFrame | None:
        """需要 cookie 的全量集思录表。没配 cookie 返回 None。"""
        if not JISILU_COOKIE:
            return None
        try:
            return self._retry(
                lambda: ak.bond_cb_jsl(cookie=JISILU_COOKIE),
                "bond_cb_jsl 集思录全量表",
            )
        except Exception:  # noqa: BLE001
            return None
