"""宁稳网数据源（交叉校验，待接入）。

宁稳网（ninvest / 宁稳网）在可转债圈被用来交叉校验双低、到期收益率、下修博弈等口径，
但没有稳定的免费 API，需要登录后抓取页面或私有接口。本适配器先保留统一接口和文档，
标记为不可用，等确有需要时再实现抓取。这样多源框架留好了扩展位，不影响当前流程。

接入计划见 docs/data_sources.md 的"宁稳网"小节。
"""
from __future__ import annotations

import pandas as pd

from src.data.sources.base import DataSource, FetchError


class NinwinSource(DataSource):
    name = "ninwin"
    available = False  # 尚未接入，编排层会自动跳过

    def fetch_universe(self) -> pd.DataFrame:
        raise FetchError(
            "宁稳网适配器尚未接入：无稳定免费接口，需登录抓取。"
            "当前用东财+集思录+新浪三源已覆盖回测所需字段，宁稳网留作后续交叉校验。"
        )
