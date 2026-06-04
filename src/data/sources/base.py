"""数据源抽象接口。

每个源（akshare、集思录、新浪、宁稳网）实现同一个接口，编排层只跟接口打交道。
加源、换源、关掉某个源，都不影响合并和下游。这样多源架构是可插拔的。
"""
from __future__ import annotations

import time
from abc import ABC, abstractmethod

import pandas as pd

from src.config import REQUEST_RETRY, REQUEST_SLEEP_SEC


class FetchError(RuntimeError):
    """某个源抓取失败时抛出，编排层捕获后优雅降级。"""


class DataSource(ABC):
    """可转债数据源基类。

    子类至少实现 `fetch_universe()`，返回一个 DataFrame，列名已按 schema 规范化，
    并带一个 `bond_code` 主键列。`available` 标记该源当前是否可用（如宁稳网未接入）。
    """

    name: str = "base"
    available: bool = True

    @abstractmethod
    def fetch_universe(self) -> pd.DataFrame:
        """抓取该源能提供的可转债全域数据，返回规范化后的 DataFrame。"""
        raise NotImplementedError

    def _retry(self, func, what: str):
        """带重试的调用包装，网络抖动时多试几次再放弃。"""
        last = None
        for attempt in range(1, REQUEST_RETRY + 1):
            try:
                return func()
            except Exception as exc:  # noqa: BLE001 - 故意宽捕获后重试
                last = exc
                if attempt < REQUEST_RETRY:
                    time.sleep(REQUEST_SLEEP_SEC * attempt)
        raise FetchError(f"[{self.name}] {what} 抓取失败：{last!r}")
