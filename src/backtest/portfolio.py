"""组合权重构造：把"选哪些券、各占多少权重"从回测引擎里独立出来。

用途：当一个策略是多腿/多 sleeve 组合（如双低腿 + 下修腿、主策略 + 三层缓冲）时，
正确做法是先把它们合成【一张逐日目标权重表】，再交给统一引擎执行一次，
而不是分别回测两条净值、再按日收益率混合。后者绕过了引擎的真实成交、费用、
停牌和现金口径，是被禁止的简化路径。

所有权重表都是 date(index) × bond_code(columns)，可直接喂给 run_backtest 的 target_weight_wide。
"""
from __future__ import annotations

from collections import deque

import pandas as pd


class CoverageGuard:
    """字段塌缩护栏的通用基线（顺序扫描，稀疏日不进基线）。

    用法：每个"腿/层/篮子"配一个实例，逐日先问 collapsed(当日有效券数)；
    True＝塌缩日（维持上期持仓、别重选），False＝正常日（计数已记入基线）。
    基线只由正常日构成：tail(N) 中位数会在异常期过半时塌掉（2026-07-03 教训），
    顺序扫描则稀疏期再长也拖不垮常态中位数。floor<=0 关闭护栏。
    """

    def __init__(self, window: int = 20, floor: float = 0.6):
        self._counts: deque[int] = deque(maxlen=window)
        self.floor = floor

    def collapsed(self, avail: int) -> bool:
        if self.floor > 0 and self._counts:
            norm = pd.Series(self._counts).median()
            if avail < norm * self.floor:
                return True
        self._counts.append(int(avail))
        return False


def topn_weights(score_wide: pd.DataFrame, eligible_wide: pd.DataFrame | None,
                 n: int, buffer_mult: float = 1.0,
                 coverage_floor: float = 0.6) -> pd.DataFrame:
    """等权 top-N 目标权重，带降换手缓冲带（与引擎内的缓冲逻辑同构）。

    每个日期按双低分升序选最优 n 只等权；buffer_mult>1 时，已选券只要仍在
    top(buffer_mult×n) 内就保留，跌出更宽带才换出，减少边际换仓。

    字段塌缩护栏：某些字段（东财价值序列 premium/floor 等）更新滞后价格面板约两周，
    最新尾部会塌缩到只剩个别新券有值。若不设防，dropna 后候选池坍缩成一两只券，
    整层权重全砸上去，产生单券超配假信号（实测新券独占日单券权重 40%~64%）。
    护栏：当某日有效券数骤降到近 20 日常态的 coverage_floor 倍以下时，判定为字段塌缩日，
    维持上期持仓不重选（沿用缓冲带的 prev 机制）。设 coverage_floor<=0 可关闭护栏。
    """
    out = pd.DataFrame(0.0, index=score_wide.index, columns=score_wide.columns)
    band_n = int(round(buffer_mult * n))
    prev: list[str] = []
    guard = CoverageGuard(window=20, floor=coverage_floor)
    for d in score_wide.index:
        sc = score_wide.loc[d]
        if eligible_wide is not None and d in eligible_wide.index:
            ok = eligible_wide.loc[d].reindex(sc.index).fillna(False).astype(bool)
            sc = sc[ok]
        ranked = list(sc.dropna().sort_values().index)
        # 字段塌缩护栏：有效券数远低于近期常态 → 判定塌缩日。有上期持仓就维持不动；
        # 空仓状态也绝不往塌缩的横截面里建仓（那正是"整组权重砸进一两只券"的假信号），
        # 且无论哪种情况稀疏计数都不进常态基线（护栏纪律：基线只由正常日构成）。
        if guard.collapsed(len(ranked)):
            if prev:
                w = 1.0 / len(prev)
                for c in prev:
                    out.loc[d, c] = w
            continue
        if not ranked:
            prev = []
            continue
        if buffer_mult <= 1.0:
            target = ranked[:n]
        else:
            band = set(ranked[:band_n])
            kept = [c for c in prev if c in band]
            target = kept[:n]
            for c in ranked:
                if len(target) >= n:
                    break
                if c not in target:
                    target.append(c)
        prev = target
        if target:
            w = 1.0 / len(target)
            for c in target:
                out.loc[d, c] = w
    return out


def combine_weights(weights: list[pd.DataFrame], coeffs: list[float]) -> pd.DataFrame:
    """按系数线性合并多张权重表，再逐日归一化到权重和≤1（保持现金口径）。

    例：双低腿 0.5 + 下修腿 0.5。合并后每只券的目标权重是两腿贡献之和，
    交给引擎执行一次，得到一个真实的组合净值，而不是两条净值的事后混合。

    注意：输入腿中的 NaN 会被当 0 处理。引擎"整行 NaN=无指令保持持仓"的语义
    在合并后不保留——本函数只适合 topn_weights 这类显式 0 打底的稠密权重表，
    想表达"持仓不动"的稀疏权重表不要走这里。
    """
    if not weights:
        raise ValueError("至少需要一张权重表")
    if len(weights) != len(coeffs):
        raise ValueError(f"权重表 {len(weights)} 张与配比 {len(coeffs)} 个不一致，"
                         "zip 会静默丢掉多出的腿")
    idx = weights[0].index
    cols = weights[0].columns
    acc = pd.DataFrame(0.0, index=idx, columns=cols)
    for w, c in zip(weights, coeffs):
        acc = acc.add(w.reindex(index=idx, columns=cols).fillna(0.0) * c, fill_value=0.0)
    # 逐日归一化：权重和>1 才缩放回 1（避免杠杆），≤1 时原样保留现金，
    # 与引擎 target_weight_wide 的口径完全一致。
    s = acc.sum(axis=1)
    factor = s.copy()
    factor[s <= 1.0] = 1.0     # 权重和≤1：不缩放，剩余为现金
    factor[factor == 0.0] = 1.0  # 全空仓日：避免除零
    return acc.div(factor, axis=0).fillna(0.0)
