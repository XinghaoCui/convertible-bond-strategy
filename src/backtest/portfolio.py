"""组合权重构造：把"选哪些券、各占多少权重"从回测引擎里独立出来。

用途：当一个策略是多腿/多 sleeve 组合（如双低腿 + 下修腿、主策略 + 三层缓冲）时，
正确做法是先把它们合成【一张逐日目标权重表】，再交给统一引擎执行一次，
而不是分别回测两条净值、再按日收益率混合。后者绕过了引擎的真实成交、费用、
停牌和现金口径，是被禁止的简化路径。

所有权重表都是 date(index) × bond_code(columns)，可直接喂给 run_backtest 的 target_weight_wide。
"""
from __future__ import annotations

import pandas as pd


def topn_weights(score_wide: pd.DataFrame, eligible_wide: pd.DataFrame | None,
                 n: int, buffer_mult: float = 1.0) -> pd.DataFrame:
    """等权 top-N 目标权重，带降换手缓冲带（与引擎内的缓冲逻辑同构）。

    每个日期按双低分升序选最优 n 只等权；buffer_mult>1 时，已选券只要仍在
    top(buffer_mult×n) 内就保留，跌出更宽带才换出，减少边际换仓。
    """
    out = pd.DataFrame(0.0, index=score_wide.index, columns=score_wide.columns)
    band_n = int(round(buffer_mult * n))
    prev: list[str] = []
    for d in score_wide.index:
        sc = score_wide.loc[d]
        if eligible_wide is not None and d in eligible_wide.index:
            ok = eligible_wide.loc[d].reindex(sc.index).fillna(False).astype(bool)
            sc = sc[ok]
        ranked = list(sc.dropna().sort_values().index)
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
    """
    if not weights:
        raise ValueError("至少需要一张权重表")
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
