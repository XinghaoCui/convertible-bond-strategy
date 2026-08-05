"""组合权重构造：把"选哪些券、各占多少权重"从回测引擎里独立出来。

用途：当一个策略是多腿/多 sleeve 组合（如双低腿 + 下修腿、主策略 + 三层缓冲）时，
正确做法是先把它们合成【一张逐日目标权重表】，再交给统一引擎执行一次，
而不是分别回测两条净值、再按日收益率混合。后者绕过了引擎的真实成交、费用、
停牌和现金口径，是被禁止的简化路径。

所有权重表都是 date(index) × bond_code(columns)，可直接喂给 run_backtest 的 target_weight_wide。
"""
from __future__ import annotations

from collections import deque
from collections.abc import Callable

import numpy as np
import pandas as pd

from src.backtest.calendar import next_trading_day, rebalance_dates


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
                 coverage_floor: float = 0.6,
                 rebalance_freq: str | None = None,
                 execution_open_wide: pd.DataFrame | None = None) -> pd.DataFrame:
    """等权 top-N 目标权重，带降换手缓冲带（与引擎内的缓冲逻辑同构）。

    每个日期按双低分升序选最优 n 只等权；buffer_mult>1 时，已选券只要仍在
    top(buffer_mult×n) 内就保留，跌出更宽带才换出，减少边际换仓。

    字段塌缩护栏：某些字段（东财价值序列 premium/floor 等）更新滞后价格面板约两周，
    最新尾部会塌缩到只剩个别新券有值。若不设防，dropna 后候选池坍缩成一两只券，
    整层权重全砸上去，产生单券超配假信号（实测新券独占日单券权重 40%~64%）。
    护栏：当某日有效券数骤降到近 20 日常态的 coverage_floor 倍以下时，判定为字段塌缩日，
    维持上期持仓不重选（沿用缓冲带的 prev 机制）。设 coverage_floor<=0 可关闭护栏。
    rebalance_freq=None 保留逐日更新目标名单的旧语义；传 "W"/"M" 时，只在对应
    调仓信号日更新 prev 与缓冲带，非调仓日向前持有最近一次目标权重。这样周频策略
    的“上期持仓”是真实上一个周频目标，而不是由周中从未成交的假想名单改写。

    execution_open_wide 传入时，用下一交易日是否有正开盘价回放最基本的实际成交状态：
    新目标无开盘不视为已持有，旧持仓无开盘也不会凭空卖掉。后续缓冲带基于这份实际
    持仓，而不是理想目标。它只覆盖普通开盘可交易性；整手、容量、涨跌停和现金约束
    必须使用引擎的动态 target builder。
    """
    out = pd.DataFrame(0.0, index=score_wide.index, columns=score_wide.columns)
    band_n = int(round(buffer_mult * n))
    prev: list[str] = []
    guard = CoverageGuard(window=20, floor=coverage_floor)
    active_dates = (
        set(score_wide.index)
        if rebalance_freq is None
        else set(rebalance_dates(pd.DatetimeIndex(score_wide.index), rebalance_freq))
    )
    execution_open = (
        execution_open_wide.reindex(
            index=score_wide.index, columns=score_wide.columns,
        )
        if execution_open_wide is not None else None
    )
    actual: set[str] = set()
    pending: dict[pd.Timestamp, list[str]] = {}
    for d in score_wide.index:
        if execution_open is not None and d in pending:
            row = pd.to_numeric(execution_open.loc[d], errors="coerce")
            tradable = set(row[row.gt(0) & np.isfinite(row)].index.astype(str))
            desired = set(map(str, pending[d]))
            actual = (actual - tradable) | (desired & tradable)
        sc = score_wide.loc[d]
        eligible_codes = set(map(str, sc.index))
        if eligible_wide is not None and d in eligible_wide.index:
            ok = eligible_wide.loc[d].reindex(sc.index).fillna(False).astype(bool)
            eligible_codes = set(map(str, ok[ok].index))
            sc = sc[ok]
        ranked = list(sc.dropna().sort_values().index)
        collapsed = guard.collapsed(len(ranked))
        if d not in active_dates:
            if prev:
                out.loc[d, prev] = 1.0 / len(prev)
            continue
        # 字段塌缩护栏：有效券数远低于近期常态 → 判定塌缩日。有上期持仓就维持不动；
        # 空仓状态也绝不往塌缩的横截面里建仓（那正是"整组权重砸进一两只券"的假信号），
        # 且无论哪种情况稀疏计数都不进常态基线（护栏纪律：基线只由正常日构成）。
        if collapsed:
            base = actual if execution_open is not None else set(prev)
            carry = [c for c in prev if c in base and c in eligible_codes]
            carry.extend(sorted((base & eligible_codes) - set(carry)))
            prev = carry
            if carry:
                w = 1.0 / len(carry)
                for c in carry:
                    out.loc[d, c] = w
            if execution_open is not None:
                exec_day = next_trading_day(pd.DatetimeIndex(score_wide.index), d)
                if exec_day is not None:
                    pending[pd.Timestamp(exec_day)] = list(carry)
            continue
        if not ranked:
            prev = []
            if execution_open is not None:
                exec_day = next_trading_day(pd.DatetimeIndex(score_wide.index), d)
                if exec_day is not None:
                    pending[pd.Timestamp(exec_day)] = []
            continue
        if buffer_mult <= 1.0:
            target = ranked[:n]
        else:
            band = set(ranked[:band_n])
            base = actual if execution_open is not None else set(prev)
            kept = [c for c in ranked if c in base and c in band]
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
        if execution_open is not None:
            exec_day = next_trading_day(pd.DatetimeIndex(score_wide.index), d)
            if exec_day is not None:
                pending[pd.Timestamp(exec_day)] = list(target)
    return out


def combine_weights(weights: list[pd.DataFrame], coeffs: list[float]) -> pd.DataFrame:
    """按系数线性合并多张权重表，再逐日归一化到权重和≤1（保持现金口径）。

    例：双低腿 0.5 + 下修腿 0.5。合并后每只券的目标权重是两腿贡献之和，
    交给引擎执行一次，得到一个真实的组合净值，而不是两条净值的事后混合。

    注意：输入腿中的 NaN 会被当 0 处理。引擎"整行 NaN=无指令保持持仓"的语义
    在合并后不保留，本函数只适合 topn_weights 这类显式 0 打底的稠密权重表，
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


TargetWeightBuilder = Callable[[pd.Timestamp, pd.Series], pd.Series]


def topn_target_builder(
    score_wide: pd.DataFrame,
    eligible_wide: pd.DataFrame | None,
    n: int,
    buffer_mult: float = 1.0,
    coverage_floor: float = 0.6,
) -> TargetWeightBuilder:
    """Build signal-date weights from the engine's actual current holdings.

    Unlike a precomputed target table, this callback receives the shares that
    really survived prior execution constraints.  A target that failed to fill
    can therefore never become a phantom buffered holding next week.
    """
    if n <= 0:
        raise ValueError("n must be positive")
    if buffer_mult < 1.0:
        raise ValueError("buffer_mult must be at least 1")
    score = score_wide.copy()
    eligible = (
        eligible_wide.reindex(index=score.index, columns=score.columns)
        if eligible_wide is not None else None
    )
    guard = CoverageGuard(window=20, floor=coverage_floor)
    collapsed_by_date: dict[pd.Timestamp, bool] = {}
    for day in score.index:
        row = score.loc[day]
        if eligible is not None:
            ok = eligible.loc[day].fillna(False).astype(bool)
            row = row[ok]
        collapsed_by_date[pd.Timestamp(day)] = guard.collapsed(
            int(row.notna().sum()),
        )
    band_n = int(round(buffer_mult * n))
    previous_target: set[str] | None = None

    def build(signal_day: pd.Timestamp, shares: pd.Series) -> pd.Series:
        nonlocal previous_target
        day = pd.Timestamp(signal_day)
        row = score.loc[day]
        if eligible is None:
            ok = pd.Series(True, index=row.index)
        else:
            ok = eligible.loc[day].reindex(row.index).fillna(False).astype(bool)
        eligible_codes = set(map(str, ok[ok].index))
        actual_held = {
            str(code) for code, value in shares.items()
            if pd.notna(value) and abs(float(value)) > 1e-12
        }
        # A combined account exposes aggregate shares, not sleeve ownership.
        # Keep only names that this builder targeted last time; otherwise a
        # different leg's position could masquerade as this leg's incumbent.
        # The first call accepts the supplied account snapshot because a
        # migrated paper account has no historical sleeve attribution.
        held = (
            actual_held
            if previous_target is None
            else actual_held & previous_target
        )
        if collapsed_by_date.get(day, False):
            target = sorted(held & eligible_codes)
        else:
            ranked = list(row[ok & row.notna()].sort_values().index.astype(str))
            if buffer_mult <= 1.0:
                target = ranked[:n]
            else:
                band = set(ranked[:band_n])
                target = [code for code in ranked if code in held and code in band][:n]
                for code in ranked:
                    if len(target) >= n:
                        break
                    if code not in target:
                        target.append(code)
        out = pd.Series(0.0, index=score.columns, dtype=float)
        if target:
            out.loc[target] = 1.0 / len(target)
        previous_target = set(target)
        return out

    return build


def combine_target_builders(
    builders: list[TargetWeightBuilder],
    coeffs: list[float],
) -> TargetWeightBuilder:
    """Combine actual-holding-aware target builders into one account target."""
    if not builders:
        raise ValueError("at least one target builder is required")
    if len(builders) != len(coeffs):
        raise ValueError("builders and coeffs length mismatch")
    weights = np.asarray(coeffs, dtype=float)
    if not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
        raise ValueError("coeffs must be finite, non-negative, and sum positive")
    weights = weights / weights.sum()

    def build(signal_day: pd.Timestamp, shares: pd.Series) -> pd.Series:
        rows = [
            builder(signal_day, shares) * float(weight)
            for builder, weight in zip(builders, weights, strict=True)
        ]
        out = rows[0].copy()
        for row in rows[1:]:
            out = out.add(row, fill_value=0.0)
        total = float(out.sum())
        if total > 1.0:
            out = out / total
        return out.fillna(0.0)

    return build
