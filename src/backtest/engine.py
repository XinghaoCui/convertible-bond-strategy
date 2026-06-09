"""无泄漏回测引擎（份额法）。

纪律：
    信号在调仓日 t 收盘产生（按双低分升序选 top N），成交在下一交易日 t+1 开盘，
    之后每日按收盘盯市。任何 t 日决策只用 ≤t 的数据，杜绝未来函数。

实现：
    维护现金 + 每只券的份额。调仓日在开盘把组合调成等权 top N，按成交额计交易成本。
    调仓之间份额不变（买入持有，权重自然漂移），每日收盘算净值。
    停牌（当日无价）则保持持有不动；退市（长期无价）在调仓日按最后价清算。

已知简化（v1 基线，阶段 3 再收紧）：
    - 退市清算用最后有效收盘价，未建模退市当日的极端滑点
    - 仅做最小静态过滤（价格为正、有双低分、次日有开盘价），风控过滤留到阶段 3
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.backtest.calendar import next_trading_day, rebalance_dates

STALE_DAYS = 10  # 持仓超过这么多交易日没有新价，视为退市，调仓日清算


@dataclass
class BacktestResult:
    nav: pd.Series                      # 每日净值（起点 1.0）
    holdings_count: pd.Series           # 每个调仓段的持仓只数
    turnover: pd.Series                 # 每个调仓日的单边换手率
    cost: pd.Series                     # 每个调仓日的交易成本 / 调仓前组合净值
    rebalances: list = field(default_factory=list)
    params: dict = field(default_factory=dict)


def run_backtest(
    score_wide: pd.DataFrame,
    open_wide: pd.DataFrame,
    close_wide: pd.DataFrame,
    n_hold: int = 20,
    freq: str = "W",
    cost_bps: float = 10.0,
    start: str | None = None,
    end: str | None = None,
    eligible_wide: pd.DataFrame | None = None,
    buffer_mult: float = 1.0,
    cost_bps_wide: pd.DataFrame | None = None,
    target_weight_wide: pd.DataFrame | None = None,
) -> BacktestResult:
    """跑一次回测。三张 wide 表均为 date(index) × bond_code(columns)。

    buffer_mult>1 启用降换手缓冲带：持仓只要仍在 top (buffer_mult×N) 内就保留，
    跌出该更宽的带才换出，减少边际券来回换仓的成本。buffer_mult=1 即严格 top N。

    target_weight_wide 传入时按逐券目标权重交易。若单日权重和小于 1，剩余部分保留现金；
    若权重和大于 1，则归一化到 100% 仓位，避免误传参数造成杠杆。
    """
    calendar = close_wide.index
    if start:
        calendar = calendar[calendar >= pd.Timestamp(start)]
    if end:
        calendar = calendar[calendar <= pd.Timestamp(end)]
    calendar = pd.DatetimeIndex(sorted(calendar.unique()))

    close_ff = close_wide.reindex(calendar).ffill()          # 盯市价：停牌/退市沿用最后价
    prev_close_ff = close_ff.shift(1)                         # 执行日开盘前可知的上一有效收盘价
    raw_close = close_wide.reindex(calendar)                  # 原始收盘，判断退市用
    open_px = open_wide.reindex(calendar)
    score = score_wide.reindex(calendar)
    cost_rate = cost_bps / 1e4
    cost_rate_wide = None
    if cost_bps_wide is not None:
        cost_rate_wide = cost_bps_wide.reindex(index=calendar, columns=close_wide.columns) / 1e4
    target_weights = None
    if target_weight_wide is not None:
        target_weights = target_weight_wide.reindex(index=calendar, columns=close_wide.columns)

    # 每只券最后一个有真实收盘价的日期，用于退市判断
    last_valid = raw_close.apply(lambda c: c.last_valid_index())

    sig_days = [d for d in rebalance_dates(calendar, freq) if d in set(calendar)]
    exec_map = {}  # exec_day -> signal_day
    for sd in sig_days:
        ed = next_trading_day(calendar, sd)
        if ed is not None:
            exec_map[ed] = sd
    exec_days = sorted(exec_map)

    bonds = close_wide.columns
    shares = pd.Series(0.0, index=bonds)
    cash = 1.0

    nav_idx, nav_val = [], []
    hold_counts, turnovers, costs, rebs = {}, {}, {}, []

    exec_set = set(exec_days)
    pos_to_day = {d: i for i, d in enumerate(calendar)}

    # 分段：相邻调仓执行日之间份额不变，净值向量化计算
    seg_bounds = exec_days + [calendar[-1] + pd.Timedelta(days=1)]
    di = 0
    for d in calendar:
        if d in exec_set:
            sd = exec_map[d]
            cash, shares, n_sel, turn, cost_pct = _rebalance(
                d, sd, shares, cash, open_px, close_ff, prev_close_ff, raw_close,
                score, last_valid, n_hold, cost_rate, eligible_wide, calendar, pos_to_day,
                buffer_mult, cost_rate_wide, target_weights,
            )
            hold_counts[d] = n_sel
            turnovers[d] = turn
            costs[d] = cost_pct
            rebs.append(d)
        # 当日收盘净值
        px = close_ff.loc[d]
        nav = cash + float((shares * px).sum(skipna=True))
        nav_idx.append(d)
        nav_val.append(nav)

    nav = pd.Series(nav_val, index=pd.DatetimeIndex(nav_idx), name="nav")
    return BacktestResult(
        nav=nav,
        holdings_count=pd.Series(hold_counts).sort_index(),
        turnover=pd.Series(turnovers).sort_index(),
        cost=pd.Series(costs).sort_index(),
        rebalances=rebs,
        params={"n_hold": n_hold, "freq": freq, "cost_bps": cost_bps,
                "buffer_mult": buffer_mult,
                "dynamic_cost": cost_bps_wide is not None,
                "custom_weights": target_weight_wide is not None,
                "start": str(nav.index[0].date()), "end": str(nav.index[-1].date())},
    )


def _rebalance(d, sd, shares, cash, open_px, close_ff, prev_close_ff, raw_close, score,
               last_valid, n_hold, cost_rate, eligible_wide, calendar, pos_to_day,
               buffer_mult=1.0, cost_rate_wide=None, target_weight_wide=None):
    """在执行日 d 的开盘，把组合调成等权 top N（信号取自 sd 收盘）。"""
    o = open_px.loc[d]
    sc = score.loc[sd]
    pos_d = pos_to_day[d]

    # 退市清算：持有但已长期无新价的券，按最后收盘价折成现金
    held = shares[shares != 0].index
    for b in held:
        lv = last_valid.get(b)
        if lv is None or pos_to_day.get(lv, -1) < pos_d - STALE_DAYS:
            cash += float(shares[b] * close_ff.loc[d, b])
            shares[b] = 0.0

    # 候选：次日有开盘价、有双低分、价格为正，再叠加可选的静态过滤
    tradable = o[o.notna() & (o > 0)].index
    elig = sc[tradable]
    elig = elig[elig.notna()]
    if eligible_wide is not None:
        em = eligible_wide.loc[sd] if sd in eligible_wide.index else None
        if em is not None:
            ok = em.reindex(elig.index).fillna(False).astype(bool)
            elig = elig[ok]

    target_weights = None
    if target_weight_wide is not None and sd in target_weight_wide.index:
        tw = target_weight_wide.loc[sd].reindex(elig.index).fillna(0.0)
        tw = tw[tw > 0]
        target = list(map(str, tw.sort_values(ascending=False).index))
        if len(target):
            weight_sum = float(tw.sum())
            if weight_sum > 1.0:
                tw = tw / weight_sum
            target_weights = tw.to_dict()
    ranked = list(elig.sort_values().index)        # 双低分升序，最好的在前
    if target_weights is not None:
        pass
    elif buffer_mult <= 1.0:
        target = ranked[:n_hold]
    else:
        # 降换手：先保留仍在更宽缓冲带内的现有持仓，再用最优新券补齐到 N
        held_now = {b for b in shares[shares != 0].index if b in set(ranked)}
        band = set(ranked[:int(round(buffer_mult * n_hold))])
        retained = [b for b in ranked if b in held_now and b in band]
        target = retained[:n_hold]
        for b in ranked:
            if len(target) >= n_hold:
                break
            if b not in target:
                target.append(b)
    target = list(map(str, target))

    # 执行日开盘前组合市值：可交易持仓用开盘价，停牌持仓只能用上一有效收盘价。
    tradable_set = set(tradable)
    pre_trade_px = _pre_trade_prices(d, shares, open_px, prev_close_ff, close_ff)
    held_value = shares * pre_trade_px
    port_val = cash + float(held_value.sum(skipna=True))
    stuck = [b for b in shares[shares != 0].index if b not in tradable_set]
    stuck_val = float(held_value.reindex(stuck).sum(skipna=True)) if stuck else 0.0
    alloc_base = max(port_val - stuck_val, 0.0)
    if target and alloc_base > 0 and target_weights is None:
        tgt_each = alloc_base / len(target)
    else:
        tgt_each = 0.0

    traded_value = 0.0
    cost = 0.0
    union = set(map(str, target)) | {b for b in shares[shares != 0].index if b in tradable_set}
    for b in union:
        op = o.get(b)
        if op is None or not np.isfinite(op) or op <= 0:
            continue  # 停牌：无法成交，保持持有
        cur_val = shares[b] * op
        if target_weights is not None:
            weight_sum = sum(target_weights.values())
            scale = 1.0
            if port_val > 0 and weight_sum > 0:
                desired_total = port_val * weight_sum
                if desired_total > alloc_base:
                    scale = alloc_base / desired_total if desired_total > 0 else 0.0
            tgt_val = port_val * float(target_weights.get(str(b), 0.0)) * scale
        else:
            tgt_val = tgt_each if b in set(map(str, target)) else 0.0
        trade = tgt_val - cur_val
        traded_value += abs(trade)
        rate = cost_rate
        if cost_rate_wide is not None:
            dyn = cost_rate_wide.loc[d].get(b)
            if dyn is not None and np.isfinite(dyn):
                rate = float(dyn)
        cost += abs(trade) * rate
        cash -= trade
        shares[b] = tgt_val / op

    cash -= cost
    turn = traded_value / port_val if port_val > 0 else 0.0
    cost_pct = cost / port_val if port_val > 0 else 0.0
    return cash, shares, len(target), turn, cost_pct


def _pre_trade_prices(d, shares, open_px, prev_close_ff, close_ff) -> pd.Series:
    """执行日开盘前可知估值价。可交易用开盘价，停牌/无开盘价用上一有效收盘价。"""
    o = open_px.loc[d]
    prev = prev_close_ff.loc[d]
    fallback = close_ff.loc[d]
    px = prev.where(prev.notna(), fallback)
    tradable_open = o.where(o.notna() & np.isfinite(o) & (o > 0))
    px = px.where(tradable_open.isna(), tradable_open)
    return px.reindex(shares.index)
