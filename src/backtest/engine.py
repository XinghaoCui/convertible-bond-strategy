"""无泄漏回测引擎（份额法）。

纪律：
    信号在调仓日 t 收盘产生（按双低分升序选 top N），成交在下一交易日 t+1 开盘，
    之后每日按收盘盯市。任何 t 日决策只用 ≤t 的数据，杜绝未来函数。

实现：
    维护现金 + 每只券的份额。调仓日在开盘把组合调成等权 top N，按成交额计交易成本。
    调仓之间份额不变（买入持有，权重自然漂移），每日收盘算净值。
    停牌（当日无价）则保持持有不动；长期缺价默认冻结份额并沿用最后有效收盘盯市，
    只有显式公司行为现金事件或主动研究压力情景才移除份额。

真实成交模型（传入 rules 时启用，默认 None 时行为与历史基线完全一致）：
    - 交易费用按 CBTradingRules 分项计（佣金/经手费/监管费；可转债免印花税）。
    - 滑点：买入价上抬、卖出价下压 slippage_bps，作为真实现金漏损反映到净值。
    - 成交量约束：传入 volume_wide 且配 volume_cap_pct 时，单券单日成交张数受限，
      超出部分按部分成交处理，未成交原因记入 exec_log。
    - 最小交易单位：传入 initial_capital 时按 min_lot（10 张/手）取整，不出现非法零碎数量。
    - 停牌 / 涨跌停：当日无开盘价（停牌）或开盘触及涨跌停时，该券当日不可成交，记 exec_log。
    交易规则全部来自 src/backtest/trading_rules.py，不在本文件硬编码永久规则。

已知简化（详见 docs/engine_realism.md）：
    - 只有日线，无分钟/tick/盘口，撮合按 t+1 开盘价 + 滑点近似，不做盘口队列。
    - 长期缺价不等于已收到现金：默认冻结持仓并按最后有效收盘盯市，只有显式
      公司行为现金事件或主动开启的困境回收压力情景才移除份额。
    - 强赎/回售/转股套利的按公告日时间线、T+0 日内多次回转：当前数据不支持，
      统一入口 runner.assert_supported 会显式报错，不静默用简化假设。
"""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from src.backtest.calendar import next_trading_day, rebalance_dates
from src.backtest.trading_rules import CBTradingRules

STALE_DAYS = 10  # 持仓连续缺价超过该阈值时触发所选长期缺价政策


@dataclass
class BacktestResult:
    nav: pd.Series                      # 每日净值（起点 1.0）
    holdings_count: pd.Series           # 成交后实际非零持仓只数
    target_count: pd.Series             # 当次调仓目标名单只数
    turnover: pd.Series                 # 每个调仓日的换手率（买+卖合计口径：全换仓一次≈2.0）
    cost: pd.Series                     # 每个调仓日的交易成本 / 调仓前组合净值
    rebalances: list = field(default_factory=list)
    params: dict = field(default_factory=dict)
    # ---- 真实成交模型产物（传 rules 时填充，否则为空，不影响 nav 口径）----
    trades: list = field(default_factory=list)       # 成交流水：date/bond/side/shares/price/fee/slippage
    cash_ledger: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))  # 每个执行日收盘现金
    exec_log: list = field(default_factory=list)     # 未成交/部分成交原因（停牌/涨跌停/容量）
    risk_log: list = field(default_factory=list)     # 强赎临近、持有到最后交易日等风险告警
    fees: pd.Series = field(default_factory=lambda: pd.Series(dtype=float))  # 每个执行日费用（含滑点）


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
    target_weight_builder: Callable[[pd.Timestamp, pd.Series], pd.Series] | None = None,
    rules: CBTradingRules | None = None,
    volume_wide: pd.DataFrame | None = None,
    limit_up_wide: pd.DataFrame | None = None,
    limit_down_wide: pd.DataFrame | None = None,
    initial_capital: float | None = None,
    last_trade_date: dict | pd.Series | None = None,
    stop_loss_pct: float | None = None,
    freeze_targets: bool = False,
    retry_unfilled_days: int = 0,
    terminal_value_policy: str = "freeze",
    terminal_evidence_mode: str = "degrade",
    distress_terminal_threshold: float = 90.0,
    distress_recovery_pct: float = 0.0,
    corporate_actions: pd.DataFrame | None = None,
    account_dependent_recovery: pd.DataFrame | None = None,
    terminal_account_capital_cny: float | None = None,
) -> BacktestResult:
    """跑一次回测。三张 wide 表均为 date(index) × bond_code(columns)。

    buffer_mult>1 启用降换手缓冲带：持仓只要仍在 top (buffer_mult×N) 内就保留，
    跌出该更宽的带才换出，减少边际券来回换仓的成本。buffer_mult=1 即严格 top N。

    target_weight_wide 传入时按逐券目标权重交易。若单日权重和小于 1，剩余部分保留现金；
    若权重和大于 1，则归一化到 100% 仓位，避免误传参数造成杠杆。
    调仓日权重行的语义：整行 NaN（或行缺失）＝当日无指令，保持现有持仓不交易；
    显式全 0 行＝清仓指令，卖出到现金。权重模式下绝不回退到按 score 选 top-N。

    rules（CBTradingRules）传入时启用真实成交模型：分项费用、滑点、最小交易单位、
    成交量约束、停牌/涨跌停不可成交。不传时退化为历史基线口径（cost_bps / cost_bps_wide），
    保证既有脚本结果不变。volume_wide 为日成交量（张），limit_up/down_wide 为当日涨跌停价，
    initial_capital 为初始资金（启用 min_lot 与成交量约束所必需）。

    stop_loss_pct 传入时启用单券收盘追踪止损：持仓后的最高有效收盘价回撤达到阈值，
    在下一交易日开盘卖出并留现金，直到下一次正常调仓再允许买回。止损信号只用已收盘数据，
    不做盘中触发，也不假装能在停牌或跌停时成交。

    freeze_targets=True 用于现实执行实验：信号日的 target_weight_wide 名单原样冻结，
    执行日缺开盘价的目标券不临时换入候补；配合 retry_unfilled_days 可把停牌、涨跌停
    和容量不足的未成交目标顺延重试。该模式应传显式 target_weight_wide。

    target_weight_builder 用于缓冲带必须读取“上一期实际持仓”的组合。引擎在每个信号日
    收盘后把真实 shares 传给回调并冻结返回权重，下一交易日才执行。它与
    target_weight_wide 二选一；整手、现金、停牌、涨跌停或容量造成的未成交都会自然反馈
    到下一期，不再把理想目标误当成真实持仓。

    terminal_value_policy="freeze"（默认）时，长期缺价券继续占用资本并按最后有效收盘盯市。
    "stale_mark_to_cash" 是研究敏感性代理：连续缺价超过阈值后，按当时已知的上一收盘
    转成现金并永久禁买；它没有读取未来是否复牌，但不代表现实中能按旧价成交，只能用于
    因子/组合横向对比，不能称为可执行账户。
    terminal_value_policy="distress_zero" 时，长期无新价且执行日开盘前已知的最后价格低于
    distress_terminal_threshold，才按 distress_recovery_pct 回收并移除份额；这是公司
    行为时间线不完整时的保守压力情景，不是对真实清偿率的断言。
    terminal_evidence_mode="degrade" 时，缺少公司行为历史、长期缺价、越过最后交易日仍
    持有或正式退出未完成都会写入 params["terminal_evidence_issues"]，但保留份额继续盯市。
    "strict" 则要求传入公司行为历史，且上述证据缺口会令回测显式失败；严格模式禁止配合
    stale_mark_to_cash/distress_zero 这类研究代理。
    corporate_actions 传入时启用历史公司行为审计口径：正式赎回/到期兑付公告从 known_at
    之后的第一个交易日开始强制退出，未成交每日重试，并从该日起永久禁止重新买入。
    只有显式 effective_date + cash_per_bond 的现金结算事件才按现金入账；有 known_at 时，
    还必须等公告后的下一交易日与生效日两者较晚者，标题级事件不猜金额、不回填历史现金。

    account_dependent_recovery 只处理按债权人总债权分档的重整券，必须同时传入明确的
    terminal_account_capital_cny。引擎把当时持仓份额换算为该模拟账户的实际张数与完整债权；
    只有完整债权不超过官方全现金档时才结算。超过门槛意味着股票或信托回收需要估值，严格
    模式会继续阻断，不把小额档金额错误外推给全部持仓。
    """
    if target_weight_wide is not None and target_weight_builder is not None:
        raise ValueError("target_weight_wide 与 target_weight_builder 只能传一个")
    if freeze_targets and target_weight_wide is None and target_weight_builder is None:
        raise ValueError("freeze_targets=True 必须传目标权重表或构造器，避免执行日重新选券")
    if retry_unfilled_days < 0:
        raise ValueError("retry_unfilled_days 不能为负")
    if terminal_value_policy == "last_close":
        terminal_value_policy = "freeze"
    if terminal_value_policy not in {
        "freeze", "stale_mark_to_cash", "distress_zero",
    }:
        raise ValueError(f"未知 terminal_value_policy：{terminal_value_policy}")
    if terminal_evidence_mode not in {"degrade", "strict"}:
        raise ValueError(f"未知 terminal_evidence_mode：{terminal_evidence_mode}")
    if terminal_account_capital_cny is not None:
        terminal_account_capital_cny = float(terminal_account_capital_cny)
        if not np.isfinite(terminal_account_capital_cny) or terminal_account_capital_cny <= 0:
            raise ValueError("terminal_account_capital_cny 必须是正的有限金额")
    if terminal_evidence_mode == "strict":
        if corporate_actions is None:
            raise RuntimeError("严格终值证据模式要求显式传入完整公司行为历史")
        if terminal_value_policy != "freeze":
            raise ValueError("严格终值证据模式禁止使用研究代理终值政策")
    calendar = close_wide.index
    if start:
        calendar = calendar[calendar >= pd.Timestamp(start)]
    if end:
        calendar = calendar[calendar <= pd.Timestamp(end)]
    calendar = pd.DatetimeIndex(sorted(calendar.unique()))

    ltd = _normalize_last_trade_date(last_trade_date)
    raw_close = close_wide.reindex(calendar).copy()
    open_px = open_wide.reindex(calendar).copy()
    # last_trade_date 是“最后可在市场成交的日期”，不是提醒标签。其后的行情即使
    # 源表里残留也不能用于成交或更新盯市，否则会把摘牌后的脏数据当作退出价格。
    column_by_code = {str(column): column for column in close_wide.columns}
    for code, last_day in ltd.items():
        column = column_by_code.get(str(code))
        if column is None:
            continue
        after_last_trade = calendar > pd.Timestamp(last_day).normalize()
        raw_close.loc[after_last_trade, column] = np.nan
        open_px.loc[after_last_trade, column] = np.nan
    close_ff = raw_close.ffill()                              # 停牌/终止仅沿用旧价盯市
    prev_close_ff = close_ff.shift(1)                         # 执行日开盘前可知的上一有效收盘价
    score = score_wide.reindex(calendar)
    cost_rate = cost_bps / 1e4
    cost_rate_wide = None
    if cost_bps_wide is not None:
        cost_rate_wide = cost_bps_wide.reindex(index=calendar, columns=close_wide.columns) / 1e4
    target_weights = None
    if target_weight_wide is not None:
        target_weights = target_weight_wide.reindex(index=calendar, columns=close_wide.columns)
    elif target_weight_builder is not None:
        target_weights = pd.DataFrame(
            np.nan, index=calendar, columns=close_wide.columns, dtype=float,
        )

    # 真实成交模型的可选输入，统一对齐到回测坐标
    vol_w = volume_wide.reindex(index=calendar, columns=close_wide.columns) if volume_wide is not None else None
    lim_up_w = limit_up_wide.reindex(index=calendar, columns=close_wide.columns) if limit_up_wide is not None else None
    lim_dn_w = limit_down_wide.reindex(index=calendar, columns=close_wide.columns) if limit_down_wide is not None else None
    sig_days = [d for d in rebalance_dates(calendar, freq) if d in set(calendar)]
    exec_map = {}  # exec_day -> signal_day
    for sd in sig_days:
        ed = next_trading_day(calendar, sd)
        if ed is not None:
            exec_map[ed] = sd
    exec_days = sorted(exec_map)
    regular_exec_days = set(exec_days)
    retry_counts: dict[pd.Timestamp, int] = {}
    retry_only_map: dict[pd.Timestamp, set[str]] = {}

    bonds = close_wide.columns
    shares = pd.Series(0.0, index=bonds)
    # 截至当前执行时点已经观察到的最后行情位置。逐日更新，绝不预先读取整段样本
    # 的 last_valid_index，否则会通过“未来是否复牌”改变今天的清算决定。
    last_seen_pos = pd.Series(-1, index=bonds, dtype=int)
    stale_logged: set[str] = set()
    terminal_blocked: set[str] = set()
    cash = 1.0
    if stop_loss_pct is not None:
        stop_loss_pct = float(stop_loss_pct)
        if stop_loss_pct <= 0:
            stop_loss_pct = None
    stop_peaks = pd.Series(np.nan, index=bonds, dtype=float)
    stop_pending: dict[pd.Timestamp, set[str]] = {}

    nav_idx, nav_val = [], []
    hold_counts, target_counts, turnovers, costs, rebs = {}, {}, {}, {}, []
    trades, exec_log, risk_log = [], [], []
    cash_ledger, fee_ledger = {}, {}

    pos_to_day = {d: i for i, d in enumerate(calendar)}
    corporate_state = _prepare_corporate_actions(
        corporate_actions,
        calendar,
        account_dependent_recovery=account_dependent_recovery,
        terminal_account_capital_cny=terminal_account_capital_cny,
    )
    if terminal_evidence_mode == "strict" and corporate_state["evidence_issues"]:
        detail = ", ".join(corporate_state["evidence_issues"])
        raise RuntimeError(f"公司行为现金证据缺少逐时点可得时间：{detail}")
    corporate_pending: dict[pd.Timestamp, set[str]] = {}
    for code, start_day in corporate_state["exit_start"].items():
        corporate_pending.setdefault(start_day, set()).add(code)
    applied_corporate_cash: set[str] = set()
    applied_account_recovery: set[str] = set()
    account_recovery_failures: dict[str, str] = {}
    account_recovery_audit: list[dict] = []

    for d in calendar:
        stop_exclude = stop_pending.pop(d, set()) if stop_loss_pct is not None else set()
        corporate_exclude = corporate_pending.pop(d, set())
        cash, shares, account_applied = _apply_account_dependent_recovery_events(
            d,
            shares,
            cash,
            corporate_state["account_recovery_events"],
            terminal_account_capital_cny,
            applied_account_recovery,
            account_recovery_failures,
            account_recovery_audit,
            risk_log,
        )
        cash, shares, cash_applied = _apply_corporate_cash_events(
            d, shares, cash, corporate_state["cash_events"], applied_corporate_cash,
            risk_log,
        )
        if cash_applied or account_applied:
            cash_ledger[d] = cash
            fee_ledger[d] = 0.0
            rebs.append(d)
        corporate_blocked = {
            code for code, start_day in corporate_state["exit_start"].items()
            if d >= start_day
        }
        if d in exec_map:
            sd = exec_map[d]
            retry_only = retry_only_map.pop(d, None)
            log_start = len(exec_log)
            ctx = _ExecContext(
                rules=rules, vol_w=vol_w, lim_up_w=lim_up_w, lim_dn_w=lim_dn_w,
                initial_capital=initial_capital, last_trade_date=ltd,
                trades=trades, exec_log=exec_log, risk_log=risk_log,
            )
            cash, shares, n_actual, n_target, turn, cost_pct, fee_abs = _rebalance(
                d, sd, shares, cash, open_px, close_ff, prev_close_ff, raw_close,
                score, last_seen_pos, n_hold, cost_rate, eligible_wide, calendar, pos_to_day,
                buffer_mult, cost_rate_wide, target_weights, ctx,
                stop_exclude=stop_exclude,
                retry_only=retry_only,
                freeze_targets=freeze_targets,
                stale_logged=stale_logged,
                terminal_blocked=terminal_blocked,
                terminal_value_policy=terminal_value_policy,
                distress_terminal_threshold=distress_terminal_threshold,
                distress_recovery_pct=distress_recovery_pct,
                corporate_exclude=corporate_exclude,
                corporate_blocked=corporate_blocked,
            )
            hold_counts[d] = n_actual
            target_counts[d] = n_target
            turnovers[d] = turn
            costs[d] = cost_pct
            cash_ledger[d] = cash
            fee_ledger[d] = fee_abs
            rebs.append(d)
            unresolved = {b for b in stop_exclude if b in shares.index and shares[b] != 0.0}
            _reschedule_stops(d, unresolved, calendar, stop_pending)
            unresolved_corporate = {
                b for b in corporate_exclude if b in shares.index and shares[b] != 0.0
            }
            _reschedule_corporate_exits(d, unresolved_corporate, calendar, corporate_pending)
            if freeze_targets and retry_unfilled_days:
                retryable = {
                    "suspended", "price_limit", "volume_cap_partial_fill",
                    "volume_unavailable", "cash_constraint_partial_fill",
                }
                retry_bonds = {
                    str(e["bond"]) for e in exec_log[log_start:]
                    if e.get("reason") in retryable and e.get("bond") is not None
                }
                used = retry_counts.get(sd, 0)
                nd = next_trading_day(calendar, d)
                if retry_bonds and used < retry_unfilled_days and nd is not None:
                    # 新一轮正式调仓优先，旧指令不跨过新的信号覆盖。
                    if nd not in regular_exec_days:
                        exec_map[nd] = sd
                        retry_only_map[nd] = retry_bonds
                        retry_counts[sd] = used + 1
                        risk_log.append({
                            "date": str(d.date()), "event": "rebalance_retry_scheduled",
                            "signal_date": str(sd.date()), "execute_date": str(nd.date()),
                            "attempt": used + 1,
                            "bonds": sorted(retry_bonds),
                        })
        elif stop_exclude or corporate_exclude:
            ctx = _ExecContext(
                rules=rules, vol_w=vol_w, lim_up_w=lim_up_w, lim_dn_w=lim_dn_w,
                initial_capital=initial_capital, last_trade_date=ltd,
                trades=trades, exec_log=exec_log, risk_log=risk_log,
            )
            total_turn = total_cost_pct = total_fee_abs = 0.0
            changed = False
            if corporate_exclude:
                cash, shares, sold, unresolved, turn, cost_pct, fee_abs = _liquidate_corporate_exits(
                    d, corporate_exclude, shares, cash, open_px, close_ff, prev_close_ff,
                    cost_rate, cost_rate_wide, ctx,
                )
                total_turn += turn
                total_cost_pct += cost_pct
                total_fee_abs += fee_abs
                changed = changed or bool(sold or unresolved)
                _reschedule_corporate_exits(d, unresolved, calendar, corporate_pending)
            stop_only = set(map(str, stop_exclude)) - set(map(str, corporate_exclude))
            if stop_only:
                cash, shares, sold, unresolved, turn, cost_pct, fee_abs = _liquidate_stops(
                    d, stop_only, shares, cash, open_px, close_ff, prev_close_ff,
                    cost_rate, cost_rate_wide, ctx,
                )
                total_turn += turn
                total_cost_pct += cost_pct
                total_fee_abs += fee_abs
                changed = changed or bool(sold or unresolved)
                _reschedule_stops(d, unresolved, calendar, stop_pending)
            if changed:
                hold_counts[d] = int((shares != 0).sum())
                turnovers[d] = total_turn
                costs[d] = total_cost_pct
                cash_ledger[d] = cash
                fee_ledger[d] = total_fee_abs
                rebs.append(d)
        # 当日收盘净值
        px = close_ff.loc[d]
        nav = cash + float((shares * px).sum(skipna=True))
        nav_idx.append(d)
        nav_val.append(nav)
        if stop_loss_pct is not None:
            stop_peaks = _update_stop_loss_state(
                d, shares, stop_peaks, open_px, raw_close, close_ff, calendar,
                stop_loss_pct, stop_pending, risk_log,
            )
        observed_close = raw_close.loc[d].notna()
        if bool(observed_close.any()):
            last_seen_pos.loc[observed_close] = pos_to_day[d]
            stale_logged.difference_update(map(str, observed_close[observed_close].index))
        if target_weight_builder is not None and d in sig_days:
            built = target_weight_builder(pd.Timestamp(d), shares.copy())
            if not isinstance(built, pd.Series):
                built = pd.Series(built, dtype=float)
            row = pd.to_numeric(
                built.reindex(close_wide.columns), errors="coerce",
            ).fillna(0.0)
            if (row < 0).any() or not np.isfinite(row.to_numpy()).all():
                raise ValueError(f"{d.date()} target_weight_builder 返回负值或非有限权重")
            target_weights.loc[d] = row

    terminal_issues = list(corporate_state["evidence_issues"])
    terminal_issues.extend(account_recovery_failures.values())
    if corporate_actions is None:
        terminal_issues.append("corporate_actions_not_supplied")
    if terminal_value_policy != "freeze":
        terminal_issues.append(f"research_terminal_proxy:{terminal_value_policy}")

    unresolved_terminal: dict[str, list[str]] = {}
    end_day = pd.Timestamp(calendar[-1])
    end_pos = len(calendar) - 1
    for bond in shares[shares.abs() > 1e-12].index:
        code = str(bond)
        reasons: list[str] = []
        exit_start = corporate_state["exit_start"].get(code)
        if exit_start is not None and end_day >= exit_start:
            reasons.append("formal_exit_unresolved")
        last_trade = ltd.get(code)
        if last_trade is not None and end_day > last_trade:
            reasons.append("past_last_trade_date_without_cash_evidence")
        seen_pos = int(last_seen_pos.get(bond, -1))
        if seen_pos < 0:
            reasons.append("held_without_observed_close")
        elif seen_pos < end_pos - STALE_DAYS:
            reasons.append("long_missing_without_cash_evidence")
        if reasons:
            unresolved_terminal[code] = sorted(set(reasons))
            risk_log.append({
                "date": str(end_day.date()),
                "bond": code,
                "event": "terminal_evidence_missing",
                "reasons": unresolved_terminal[code],
                "note": "未制造退出价；持仓仍保留在组合中",
            })
            terminal_issues.extend(
                f"{code}:{reason}" for reason in unresolved_terminal[code]
            )
    terminal_issues = sorted(set(terminal_issues))
    if terminal_evidence_mode == "strict" and terminal_issues:
        raise RuntimeError(
            "终值证据闸门未通过，拒绝输出历史净值："
            + ", ".join(terminal_issues)
        )

    nav = pd.Series(nav_val, index=pd.DatetimeIndex(nav_idx), name="nav")
    return BacktestResult(
        nav=nav,
        holdings_count=pd.Series(hold_counts).sort_index(),
        target_count=pd.Series(target_counts).sort_index(),
        turnover=pd.Series(turnovers).sort_index(),
        cost=pd.Series(costs).sort_index(),
        rebalances=rebs,
        params={"n_hold": n_hold, "freq": freq, "cost_bps": cost_bps,
                "buffer_mult": buffer_mult,
                "dynamic_cost": cost_bps_wide is not None,
                "custom_weights": (
                    target_weight_wide is not None or target_weight_builder is not None
                ),
                "dynamic_weight_builder": target_weight_builder is not None,
                "stop_loss_pct": stop_loss_pct,
                "freeze_targets": freeze_targets,
                "retry_unfilled_days": retry_unfilled_days,
                "terminal_value_policy": terminal_value_policy,
                "terminal_evidence_mode": terminal_evidence_mode,
                "terminal_evidence_status": (
                    "verified_for_supplied_data" if not terminal_issues else "degraded"
                ),
                "terminal_evidence_issues": terminal_issues,
                "unresolved_terminal_positions": unresolved_terminal,
                "terminal_data_supplied": corporate_actions is not None,
                "distress_terminal_threshold": distress_terminal_threshold,
                "distress_recovery_pct": distress_recovery_pct,
                "corporate_actions": corporate_actions is not None,
                "corporate_action_exits": len(corporate_state["exit_start"]),
                "corporate_cash_events": len(corporate_state["cash_events"]),
                "corporate_cash_events_applied": len(applied_corporate_cash),
                "account_dependent_recovery_events": len(
                    corporate_state["account_recovery_events"]
                ),
                "account_dependent_recovery_events_applied": len(
                    applied_account_recovery
                ),
                "account_dependent_recovery_failures": dict(
                    account_recovery_failures
                ),
                "account_dependent_recovery_audit": account_recovery_audit,
                "terminal_account_capital_cny": terminal_account_capital_cny,
                "realistic_rules": rules is not None,
                "volume_cap": rules.volume_cap_pct if rules is not None else None,
                "initial_capital": initial_capital,
                "start": str(nav.index[0].date()), "end": str(nav.index[-1].date())},
        trades=trades,
        cash_ledger=pd.Series(cash_ledger).sort_index(),
        exec_log=exec_log,
        risk_log=risk_log,
        fees=pd.Series(fee_ledger).sort_index(),
    )


@dataclass
class _ExecContext:
    """真实成交模型的逐次调仓上下文，集中传递可选输入与日志容器。"""
    rules: CBTradingRules | None
    vol_w: pd.DataFrame | None
    lim_up_w: pd.DataFrame | None
    lim_dn_w: pd.DataFrame | None
    initial_capital: float | None
    last_trade_date: dict
    trades: list
    exec_log: list
    risk_log: list


def _normalize_last_trade_date(ltd) -> dict:
    if ltd is None:
        return {}
    if isinstance(ltd, pd.Series):
        return {str(k): pd.Timestamp(v) for k, v in ltd.dropna().items()}
    return {str(k): pd.Timestamp(v) for k, v in ltd.items() if v is not None}


def _first_trading_day_after(calendar: pd.DatetimeIndex, day) -> pd.Timestamp | None:
    known = pd.Timestamp(day).normalize()
    later = calendar[calendar > known]
    return pd.Timestamp(later[0]) if len(later) else None


def _first_trading_day_on_or_after(calendar: pd.DatetimeIndex, day) -> pd.Timestamp | None:
    known = pd.Timestamp(day).normalize()
    later = calendar[calendar >= known]
    return pd.Timestamp(later[0]) if len(later) else None


def _prepare_corporate_actions(
    actions: pd.DataFrame | None,
    calendar: pd.DatetimeIndex,
    *,
    account_dependent_recovery: pd.DataFrame | None = None,
    terminal_account_capital_cny: float | None = None,
) -> dict:
    """Normalize optional point-in-time corporate actions for the engine."""
    state = {
        "exit_start": {},
        "cash_events": [],
        "account_recovery_events": [],
        "evidence_issues": [],
    }
    from src.data.corporate_actions import FORMAL_EXIT_TYPES, executable_actions

    raw = (
        actions.copy().fillna("")
        if isinstance(actions, pd.DataFrame) and not actions.empty
        else pd.DataFrame()
    )

    strict = executable_actions(raw) if not raw.empty else pd.DataFrame()
    for _, event in strict.iterrows():
        code = str(event.get("bond_code", "")).zfill(6)
        known_at = pd.to_datetime(event.get("known_at"), errors="coerce")
        if not code or pd.isna(known_at):
            continue
        start_day = _first_trading_day_after(calendar, known_at)
        if start_day is None:
            continue
        old = state["exit_start"].get(code)
        if old is None or start_day < old:
            state["exit_start"][code] = start_day

    if not raw.empty and "cash_per_bond" in raw and "effective_date" in raw:
        for _, event in raw.iterrows():
            code = str(event.get("bond_code", "")).zfill(6)
            event_id = str(event.get("event_id", "")).strip()
            action = str(event.get("action", "")).upper()
            event_type = str(event.get("event_type", "")).upper()
            cash = pd.to_numeric(event.get("cash_per_bond"), errors="coerce")
            effective = pd.to_datetime(event.get("effective_date"), errors="coerce")
            known_at = pd.to_datetime(event.get("known_at"), errors="coerce")
            active = str(event.get("status", "ACTIVE")).upper() in {"", "ACTIVE", "CONFIRMED"}
            if (
                action != "CASH_SETTLE" or event_type not in FORMAL_EXIT_TYPES
                or not event_id or not code.isdigit() or len(code) != 6
                or pd.isna(cash) or cash < 0 or pd.isna(effective) or not active
            ):
                continue
            effective_day = _first_trading_day_on_or_after(calendar, effective)
            if pd.isna(known_at):
                # 兼容旧研究数据，但明确降级：缺公告可得时间时只能把生效日当作
                # 最早可用日。strict 模式会据此拒绝整个回测。
                settlement_day = effective_day
                state["evidence_issues"].append(
                    f"{code}:{event_id}:cash_event_missing_known_at"
                )
            else:
                known_day = _first_trading_day_after(calendar, known_at)
                candidates = [day for day in (effective_day, known_day) if day is not None]
                settlement_day = max(candidates) if len(candidates) == 2 else None
            if settlement_day is not None:
                old = state["exit_start"].get(code)
                if old is None or settlement_day < old:
                    state["exit_start"][code] = settlement_day
            state["cash_events"].append({
                "event_id": event_id,
                "bond_code": code,
                "effective_date": pd.Timestamp(effective).normalize(),
                "settlement_day": settlement_day,
                "cash_per_bond": float(cash),
                "event_type": event_type,
            })

    recovery = pd.DataFrame()
    if isinstance(account_dependent_recovery, pd.DataFrame) and not account_dependent_recovery.empty:
        from src.data.build_terminal_account_dependent_recovery import (
            OUTPUT_COLUMNS,
            validate_output,
        )

        try:
            recovery = validate_output(
                account_dependent_recovery.reindex(columns=OUTPUT_COLUMNS)
            )
        except ValueError as exc:
            state["evidence_issues"].append(
                f"account_dependent_recovery_invalid:{exc}"
            )
            recovery = pd.DataFrame(columns=OUTPUT_COLUMNS)
        if terminal_account_capital_cny is None:
            state["evidence_issues"].append(
                "account_dependent_recovery_missing_terminal_account_capital"
            )
        for _, event in recovery.iterrows():
            code = str(event.get("bond_code", "")).zfill(6)
            event_id = str(event.get("evidence_id", "")).strip()
            known_at = pd.to_datetime(event.get("known_at"), errors="coerce")
            payment_date = pd.to_datetime(
                event.get("cash_payment_date"), errors="coerce"
            )
            claim_per_bond = pd.to_numeric(
                event.get("small_claim_cash_per_bond"), errors="coerce"
            )
            threshold = pd.to_numeric(
                event.get("cash_threshold_cny"), errors="coerce"
            )
            if (
                not event_id
                or not code.isdigit()
                or len(code) != 6
                or pd.isna(known_at)
                or pd.isna(payment_date)
                or pd.isna(claim_per_bond)
                or float(claim_per_bond) <= 0
                or pd.isna(threshold)
                or float(threshold) <= 0
            ):
                state["evidence_issues"].append(
                    f"{code}:{event_id}:account_recovery_terms_invalid"
                )
                continue
            known_day = _first_trading_day_after(calendar, known_at)
            payment_day = _first_trading_day_on_or_after(calendar, payment_date)
            if known_day is not None:
                old = state["exit_start"].get(code)
                if old is None or known_day < old:
                    state["exit_start"][code] = known_day
            settlement_day = (
                max(known_day, payment_day)
                if known_day is not None and payment_day is not None
                else None
            )
            if settlement_day is None:
                continue
            state["account_recovery_events"].append({
                "event_id": event_id,
                "bond_code": code,
                "known_at": pd.Timestamp(known_at).normalize(),
                "settlement_day": settlement_day,
                "claim_per_bond_cny": float(claim_per_bond),
                "cash_threshold_cny": float(threshold),
                "aggregation_scope": str(event.get("aggregation_scope", "")),
            })

    ordinary_cash_codes = {
        event["bond_code"] for event in state["cash_events"]
    }
    account_codes = {
        event["bond_code"] for event in state["account_recovery_events"]
    }
    for code in sorted(ordinary_cash_codes & account_codes):
        state["evidence_issues"].append(
            f"{code}:cash_event_overlaps_account_dependent_recovery"
        )
    state["cash_events"].sort(
        key=lambda x: (
            x["settlement_day"] if x["settlement_day"] is not None
            else pd.Timestamp.max,
            x["event_id"],
        )
    )
    state["account_recovery_events"].sort(
        key=lambda x: (x["settlement_day"], x["event_id"])
    )
    return state


def _apply_corporate_cash_events(d, shares, cash, cash_events, applied: set[str],
                                 risk_log: list):
    applied_count = 0
    for event in cash_events:
        event_id = event["event_id"]
        settlement_day = event.get("settlement_day")
        if event_id in applied or settlement_day is None or d < settlement_day:
            continue
        applied.add(event_id)
        code = event["bond_code"]
        held = float(shares.get(code, 0.0)) if code in shares.index else 0.0
        if held != 0.0:
            cash += held * float(event["cash_per_bond"])
            shares[code] = 0.0
            risk_log.append({
                "date": str(d.date()), "bond": code,
                "event": "corporate_action_cash_settled",
                "event_id": event_id,
                "cash_per_bond": float(event["cash_per_bond"]),
                "event_type": event.get("event_type", ""),
            })
        else:
            risk_log.append({
                "date": str(d.date()), "bond": code,
                "event": "corporate_action_cash_no_position",
                "event_id": event_id,
            })
        applied_count += 1
    return cash, shares, applied_count


def _apply_account_dependent_recovery_events(
    d,
    shares,
    cash,
    events,
    account_capital_cny,
    applied: set[str],
    failures: dict[str, str],
    audit: list[dict],
    risk_log: list,
):
    """Settle only creditor claims proven to fit wholly inside the cash tier."""
    applied_count = 0
    if account_capital_cny is None:
        return cash, shares, applied_count
    capital = float(account_capital_cny)
    for event in events:
        event_id = event["event_id"]
        settlement_day = event["settlement_day"]
        if (
            event_id in applied
            or event_id in failures
            or d < settlement_day
        ):
            continue
        code = event["bond_code"]
        held = float(shares.get(code, 0.0)) if code in shares.index else 0.0
        if held < -1e-12:
            reason = f"{code}:account_recovery_negative_position"
            failures[event_id] = reason
            risk_log.append({
                "date": str(d.date()),
                "bond": code,
                "event": "account_dependent_recovery_blocked",
                "event_id": event_id,
                "reason": reason,
            })
            continue
        actual_bonds = max(0.0, held) * capital
        claim_per_bond = float(event["claim_per_bond_cny"])
        total_claim = actual_bonds * claim_per_bond
        threshold = float(event["cash_threshold_cny"])
        if total_claim > threshold + 0.01:
            reason = (
                f"{code}:account_cash_tier_exceeded:"
                f"claim={total_claim:.2f}>threshold={threshold:.2f}"
            )
            failures[event_id] = reason
            risk_log.append({
                "date": str(d.date()),
                "bond": code,
                "event": "account_dependent_recovery_blocked",
                "event_id": event_id,
                "actual_bonds": actual_bonds,
                "total_claim_cny": total_claim,
                "cash_threshold_cny": threshold,
                "reason": "NONCASH_RECOVERY_VALUATION_REQUIRED",
            })
            continue
        applied.add(event_id)
        if held <= 1e-12:
            risk_log.append({
                "date": str(d.date()),
                "bond": code,
                "event": "account_dependent_recovery_no_position",
                "event_id": event_id,
            })
            applied_count += 1
            continue
        cash_received_cny = total_claim
        cash += cash_received_cny / capital
        shares[code] = 0.0
        row = {
            "date": str(d.date()),
            "bond": code,
            "event": "account_dependent_cash_tier_settled",
            "event_id": event_id,
            "account_capital_cny": capital,
            "actual_bonds": actual_bonds,
            "claim_per_bond_cny": claim_per_bond,
            "total_claim_cny": total_claim,
            "cash_threshold_cny": threshold,
            "cash_received_cny": cash_received_cny,
            "aggregation_scope": event.get("aggregation_scope", ""),
        }
        audit.append(dict(row))
        risk_log.append(row)
        applied_count += 1
    return cash, shares, applied_count


def _rebalance(d, sd, shares, cash, open_px, close_ff, prev_close_ff, raw_close, score,
               last_seen_pos, n_hold, cost_rate, eligible_wide, calendar, pos_to_day,
               buffer_mult=1.0, cost_rate_wide=None, target_weight_wide=None,
               ctx: _ExecContext | None = None, stop_exclude: set[str] | None = None,
               retry_only: set[str] | None = None,
               freeze_targets: bool = False,
               stale_logged: set[str] | None = None,
               terminal_blocked: set[str] | None = None,
               terminal_value_policy: str = "freeze",
               distress_terminal_threshold: float = 90.0,
               distress_recovery_pct: float = 0.0,
               corporate_exclude: set[str] | None = None,
               corporate_blocked: set[str] | None = None):
    """在执行日 d 的开盘，把组合调成等权 top N（信号取自 sd 收盘）。"""
    o = open_px.loc[d]
    sc = score.loc[sd]
    pos_d = pos_to_day[d]

    # 长期缺价只说明当前无法交易，不证明已经退市或收到兑付款。默认冻结持仓，
    # 不按旧价生成现金；困境零回收只在调用方显式开启压力情景时生效。
    held = shares[shares != 0].index
    for b in held:
        op = o.get(b)
        has_open_today = op is not None and np.isfinite(op) and op > 0
        seen_pos = int(last_seen_pos.get(b, -1))
        if not has_open_today and seen_pos >= 0 and seen_pos < pos_d - STALE_DAYS:
            if corporate_blocked and str(b) in corporate_blocked:
                if ctx is not None:
                    ctx.risk_log.append({"date": str(d.date()), "bond": str(b),
                                         "event": "corporate_action_stale_wait",
                                         "note": "已有公告日退出风险，不用长期缺价启发式猜现金"})
                continue
            known_px = float(prev_close_ff.loc[d, b])
            if (
                terminal_value_policy == "stale_mark_to_cash"
                and np.isfinite(known_px)
                and known_px > 0
            ):
                cash += float(shares[b] * known_px)
                shares[b] = 0.0
                if terminal_blocked is not None:
                    terminal_blocked.add(str(b))
                if ctx is not None:
                    ctx.risk_log.append({
                        "date": str(d.date()),
                        "bond": str(b),
                        "event": "stale_mark_to_cash_proxy",
                        "settlement_price": known_px,
                        "note": (
                            "研究敏感性代理：按当时已知旧收盘转现金，"
                            "不代表可按该价真实成交"
                        ),
                    })
                continue
            if (terminal_value_policy == "distress_zero"
                    and np.isfinite(known_px)
                    and known_px < distress_terminal_threshold):
                recovery_px = known_px * distress_recovery_pct
                cash += float(shares[b] * recovery_px)
                shares[b] = 0.0
                if terminal_blocked is not None:
                    terminal_blocked.add(str(b))
                if ctx is not None:
                    ctx.risk_log.append({
                        "date": str(d.date()), "bond": str(b),
                        "event": "distress_terminal_settled",
                        "settlement_price": recovery_px,
                        "last_known_price": known_px,
                        "note": "显式困境压力情景回收，不代表真实兑付",
                    })
                continue
            code = str(b)
            if stale_logged is None or code not in stale_logged:
                if stale_logged is not None:
                    stale_logged.add(code)
                if ctx is not None:
                    ctx.risk_log.append({
                        "date": str(d.date()), "bond": code,
                        "event": "stale_position_frozen",
                        "last_known_price": known_px if np.isfinite(known_px) else None,
                        "note": "长期缺价但无现金事件，冻结份额并沿用最后价盯市",
                    })

    # 候选名单只能由信号日收盘信息决定。执行日开盘只决定名单内每只券能否成交，
    # 不能先看开盘可交易性再把停牌目标替换成下一名候补。
    tradable = o[o.notna() & (o > 0)].index
    elig = sc[sc.notna()]
    if stop_exclude:
        elig = elig.drop(labels=[b for b in stop_exclude if b in elig.index], errors="ignore")
    if corporate_blocked:
        elig = elig.drop(labels=[b for b in corporate_blocked if b in elig.index], errors="ignore")
    if terminal_blocked:
        elig = elig.drop(labels=[b for b in terminal_blocked if b in elig.index], errors="ignore")
    if eligible_wide is not None:
        em = eligible_wide.loc[sd] if sd in eligible_wide.index else None
        if em is not None:
            ok = em.reindex(elig.index).fillna(False).astype(bool)
            elig = elig[ok]

    target_weights = None
    if target_weight_wide is not None:
        row = target_weight_wide.loc[sd] if sd in target_weight_wide.index else None
        if row is None or not row.notna().any():
            # 权重模式下当日无指令（行缺失/整行 NaN）：保持现有持仓，不交易。
            # 绝不回退到按分数选 top-N，调用方普遍把权重表自身当 score_wide 传，
            # 回退会选出毫无意义的券（假信号）。要清仓请传显式全 0 行。
            if ctx is not None and ctx.last_trade_date:
                _flag_last_trade_risk(d, shares, ctx)  # 无指令日也要告警临近摘牌的持仓
            actual = int((shares.abs() > 1e-12).sum())
            return cash, shares, actual, actual, 0.0, 0.0, 0.0
        # 权重模式只受"次日可交易"约束，不受分数/eligible 约束：权重表在构造时
        # 已经做过选券与过滤，这里再按当日分数筛会把"分数恰好缺失的持仓券"静默
        # 当成 0 权重卖出，topn_weights 的塌缩护栏日恰恰给分数缺失的券保留权重，
        # 旧写法等于把护栏在引擎口再击穿一次（2026-07-05 审查发现）。
        # 现实模式在信号日已经冻结名单。执行日停牌的目标券必须保留在目标中，
        # 留作未成交/重试，不能看完开盘结果后瞬间换入候补券。
        tw = (row.reindex(row.index).fillna(0.0) if freeze_targets
              else row.reindex(tradable).fillna(0.0))
        if stop_exclude:
            tw.loc[[b for b in stop_exclude if b in tw.index]] = 0.0
        if corporate_blocked:
            tw.loc[[b for b in corporate_blocked if b in tw.index]] = 0.0
        if terminal_blocked:
            tw.loc[[b for b in terminal_blocked if b in tw.index]] = 0.0
        tw = tw[tw > 0]
        target = list(map(str, tw.sort_values(ascending=False).index))
        weight_sum = float(tw.sum())
        if weight_sum > 1.0:
            tw = tw / weight_sum
        target_weights = tw.to_dict()   # 可能为空 dict：显式全零行 = 清仓到现金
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

    rules = ctx.rules if ctx is not None else None
    slip = (rules.slippage_bps / 1e4) if rules is not None else 0.0

    traded_value = 0.0
    cost = 0.0
    # Suspended holdings already consume ``stuck_val``.  Only compare the
    # weights of tradable targets with the remaining allocatable capital;
    # including a suspended target here would deduct its value twice and
    # mechanically sell down the other targets.
    tradable_tw_sum = (
        sum(
            weight for code, weight in target_weights.items()
            if str(code) in tradable_set
        )
        if target_weights is not None else 0.0
    )
    union = set(map(str, target)) | {b for b in shares[shares != 0].index if b in tradable_set}
    if retry_only is not None:
        allowed = (
            set(map(str, retry_only))
            | set(map(str, stop_exclude or set()))
            | set(map(str, corporate_exclude or set()))
        )
        union &= allowed
    target_set = set(map(str, target))

    def _desired_value(code: str, op: float) -> float:
        if target_weights is not None:
            scale = 1.0
            if port_val > 0 and tradable_tw_sum > 0:
                desired_total = port_val * tradable_tw_sum
                if desired_total > alloc_base:
                    scale = alloc_base / desired_total if desired_total > 0 else 0.0
            value = port_val * float(target_weights.get(str(code), 0.0)) * scale
            if freeze_targets and rules is not None:
                # 满仓目标必须先给本次成交的滑点和显式费用留现金，否则最后一只
                # 会因费用产生机械性“部分成交”，并被误判为真实流动性失败。
                value /= 1.0 + slip + rules.total_fee_rate
            return value
        return tgt_each if code in target_set else 0.0

    # 现实模式必须先卖后买，买入只能使用实际卖出后到账的现金。
    # 旧基线保持按代码排序，避免改变既有研究结果。
    ordered = sorted(union)
    if freeze_targets:
        def _order_key(code: str):
            op = o.get(code)
            if op is None or not np.isfinite(op) or op <= 0:
                return (2, code)
            delta = _desired_value(code, float(op)) - shares[code] * float(op)
            return (0 if delta < 0 else 1, code)
        ordered = sorted(union, key=_order_key)
    # 按排序遍历：set 迭代顺序随 PYTHONHASHSEED 变，现金按不同顺序累加会产生
    # 末位浮点噪音，跨进程结果不可复现（2026-07-03 实测同数据基线差 0.65% 净值，
    # 放大机制见下方尘埃归零注释）。排序后全程逐位可复现。
    for b in ordered:
        op = o.get(b)
        if op is None or not np.isfinite(op) or op <= 0:
            if freeze_targets and ctx is not None and (b in target_set or shares[b] != 0.0):
                ctx.exec_log.append({"date": str(d.date()), "bond": str(b),
                                     "reason": "suspended"})
            continue  # 停牌：无法成交，保持持有
        tgt_val = _desired_value(b, float(op))

        cur_val = shares[b] * op
        delta_value = tgt_val - cur_val          # 想交易的市值（按公平开盘价，含正负方向）
        delta_shares = delta_value / op          # 想交易的份额（份额法坐标）

        # --- 涨跌停 / 临停：开盘触及涨跌停则该方向不可成交 ---
        if rules is not None and _blocked_by_limit(b, d, delta_shares, op, ctx):
            ctx.exec_log.append({"date": str(d.date()), "bond": str(b),
                                 "reason": "price_limit",
                                 "intended_shares": float(delta_shares)})
            continue

        # --- 成交量约束：限制单券单日可成交份额，超出部分留作未成交 ---
        if rules is not None:
            delta_shares, capped = _apply_volume_cap(b, d, delta_shares, ctx)
            if capped is not None:
                ctx.exec_log.append({"date": str(d.date()), "bond": str(b),
                                     "reason": capped.get("reason", "volume_cap_partial_fill"),
                                     "intended_shares": float(capped["intended"]),
                                     "filled_shares": float(capped["filled"])})

        # --- 最小交易单位：按 min_lot 取整（需要初始资金把份额换算成真实张数）---
        if rules is not None:
            delta_shares = _round_to_lot(delta_shares, op, rules, ctx.initial_capital)

        if delta_shares == 0.0:
            continue

        # --- 滑点：买入抬价、卖出压价，作为真实现金漏损 ---
        side = "buy" if delta_shares > 0 else "sell"
        exec_px = op * (1 + slip) if side == "buy" else op * (1 - slip)
        if freeze_targets and rules is not None and delta_shares > 0:
            unit_cash = exec_px + op * rules.total_fee_rate
            max_shares = max(cash, 0.0) / unit_cash if unit_cash > 0 else 0.0
            if delta_shares > max_shares:
                intended = delta_shares
                delta_shares = max_shares
                delta_shares = _round_to_lot(
                    delta_shares, op, rules, ctx.initial_capital,
                )
                ctx.exec_log.append({
                    "date": str(d.date()), "bond": str(b),
                    "reason": "cash_constraint_partial_fill",
                    "intended_shares": float(intended),
                    "filled_shares": float(delta_shares),
                })
                if delta_shares == 0.0:
                    continue
        cash_flow = -delta_shares * exec_px       # 买入现金流出（负），卖出流入（正）
        gross = abs(delta_shares) * op            # 公平成交额，用于计费
        slip_cost = abs(delta_shares) * abs(exec_px - op)

        # --- 费用：有 rules 用分项，否则退回历史固定/动态 bp 口径 ---
        if rules is not None:
            fee_parts = rules.fee_on(gross)
            fee = sum(fee_parts.values())
        else:
            rate = cost_rate
            if cost_rate_wide is not None:
                dyn = cost_rate_wide.loc[d].get(b)
                if dyn is not None and np.isfinite(dyn):
                    rate = float(dyn)
            fee = gross * rate

        traded_value += gross
        cost += fee + slip_cost
        cash += cash_flow - fee
        shares[b] = shares[b] + delta_shares
        # 尘埃归零：清仓的 delta 是 -(shares*open)/open，除法舍入可留 ±1e-18 级残渣。
        # 引擎用 shares != 0 判定持仓，残渣会被缓冲带当成老持仓保留、later 被买回，
        # 组合从此分岔（见 tests/test_engine_determinism.py 的幽灵持仓测试）。
        if shares[b] != 0.0 and abs(shares[b]) < 1e-12:
            shares[b] = 0.0

        if ctx is not None and rules is not None:
            trade = {
                "date": str(d.date()), "bond": str(b), "side": side,
                "shares": float(delta_shares), "fair_price": float(op),
                "exec_price": float(exec_px), "fee": float(fee),
                "slippage_cost": float(slip_cost), "gross_value": float(gross),
            }
            if stop_exclude and b in stop_exclude and side == "sell":
                trade["reason"] = "stop_loss"
            if corporate_exclude and b in corporate_exclude and side == "sell":
                trade["reason"] = "corporate_action_exit"
            ctx.trades.append(trade)
        if (ctx is not None and stop_exclude and b in stop_exclude
                and shares[b] == 0.0 and side == "sell"):
            ctx.risk_log.append({"date": str(d.date()), "bond": str(b),
                                 "event": "stop_loss_executed",
                                 "via": "regular_rebalance"})
        if (ctx is not None and corporate_exclude and b in corporate_exclude
                and shares[b] == 0.0 and side == "sell"):
            ctx.risk_log.append({"date": str(d.date()), "bond": str(b),
                                 "event": "corporate_action_exit_executed",
                                 "via": "regular_rebalance"})

    # 强赎临近 / 持有到最后交易日告警（需提供 last_trade_date）
    if ctx is not None and ctx.last_trade_date:
        _flag_last_trade_risk(d, shares, ctx)

    turn = traded_value / port_val if port_val > 0 else 0.0
    cost_pct = cost / port_val if port_val > 0 else 0.0
    actual_count = int((shares.abs() > 1e-12).sum())
    return cash, shares, actual_count, len(target), turn, cost_pct, cost


def _liquidate_stops(d, stop_bonds, shares, cash, open_px, close_ff, prev_close_ff,
                     cost_rate, cost_rate_wide, ctx: _ExecContext):
    """执行已触发的单券止损。信号来自前一收盘，成交在 d 日开盘。"""
    o = open_px.loc[d]
    pre_trade_px = _pre_trade_prices(d, shares, open_px, prev_close_ff, close_ff)
    port_val = cash + float((shares * pre_trade_px).sum(skipna=True))
    traded_value = 0.0
    cost = 0.0
    sold: set[str] = set()
    unresolved: set[str] = set()
    rules = ctx.rules if ctx is not None else None
    slip = (rules.slippage_bps / 1e4) if rules is not None else 0.0
    for b in sorted(map(str, stop_bonds)):
        if b not in shares.index or shares[b] == 0.0:
            continue
        op = o.get(b)
        if op is None or not np.isfinite(op) or op <= 0:
            unresolved.add(b)
            if ctx is not None:
                ctx.exec_log.append({"date": str(d.date()), "bond": str(b),
                                     "reason": "stop_loss_suspended"})
            continue
        delta_shares = -shares[b]
        if rules is not None and _blocked_by_limit(b, d, delta_shares, op, ctx):
            unresolved.add(b)
            ctx.exec_log.append({"date": str(d.date()), "bond": str(b),
                                 "reason": "stop_loss_price_limit",
                                 "intended_shares": float(delta_shares)})
            continue
        if rules is not None:
            delta_shares, capped = _apply_volume_cap(b, d, delta_shares, ctx)
            if capped is not None:
                reason = capped.get("reason", "volume_cap_partial_fill")
                if reason == "volume_unavailable":
                    reason = "stop_loss_volume_unavailable"
                else:
                    reason = "stop_loss_volume_cap_partial_fill"
                ctx.exec_log.append({"date": str(d.date()), "bond": str(b),
                                     "reason": reason,
                                     "intended_shares": float(capped["intended"]),
                                     "filled_shares": float(capped["filled"])})
            delta_shares = _round_to_lot(delta_shares, op, rules, ctx.initial_capital)
        if delta_shares == 0.0:
            unresolved.add(b)
            continue
        exec_px = op * (1 - slip)
        cash_flow = -delta_shares * exec_px
        gross = abs(delta_shares) * op
        slip_cost = abs(delta_shares) * abs(exec_px - op)
        if rules is not None:
            fee_parts = rules.fee_on(gross)
            fee = sum(fee_parts.values())
        else:
            rate = cost_rate
            if cost_rate_wide is not None:
                dyn = cost_rate_wide.loc[d].get(b)
                if dyn is not None and np.isfinite(dyn):
                    rate = float(dyn)
            fee = gross * rate
        traded_value += gross
        cost += fee + slip_cost
        cash += cash_flow - fee
        shares[b] = shares[b] + delta_shares
        if shares[b] != 0.0 and abs(shares[b]) < 1e-12:
            shares[b] = 0.0
        if shares[b] == 0.0:
            sold.add(b)
        else:
            unresolved.add(b)
        if ctx is not None:
            if rules is not None:
                ctx.trades.append({
                    "date": str(d.date()), "bond": str(b), "side": "sell",
                    "shares": float(delta_shares), "fair_price": float(op),
                    "exec_price": float(exec_px), "fee": float(fee),
                    "slippage_cost": float(slip_cost), "gross_value": float(gross),
                    "reason": "stop_loss",
                })
            ctx.risk_log.append({"date": str(d.date()), "bond": str(b),
                                 "event": "stop_loss_executed"})
    turn = traded_value / port_val if port_val > 0 else 0.0
    cost_pct = cost / port_val if port_val > 0 else 0.0
    return cash, shares, sold, unresolved, turn, cost_pct, cost


def _liquidate_corporate_exits(d, exit_bonds, shares, cash, open_px, close_ff,
                               prev_close_ff, cost_rate, cost_rate_wide,
                               ctx: _ExecContext):
    """执行公司行为触发的持久退出；卖不掉由调用方顺延到下一交易日。"""
    o = open_px.loc[d]
    pre_trade_px = _pre_trade_prices(d, shares, open_px, prev_close_ff, close_ff)
    port_val = cash + float((shares * pre_trade_px).sum(skipna=True))
    traded_value = 0.0
    cost = 0.0
    sold: set[str] = set()
    unresolved: set[str] = set()
    rules = ctx.rules if ctx is not None else None
    slip = (rules.slippage_bps / 1e4) if rules is not None else 0.0
    for b in sorted(map(str, exit_bonds)):
        if b not in shares.index or shares[b] == 0.0:
            continue
        op = o.get(b)
        if op is None or not np.isfinite(op) or op <= 0:
            unresolved.add(b)
            if ctx is not None:
                ctx.exec_log.append({"date": str(d.date()), "bond": str(b),
                                     "reason": "corporate_action_suspended"})
            continue
        delta_shares = -shares[b]
        if rules is not None and _blocked_by_limit(b, d, delta_shares, op, ctx):
            unresolved.add(b)
            ctx.exec_log.append({"date": str(d.date()), "bond": str(b),
                                 "reason": "corporate_action_price_limit",
                                 "intended_shares": float(delta_shares)})
            continue
        if rules is not None:
            delta_shares, capped = _apply_volume_cap(b, d, delta_shares, ctx)
            if capped is not None:
                reason = capped.get("reason", "volume_cap_partial_fill")
                if reason == "volume_unavailable":
                    reason = "corporate_action_volume_unavailable"
                else:
                    reason = "corporate_action_volume_cap_partial_fill"
                ctx.exec_log.append({"date": str(d.date()), "bond": str(b),
                                     "reason": reason,
                                     "intended_shares": float(capped["intended"]),
                                     "filled_shares": float(capped["filled"])})
            delta_shares = _round_to_lot(delta_shares, op, rules, ctx.initial_capital)
        if delta_shares == 0.0:
            unresolved.add(b)
            continue
        exec_px = op * (1 - slip)
        cash_flow = -delta_shares * exec_px
        gross = abs(delta_shares) * op
        slip_cost = abs(delta_shares) * abs(exec_px - op)
        if rules is not None:
            fee_parts = rules.fee_on(gross)
            fee = sum(fee_parts.values())
        else:
            rate = cost_rate
            if cost_rate_wide is not None:
                dyn = cost_rate_wide.loc[d].get(b)
                if dyn is not None and np.isfinite(dyn):
                    rate = float(dyn)
            fee = gross * rate
        traded_value += gross
        cost += fee + slip_cost
        cash += cash_flow - fee
        shares[b] = shares[b] + delta_shares
        if shares[b] != 0.0 and abs(shares[b]) < 1e-12:
            shares[b] = 0.0
        if shares[b] == 0.0:
            sold.add(b)
        else:
            unresolved.add(b)
        if ctx is not None:
            if rules is not None:
                ctx.trades.append({
                    "date": str(d.date()), "bond": str(b), "side": "sell",
                    "shares": float(delta_shares), "fair_price": float(op),
                    "exec_price": float(exec_px), "fee": float(fee),
                    "slippage_cost": float(slip_cost), "gross_value": float(gross),
                    "reason": "corporate_action_exit",
                })
            ctx.risk_log.append({"date": str(d.date()), "bond": str(b),
                                 "event": "corporate_action_exit_executed"})
    turn = traded_value / port_val if port_val > 0 else 0.0
    cost_pct = cost / port_val if port_val > 0 else 0.0
    return cash, shares, sold, unresolved, turn, cost_pct, cost


def _reschedule_stops(d, unresolved, calendar, stop_pending) -> None:
    if not unresolved:
        return
    nd = next_trading_day(calendar, d)
    if nd is not None:
        stop_pending.setdefault(nd, set()).update(map(str, unresolved))


def _reschedule_corporate_exits(d, unresolved, calendar, corporate_pending) -> None:
    if not unresolved:
        return
    nd = next_trading_day(calendar, d)
    if nd is not None:
        corporate_pending.setdefault(nd, set()).update(map(str, unresolved))


def _update_stop_loss_state(d, shares, stop_peaks, open_px, raw_close, close_ff, calendar,
                            stop_loss_pct: float, stop_pending: dict, risk_log: list) -> pd.Series:
    """更新持仓高水位，并把触发止损的券排到下一交易日开盘执行。"""
    held = shares[shares != 0].index
    stop_peaks = stop_peaks.copy()
    flat = stop_peaks.index.difference(held)
    if len(flat):
        stop_peaks.loc[flat] = np.nan
    if not len(held):
        return stop_peaks
    o = open_px.loc[d]
    raw = raw_close.loc[d]
    fallback = close_ff.loc[d]
    nd = next_trading_day(calendar, d)
    already_pending = set().union(*stop_pending.values()) if stop_pending else set()
    for b in held:
        current_peak = stop_peaks.get(b)
        if pd.isna(current_peak):
            seed = o.get(b)
            if seed is None or not np.isfinite(seed) or seed <= 0:
                seed = fallback.get(b)
            stop_peaks[b] = float(seed) if seed is not None and np.isfinite(seed) and seed > 0 else np.nan
            current_peak = stop_peaks[b]
        close = raw.get(b)
        if close is None or not np.isfinite(close) or close <= 0 or pd.isna(current_peak):
            continue
        if close > current_peak:
            stop_peaks[b] = float(close)
            current_peak = float(close)
        drawdown = float(close / current_peak - 1.0)
        if drawdown <= -stop_loss_pct and nd is not None and str(b) not in already_pending:
            stop_pending.setdefault(nd, set()).add(str(b))
            risk_log.append({"date": str(d.date()), "bond": str(b),
                             "event": "stop_loss_triggered",
                             "trigger_close": float(close),
                             "peak_close": float(current_peak),
                             "drawdown_pct": round(drawdown * 100, 2),
                             "execute_date": str(nd.date())})
    return stop_peaks
def _blocked_by_limit(b, d, delta_shares, op, ctx: _ExecContext) -> bool:
    """开盘价触及涨跌停时，对应方向不可成交：涨停封板买不到，跌停封板卖不掉。"""
    if delta_shares > 0 and ctx.lim_up_w is not None:
        up = ctx.lim_up_w.loc[d].get(b)
        if up is not None and np.isfinite(up) and op >= up - 1e-9:
            return True
    if delta_shares < 0 and ctx.lim_dn_w is not None:
        dn = ctx.lim_dn_w.loc[d].get(b)
        if dn is not None and np.isfinite(dn) and op <= dn + 1e-9:
            return True
    return False


def _apply_volume_cap(b, d, delta_shares, ctx: _ExecContext):
    """限制单券单日成交份额；缺少可靠成交量时不假设可以无限成交。"""
    rules = ctx.rules
    if rules is None or rules.volume_cap_pct is None or ctx.vol_w is None:
        return delta_shares, None
    if ctx.initial_capital is None or ctx.initial_capital <= 0:
        return delta_shares, None  # 无初始资金（或病态的非正值）无法换算真实张数，跳过该约束
    vol = ctx.vol_w.loc[d].get(b)
    if vol is None or not np.isfinite(vol) or vol <= 0:
        return 0.0, {
            "reason": "volume_unavailable",
            "intended": delta_shares,
            "filled": 0.0,
        }
    intended = delta_shares
    intended_real = abs(delta_shares) * ctx.initial_capital   # 真实张数
    cap_real = rules.volume_cap_pct * float(vol)              # 当日可成交张数上限
    if intended_real <= cap_real:
        return delta_shares, None
    filled = np.sign(delta_shares) * cap_real / ctx.initial_capital
    return filled, {"intended": intended, "filled": filled}


def _round_to_lot(delta_shares, op, rules: CBTradingRules, initial_capital) -> float:
    """按最小交易单位取整（向零取整，避免超买）。需要初始资金把份额换算成真实张数。"""
    if rules.min_lot <= 1 or initial_capital is None or initial_capital <= 0:
        return delta_shares
    real = delta_shares * initial_capital                    # 真实张数（带符号）
    lots = np.trunc(abs(real) / rules.min_lot)
    real_adj = np.sign(real) * lots * rules.min_lot
    return real_adj / initial_capital


def _flag_last_trade_risk(d, shares, ctx: _ExecContext, warn_days: int = 10):
    """持仓临近最后交易日时记录风险告警，避免持有到摘牌被动清算。"""
    for b in shares[shares != 0].index:
        ltd = ctx.last_trade_date.get(str(b))
        if ltd is None:
            continue
        gap = (ltd - d).days
        if 0 <= gap <= warn_days:
            ctx.risk_log.append({"date": str(d.date()), "bond": str(b),
                                 "event": "near_last_trade_date",
                                 "last_trade_date": str(ltd.date()),
                                 "days_left": int(gap)})


def _pre_trade_prices(d, shares, open_px, prev_close_ff, close_ff) -> pd.Series:
    """执行日开盘前可知估值价。可交易用开盘价，停牌/无开盘价用上一有效收盘价。"""
    o = open_px.loc[d]
    prev = prev_close_ff.loc[d]
    fallback = close_ff.loc[d]
    px = prev.where(prev.notna(), fallback)
    tradable_open = o.where(o.notna() & np.isfinite(o) & (o > 0))
    px = px.where(tradable_open.isna(), tradable_open)
    return px.reindex(shares.index)
