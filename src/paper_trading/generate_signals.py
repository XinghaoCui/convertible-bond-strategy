"""生成模拟盘候选池和调仓建议。

用法（仓库根）：
    python -m src.paper_trading.generate_signals --strategy baseline_buffer
    python -m src.paper_trading.generate_signals --strategy layered_ma60
    python -m src.paper_trading.generate_signals --strategy layered_vol18_floor70
    python -m src.paper_trading.generate_signals --strategy rp_three
    python -m src.paper_trading.generate_signals --strategy baseline_buffer --fresh-start

当前只输出纸面信号，不连接券商、不真实下单。
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
from collections import deque
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src.backtest.benchmark import load_cbond_index
from src.backtest.engine import run_backtest
from src.backtest.loader import aligned_wides
from src.backtest.metrics import TRADING_DAYS
from src.backtest.run_drawdown_optimizations import _layered_weights_buffered
from src.config import DATA_DIR, REPORTS_DIR, ensure_dirs
from src.strategy.filters import build_filter_masks, combine
from src.strategy.signals import make_score
from src.strategy.timing import exposure_from_trend

PAPER_DIR = DATA_DIR / "paper"
POSITIONS_PATH = PAPER_DIR / "positions.csv"
TRADES_PATH = PAPER_DIR / "trades.csv"
TRADE_CALENDAR_PATH = DATA_DIR / "trade_calendar.csv"

POSITION_COLUMNS = [
    "strategy", "bond_code", "current_weight", "target_weight", "shares", "last_price", "updated_at",
]
TRADE_COLUMNS = [
    "order_id", "signal_date", "execution_date", "strategy", "bond_code", "bond_name", "action",
    "planned_price", "actual_price", "planned_amount", "actual_amount", "status",
    "reason", "slippage_bp", "notes",
]


def _should_skip_existing(out_dir: Path, regenerate: bool) -> bool:
    """同一 (信号日, 策略) 的订单已存在时跳过重新生成（regenerate=True 强制重出）。

    纪律与引擎一致：一个信号日只调仓一次。价值字段（东财价值序列）日内会刷新，
    同一信号日重跑会重新排序、生成第二版订单；若第一版已按 t+1 成交记账，第二版
    订单号与已记账成交撞车，auto_fills 的幂等去重会把撞车单当"已记录"跳过，
    滑点记录出现静默缺口（2026-07-06 实测发现）。数据源没出新交易日就按兵不动。
    """
    return (out_dir / "orders.csv").exists() and not regenerate


def _existing_paths(out_dir: Path) -> dict[str, Path]:
    paths = {"orders": out_dir / "orders.csv", "candidates": out_dir / "candidates.csv",
             "trades_template": out_dir / "trades_template.csv", "summary": out_dir / "summary.md"}
    alerts = out_dir / "redemption_alerts.csv"
    if alerts.exists():
        paths["redemption_alerts"] = alerts
    realistic = out_dir / "orders_realistic.csv"
    if realistic.exists():
        paths["orders_realistic"] = realistic
    return paths


def _redemption_requires_regeneration(out_dir: Path, guard: pd.DataFrame) -> bool:
    """A new risk alert overrides the one-signal-day/one-order-set guard."""
    path = out_dir / "orders.csv"
    if not path.exists() or guard.empty:
        return False
    try:
        old = pd.read_csv(path, dtype={"bond_code": str})
    except (OSError, pd.errors.ParserError):
        return True
    if "bond_code" not in old or "target_weight" not in old:
        return True
    from src.paper_trading.redemption_guard import blocked_codes

    old["bond_code"] = old["bond_code"].astype(str).str.zfill(6)
    held = old[pd.to_numeric(old["target_weight"], errors="coerce").fillna(0).gt(0)]
    if set(held["bond_code"]) & blocked_codes(guard):
        return True

    # Migrate the first risk reissue created before revisioned IDs existed. Once
    # every alert order carries a redeem revision, normal reruns stay frozen.
    alerts_path = out_dir / "redemption_alerts.csv"
    if alerts_path.exists():
        try:
            alerts = pd.read_csv(alerts_path, dtype={"bond_code": str})
        except (OSError, pd.errors.ParserError):
            return True
        if not alerts.empty and "order_id" in alerts:
            ids = alerts["order_id"].fillna("").astype(str)
            if not ids.str.contains(r"_redeem_[0-9a-f]{8}$", regex=True).all():
                return True
    return False


def _redemption_revision(guard: pd.DataFrame) -> str:
    """Stable order-id revision for a changed live risk set."""
    from src.paper_trading.redemption_guard import blocked_codes

    payload = ",".join(sorted(blocked_codes(guard))).encode("ascii")
    return f"redeem_{hashlib.sha1(payload).hexdigest()[:8]}" if payload else ""


def _repair_realistic_orders(out_dir: Path, strategy: str) -> None:
    """补建曾因侧车异常缺失的整手订单，不改写已经冻结的旧权重信号。"""
    legacy_path = out_dir / "orders.csv"
    realistic_path = out_dir / "orders_realistic.csv"
    if realistic_path.exists() or not legacy_path.exists():
        return
    try:
        from src.paper_trading import realistic_account

        if not realistic_account.is_initialized():
            return
        orders = pd.read_csv(legacy_path, dtype={"bond_code": str})
        if "bond_code" not in orders or "target_weight" not in orders:
            return
        orders["bond_code"] = orders["bond_code"].astype(str).str.zfill(6)
        signal_raw = (orders["signal_date"] if "signal_date" in orders
                      else pd.Series(dtype=object))
        signal_dates = pd.to_datetime(signal_raw, errors="coerce").dropna()
        signal_date = (signal_dates.iloc[0].date().isoformat()
                       if len(signal_dates) else out_dir.parent.name)

        # stage_orders 会覆盖同策略的活动余单。若这份信号已经进过现实账，侧车只从
        # 现有订单状态恢复；若已有更新信号在执行，绝不让旧目录的补建覆盖它。
        pending = realistic_account._read(  # noqa: SLF001 - same-package recovery path
            realistic_account.PENDING_PATH, realistic_account.PENDING_COLUMNS,
        )
        strategy_rows = pending[pending["strategy"].eq(strategy)].copy()
        same_signal = strategy_rows[strategy_rows["signal_date"].eq(signal_date)]
        if not same_signal.empty:
            same_signal.to_csv(realistic_path, index=False, encoding="utf-8-sig")
            return
        active = strategy_rows[strategy_rows["status"].isin(["PLANNED", "PARTIAL"])].copy()
        active_dates = pd.to_datetime(active["signal_date"], errors="coerce")
        if active_dates.gt(pd.Timestamp(signal_date)).any():
            print(f"[paper] 跳过旧信号 {signal_date} 的整手订单补建：已有更新指令在执行")
            return

        weights = pd.to_numeric(orders["target_weight"], errors="coerce").fillna(0.0)
        target = pd.Series(weights.to_numpy(), index=orders["bond_code"])
        target = target.groupby(level=0).last()
        target = target[target > 0]
        price_col = "planned_price" if "planned_price" in orders else "price"
        prices = pd.to_numeric(orders.get(price_col), errors="coerce")
        price_map = {
            code: float(price) for code, price in zip(orders["bond_code"], prices)
            if pd.notna(price) and price > 0
        }
        names = orders.get("bond_name", pd.Series("", index=orders.index)).fillna("")
        name_map = dict(zip(orders["bond_code"], names.astype(str)))
        order_revision = ""
        if "order_id" in orders:
            revisions = orders["order_id"].fillna("").astype(str).str.extract(
                r"_(redeem_[0-9a-f]{8})$", expand=False,
            ).dropna()
            if len(revisions):
                order_revision = str(revisions.iloc[0])
        risk_codes: set[str] = set()
        alerts_path = out_dir / "redemption_alerts.csv"
        if alerts_path.exists():
            try:
                alerts = pd.read_csv(alerts_path, dtype={"bond_code": str})
                risk_codes = set(alerts.get("bond_code", pd.Series(dtype=str)).astype(str).str.zfill(6))
            except (OSError, pd.errors.ParserError):
                risk_codes = set()
        repaired = realistic_account.stage_orders(
            strategy, signal_date, target, price_map, name_map,
            order_revision=order_revision, risk_codes=risk_codes,
        )
        repaired.to_csv(realistic_path, index=False, encoding="utf-8-sig")
        print(f"[paper] 已从冻结的 orders.csv 补建可执行整手订单：{realistic_path}")
    except Exception as exc:  # noqa: BLE001 - skip guard must preserve legacy output
        print(f"[paper] 可执行整手订单补建失败，旧权重信号保持不变：{exc!r}")


def run(strategy: str = "baseline_buffer", capital: float = 100_000.0, date: str | None = None,
        fresh_start: bool = False, regenerate: bool = False,
        weekly_only: bool = False, live_risk_guard: bool = True) -> dict[str, Path]:
    ensure_dirs()
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    _ensure_journals()
    score_wide, open_wide, close_wide = aligned_wides()
    raw_score = make_score("raw").reindex(index=score_wide.index, columns=score_wide.columns)
    masks = build_filter_masks(raw_score)
    eligible = combine(masks, ["maturity"])

    signal_date = (_choose_weekly_date(raw_score, close_wide, date)
                   if weekly_only else _choose_date(raw_score, close_wide, date))
    if live_risk_guard:
        from src.paper_trading.redemption_guard import load_guard
        redemption = load_guard(require_fresh=True)
    else:
        redemption = pd.DataFrame()
    early_dir = PAPER_DIR / signal_date.strftime("%Y-%m-%d") / strategy
    early_risk_regen = _redemption_requires_regeneration(early_dir, redemption)
    order_revision = _redemption_revision(redemption) if early_risk_regen else ""
    if (_should_skip_existing(early_dir, regenerate)
            and not early_risk_regen):
        _repair_realistic_orders(early_dir, strategy)
        print(f"[paper] strategy={strategy} signal_date={signal_date.date()} 的订单已生成过，"
              "跳过重出（一个信号日只调仓一次；--regenerate 可强制）")
        return _existing_paths(early_dir)
    panel = _latest_panel(signal_date)
    current = pd.Series(dtype=float) if fresh_start else _load_positions(strategy)
    if not fresh_start:
        try:
            from src.paper_trading import realistic_account

            if realistic_account.is_initialized():
                current = realistic_account.current_weights(strategy)
        except Exception as exc:  # noqa: BLE001 - legacy position journal remains fallback
            print(f"[paper] 现实账户持仓读取失败，退回旧权重持仓：{exc!r}")

    if strategy == "baseline_buffer":
        # 主策略 2026-07-05 起纳入正股质量筛（<2元剔除），选券口径与仪表盘回测一致
        from src.strategy.filters import main_strategy_eligible
        eligible_base = main_strategy_eligible(raw_score)
        if live_risk_guard:
            from src.paper_trading.redemption_guard import apply_to_eligibility
            eligible_base = apply_to_eligibility(eligible_base, signal_date, redemption)
        target = _baseline_target(raw_score, eligible_base, signal_date, current, n_hold=20, buffer_mult=2.0)
        candidates_eligible = eligible_base
        cash_weight = 0.0
        strategy_note = "双低 + 到期过滤 + 正股质量筛(正股<2元剔除) + 缓冲带x2，当前稳健主线。"
    elif strategy == "layered_ma60":
        if live_risk_guard:
            from src.paper_trading.redemption_guard import apply_to_eligibility
            eligible = apply_to_eligibility(eligible, signal_date, redemption)
        weights = _layered_weights(raw_score, eligible)
        target = _target_from_weights(weights, signal_date)
        exposure = _trend_exposure(signal_date)
        target = target * exposure
        cash_weight = max(0.0, 1.0 - float(target.sum()))
        candidates_eligible = eligible
        strategy_note = "三层组合 + 层内缓冲 + 市场温度MA60降至70%，MA降仓观察策略。"
    elif strategy == "layered_vol18_floor70":
        if live_risk_guard:
            from src.paper_trading.redemption_guard import apply_to_eligibility
            eligible = apply_to_eligibility(eligible, signal_date, redemption)
        weights = _layered_weights(raw_score, eligible)
        target = _target_from_weights(weights, signal_date)
        exposure = _vol_target_exposure(signal_date, raw_score, open_wide, close_wide, eligible, weights,
                                        target_vol=0.18, floor=0.70)
        target = target * exposure
        cash_weight = max(0.0, 1.0 - float(target.sum()))
        candidates_eligible = eligible
        strategy_note = "三层组合 + 层内缓冲 + 波动目标18%/底仓70%，当前优化后回撤控制候选。"
    elif strategy == "rp_three":
        from src.strategy.multi_leg import (
            RP_THREE_DEFAULT_COEFFS,
            build_rp_three_target_builder,
            leg_signals,
        )
        legs = leg_signals(raw_score.index, raw_score.columns, close_wide)
        # RP_three 的 low_premium/debt_floor 腿依赖 premium_em_pct/bond_floor 字段，
        # 这两个字段来自东财价值序列、更新滞后于价格面板约半个月（实测 06-05 起归零）。
        # 若沿用基于 double_low 覆盖度选出的 signal_date（价格充足但 premium 近乎全空），
        # 两条腿会塌缩到极少数券、产生单券超配假信号（实测 06-24 单券权重 64%）。
        # 故 RP_three 改用一道字段覆盖度护栏，回退到 premium/floor 也充足覆盖的最近交易日。
        rp_date = _rp_three_signal_date(legs["low_premium"], signal_date)
        if weekly_only:
            rp_date = _latest_weekly_signal_date(rp_date, raw_score.index)
        if rp_date != signal_date:
            print(f"[paper] rp_three 依赖的 premium/floor 字段在 {signal_date.date()} 覆盖不足，"
                  f"信号日回退到 {rp_date.date()}")
            signal_date = rp_date
            panel = _latest_panel(signal_date)
        if live_risk_guard:
            from src.paper_trading.redemption_guard import apply_to_eligibility
            eligible = apply_to_eligibility(eligible, signal_date, redemption)
        builder = build_rp_three_target_builder(
            legs, eligible, coeffs=list(RP_THREE_DEFAULT_COEFFS),
            n_hold=20, buffer_mult=2.0,
        )
        target = builder(signal_date, current)
        target = target[target > 0]
        cash_weight = max(0.0, 1.0 - float(target.sum()))
        candidates_eligible = eligible
        strategy_note = ("固定逆波动率(low_premium进攻 + cb_lowvol防守 + debt_floor价值)，"
                         "以较低年化换更浅回撤和更高历史夏普，与双低并行跟踪。")
    elif strategy == "dl_dv_blend":
        from src.strategy.filters import main_strategy_eligible
        from src.strategy.multi_leg import build_dl_dv_blend_target_builder, leg_signals
        from src.strategy.signals import deep_value_signal
        # 防御 blend：双低主腿 50% + 深度价值篮子 50%，用主策略资格（到期+正股质量筛）
        eligible_base = main_strategy_eligible(raw_score)
        legs = leg_signals(raw_score.index, raw_score.columns, close_wide)
        # 深度价值依赖东财价值序列字段（conv_value_em/bond_floor），与 low_premium 同源同滞后，
        # 复用同一道字段覆盖度护栏，回退到覆盖充足的最近交易日，避免字段塌缩日单券超配
        rp_date = _rp_three_signal_date(legs["low_premium"], signal_date)
        if weekly_only:
            rp_date = _latest_weekly_signal_date(rp_date, raw_score.index)
        if rp_date != signal_date:
            print(f"[paper] dl_dv_blend 依赖的价值序列字段在 {signal_date.date()} 覆盖不足，"
                  f"信号日回退到 {rp_date.date()}")
            signal_date = rp_date
            panel = _latest_panel(signal_date)
        if live_risk_guard:
            from src.paper_trading.redemption_guard import apply_to_eligibility
            eligible_base = apply_to_eligibility(eligible_base, signal_date, redemption)
        dv = deep_value_signal(raw_score.index, raw_score.columns)
        builder = build_dl_dv_blend_target_builder(
            raw_score, dv, eligible_base,
            dl_weight=0.5, n_hold=20, buffer_mult=2.0,
        )
        target = builder(signal_date, current)
        target = target[target > 0]
        cash_weight = max(0.0, 1.0 - float(target.sum()))
        candidates_eligible = eligible_base
        strategy_note = ("双低50% + 深度价值篮子50%（低转股价值+价贴债底）凸组合，防御 blend，"
                         "2026-07-05 组合层候选（优于 RP_three 版）。拿部分收益换更低回撤/更高夏普，"
                         "与主策略并行跟踪，不替换主策略。")
    else:
        raise ValueError(f"未知策略：{strategy}")

    if live_risk_guard:
        from src.paper_trading.redemption_guard import apply_to_target
        target = apply_to_target(target, redemption)
        from src.paper_trading.redemption_guard import blocked_codes
        current_codes = {
            str(code).zfill(6) for code, weight in current.items()
            if pd.notna(weight) and float(weight) > 0
        }
        if current_codes & blocked_codes(redemption):
            order_revision = _redemption_revision(redemption)

    out_dir = PAPER_DIR / signal_date.strftime("%Y-%m-%d") / strategy
    # rp_three/dl_dv_blend 的覆盖度护栏可能把 signal_date 回退到更早日期，
    # 回退后的目录也要过同一道"只生成一次"守门
    late_risk_regen = _redemption_requires_regeneration(out_dir, redemption)
    if late_risk_regen:
        order_revision = _redemption_revision(redemption)
    if (_should_skip_existing(out_dir, regenerate) and not late_risk_regen):
        _repair_realistic_orders(out_dir, strategy)
        print(f"[paper] strategy={strategy} signal_date={signal_date.date()} 的订单已生成过，"
              "跳过重出（一个信号日只调仓一次；--regenerate 可强制）")
        return _existing_paths(out_dir)
    orders = _orders(target, current, panel, capital, strategy, signal_date,
                     order_revision=order_revision)
    candidates = _candidates(raw_score, candidates_eligible, signal_date, panel)
    if live_risk_guard:
        from src.paper_trading.redemption_guard import enrich
        orders = enrich(orders, redemption)
        candidates = enrich(candidates, redemption)
    action = orders.get("redemption_action", pd.Series(index=orders.index, dtype=object))
    alerts = orders[action.eq("EXIT_BLOCK_BUY")].copy()
    trade_template = _trade_template(orders, signal_date, strategy)
    out_dir.mkdir(parents=True, exist_ok=True)
    orders_path = out_dir / "orders.csv"
    candidates_path = out_dir / "candidates.csv"
    trades_template_path = out_dir / "trades_template.csv"
    alerts_path = out_dir / "redemption_alerts.csv"
    md_path = out_dir / "summary.md"
    orders.to_csv(orders_path, index=False, encoding="utf-8-sig")
    candidates.to_csv(candidates_path, index=False, encoding="utf-8-sig")
    trade_template.to_csv(trades_template_path, index=False, encoding="utf-8-sig")
    alerts.to_csv(alerts_path, index=False, encoding="utf-8-sig")
    charts = _plot_signal(out_dir, strategy, orders, candidates)
    _write_summary(md_path, strategy, strategy_note, signal_date, cash_weight, orders, candidates, charts)

    # The executable sidecar freezes the same signal into whole-lot orders against
    # actual account cash and shares. Legacy weight journals remain untouched.
    realistic_orders_path = out_dir / "orders_realistic.csv"
    try:
        from src.paper_trading import realistic_account

        if realistic_account.is_initialized():
            prices = pd.to_numeric(panel["bond_price"], errors="coerce").dropna().to_dict()
            names = panel.get("bond_name", pd.Series(index=panel.index, dtype=object)).fillna("").to_dict()
            realistic_orders = realistic_account.stage_orders(
                strategy, signal_date.date().isoformat(), target, prices, names,
                order_revision=order_revision,
                risk_codes=(blocked_codes(redemption) if live_risk_guard else set()),
            )
            if live_risk_guard:
                from src.paper_trading.redemption_guard import enrich
                realistic_orders = enrich(realistic_orders, redemption)
            realistic_orders.to_csv(realistic_orders_path, index=False, encoding="utf-8-sig")
    except Exception as exc:  # noqa: BLE001 - legacy signal output must still survive
        print(f"[paper] 可执行账户订单生成失败，旧权重订单已保留：{exc!r}")

    print(f"[paper] strategy={strategy} signal_date={signal_date.date()}")
    print(f"[paper] orders: {orders_path}")
    print(f"[paper] candidates: {candidates_path}")
    print(f"[paper] trades template: {trades_template_path}")
    result = {"orders": orders_path, "candidates": candidates_path,
              "trades_template": trades_template_path, "summary": md_path,
              "redemption_alerts": alerts_path}
    if realistic_orders_path.exists():
        result["orders_realistic"] = realistic_orders_path
    return result


def _ensure_journals() -> None:
    if not POSITIONS_PATH.exists():
        pd.DataFrame(columns=POSITION_COLUMNS).to_csv(POSITIONS_PATH, index=False, encoding="utf-8-sig")
    if not TRADES_PATH.exists():
        pd.DataFrame(columns=TRADE_COLUMNS).to_csv(TRADES_PATH, index=False, encoding="utf-8-sig")


def _latest_covered_date(counts: pd.Series, window: int = 20, floor: float = 0.6):
    """顺序扫描覆盖度序列，返回最后一个"覆盖不低于近期常态×floor"的日期。

    基线只由正常日构成：低于阈值的稀疏日既不被选中、也不进基线（与
    portfolio.topn_weights 的护栏同构），稀疏期再长也拖不垮常态中位数。
    旧法 tail(N) 中位数会把稀疏日自身算进"常态"，稀疏期一超过窗口一半
    中位数就塌到稀疏水平、护栏失效（2026-07-03 审查发现）。
    没有任何可选日期时返回 None。
    """
    recent: deque[int] = deque(maxlen=window)
    chosen = None
    for day, c in counts.items():
        if recent:
            norm = pd.Series(recent).median()
            if c < norm * floor:
                continue  # 稀疏日：跳过，也不污染常态基线
        recent.append(int(c))
        chosen = day
    return chosen


def _choose_date(score: pd.DataFrame, close: pd.DataFrame, date: str | None) -> pd.Timestamp:
    if date:
        d = pd.Timestamp(date)
        if d not in score.index:
            raise ValueError(f"指定日期不在面板中：{date}")
        return d
    ok = score.notna().any(axis=1) & close.notna().any(axis=1)
    valid = score.index[ok]
    if len(valid) == 0:
        raise ValueError("面板中没有任何有效信号日")
    # 横截面覆盖度护栏：个别新券或滞后券会让某交易日只有极少数券有数据
    # （例如新券上市头几天独占面板），直接选这种稀疏日会清掉整组持仓换成
    # 一两只券，产生假信号。要求信号日的有效券数不低于近期常态的 60%，
    # 否则回退到最近一个覆盖完整的交易日（基线维护见 _latest_covered_date）。
    counts = score.loc[valid].notna().sum(axis=1)
    chosen = _latest_covered_date(counts)
    if chosen is None:
        chosen = valid[-1]
    if chosen != valid[-1]:
        skipped = [str(d.date()) for d in valid[valid > chosen]]
        print(f"[paper] 跳过覆盖不足的交易日 {skipped}（券数远低于近期常态），"
              f"信号日回退到 {chosen.date()}")
    return pd.Timestamp(chosen)


def _load_trade_dates(path: Path = TRADE_CALENDAR_PATH) -> list[pd.Timestamp]:
    """读取含未来日期的交易日历；不可用时返回空表并采用保守周五回退。"""
    if not path.exists():
        return []
    try:
        frame = pd.read_csv(path)
        column = "trade_date" if "trade_date" in frame.columns else frame.columns[0]
        dates = pd.to_datetime(frame[column], errors="coerce").dropna().drop_duplicates()
        return sorted(map(pd.Timestamp, dates))
    except Exception:  # noqa: BLE001 - 缺日历时宁可少调仓，不退化成每日调仓
        return []


def _is_weekly_signal_day(day: pd.Timestamp,
                          trade_dates: list[pd.Timestamp] | None = None) -> bool:
    """判断 day 是否为该 W-FRI 周期的最后一个交易日。"""
    day = pd.Timestamp(day).normalize()
    raw_calendar = _load_trade_dates() if trade_dates is None else trade_dates
    if isinstance(raw_calendar, pd.DatetimeIndex):
        calendar = raw_calendar
    else:
        calendar = pd.DatetimeIndex(raw_calendar)
    calendar = calendar.normalize().sort_values().unique()
    pos = int(calendar.searchsorted(day, side="right"))
    if pos < len(calendar):
        return calendar[pos].to_period("W-FRI") != day.to_period("W-FRI")
    # 日历缺失或超出覆盖时只认周五。节前缩短周会少调一次，但绝不误退化成每日调仓。
    return day.weekday() == 4


def _latest_weekly_signal_date(prefer: pd.Timestamp, available_dates,
                               trade_dates: list[pd.Timestamp] | None = None) -> pd.Timestamp:
    """返回不晚于 prefer 的最近周度信号日。"""
    prefer = pd.Timestamp(prefer)
    calendar = pd.DatetimeIndex(_load_trade_dates() if trade_dates is None else trade_dates)
    candidates = [
        pd.Timestamp(day) for day in available_dates
        if pd.Timestamp(day) <= prefer and _is_weekly_signal_day(pd.Timestamp(day), calendar)
    ]
    if not candidates:
        raise ValueError(f"{prefer.date()} 之前没有可用的周度信号日")
    return max(candidates)


def _choose_weekly_date(score: pd.DataFrame, close: pd.DataFrame, date: str | None,
                        trade_dates: list[pd.Timestamp] | None = None) -> pd.Timestamp:
    """在覆盖完整的日期中选择最近周末交易日，纸面执行与周度回测同频。"""
    prefer = _choose_date(score, close, date)
    calendar = pd.DatetimeIndex(_load_trade_dates() if trade_dates is None else trade_dates)
    ok = score.notna().any(axis=1) & close.notna().any(axis=1)
    valid = score.index[ok & (score.index <= prefer)]
    weekly = pd.DatetimeIndex([
        day for day in valid if _is_weekly_signal_day(day, calendar)
    ])
    if len(weekly) == 0:
        raise ValueError(f"{prefer.date()} 之前没有覆盖完整的周度信号日")
    counts = score.loc[weekly].notna().sum(axis=1)
    chosen = _latest_covered_date(counts)
    if chosen is None:
        chosen = weekly[-1]
    if pd.Timestamp(chosen) != prefer:
        print(f"[paper] 最新数据日 {prefer.date()} 不是周度调仓信号日，"
              f"可执行信号沿用 {pd.Timestamp(chosen).date()}")
    return pd.Timestamp(chosen)


def _rp_three_signal_date(premium_wide: pd.DataFrame, prefer: pd.Timestamp) -> pd.Timestamp:
    """RP_three 专属信号日：要求 premium/floor 字段覆盖充足的最近交易日（不晚于 prefer）。

    premium_em_pct/bond_floor 来自东财价值序列、更新滞后于价格面板，最新尾部常近乎全空。
    用 ≤prefer 范围内、覆盖度达近期常态 60% 的最近交易日，避免两条腿塌缩成个别券。
    基线维护与 _choose_date 同构（顺序扫描，塌缩日不进基线）。
    """
    cov = premium_wide.notna().sum(axis=1)
    cov = cov[cov.index <= prefer]
    if len(cov) == 0:
        return prefer
    chosen = _latest_covered_date(cov, window=40)
    return pd.Timestamp(chosen) if chosen is not None else prefer


def _latest_panel(signal_date: pd.Timestamp) -> pd.DataFrame:
    panel = pd.read_csv(DATA_DIR / "daily" / "double_low_panel.csv", dtype={"bond_code": str}, parse_dates=["date"])
    # Orders may include old holdings that are missing on the signal date, for example
    # a suspended or temporarily absent bond being sold out. Keep the signal date as
    # the ranking source, but describe orders with the latest known row up to that day
    # so planned_price is still available for slippage accounting.
    day = (panel[panel["date"] <= signal_date]
           .sort_values(["bond_code", "date"])
           .drop_duplicates("bond_code", keep="last")
           .copy())
    uni_path = DATA_DIR / "cb_universe" / "cb_universe_latest.csv"
    if uni_path.exists():
        uni = pd.read_csv(uni_path, dtype={"bond_code": str, "stock_code": str})
        cols = [c for c in ["bond_code", "bond_name", "stock_code", "stock_name", "rating", "maturity_date"] if c in uni.columns]
        day = day.merge(uni[cols].drop_duplicates("bond_code"), on="bond_code", how="left")
    return day.set_index("bond_code", drop=False)


def _load_positions(strategy: str) -> pd.Series:
    path = PAPER_DIR / "positions.csv"
    if not path.exists():
        return pd.Series(dtype=float)
    df = pd.read_csv(path, dtype={"bond_code": str})
    if "strategy" in df.columns:
        df = df[df["strategy"] == strategy]
    weight_col = "current_weight" if "current_weight" in df.columns else "target_weight"
    if weight_col not in df.columns:
        return pd.Series(dtype=float)
    return df.set_index("bond_code")[weight_col].astype(float)


def _baseline_target(raw_score, eligible, d: pd.Timestamp, current: pd.Series, n_hold: int, buffer_mult: float) -> pd.Series:
    ok = eligible.loc[d].fillna(False).astype(bool)
    ranked = list(raw_score.loc[d][ok].dropna().sort_values().index)
    band = set(ranked[:int(round(n_hold * buffer_mult))])
    # 保留的老持仓按当日排名序（与引擎缓冲带同构），不按 positions.csv 行序：
    # 行序截断在持仓数超过 n_hold 时会保留排名更差的券
    held_set = set(current.index)
    held = [c for c in ranked if c in held_set and c in band]
    target = held[:n_hold]
    for c in ranked:
        if len(target) >= n_hold:
            break
        if c not in target:
            target.append(c)
    return pd.Series(1.0 / len(target), index=target) if target else pd.Series(dtype=float)


def _layered_weights(raw_score, eligible) -> pd.DataFrame:
    panel = pd.read_csv(DATA_DIR / "daily" / "double_low_panel.csv", dtype={"bond_code": str}, parse_dates=["date"])
    idx, cols = raw_score.index, raw_score.columns
    field = {
        c: panel.pivot_table(index="date", columns="bond_code", values=c).reindex(index=idx, columns=cols)
        for c in ["bond_price", "premium_em_pct", "conv_value_em", "bond_floor"]
    }
    return _layered_weights_buffered(raw_score, eligible, field)


def _target_from_weights(weights: pd.DataFrame, d: pd.Timestamp) -> pd.Series:
    return weights.loc[d][weights.loc[d] > 0].sort_values(ascending=False)


def _trend_exposure(d: pd.Timestamp) -> float:
    bench = load_cbond_index()
    if bench is None:
        return 1.0
    calendar = bench.index[bench.index <= d]
    if len(calendar) == 0:
        return 1.0
    exp = exposure_from_trend(bench, calendar, ma_window=60, low_exposure=0.70)
    return float(exp.iloc[-1])


def _vol_target_exposure(d: pd.Timestamp, raw_score: pd.DataFrame, open_wide: pd.DataFrame,
                         close_wide: pd.DataFrame, eligible: pd.DataFrame, weights: pd.DataFrame,
                         target_vol: float, floor: float) -> float:
    result = run_backtest(raw_score, open_wide, close_wide, n_hold=20, freq="W", cost_bps=20.0,
                          eligible_wide=eligible, target_weight_wide=weights, end=str(d.date()))
    ret = result.nav.pct_change()
    vol20 = ret.rolling(20, min_periods=10).std() * (TRADING_DAYS ** 0.5)
    exposure = (target_vol / vol20).clip(lower=floor, upper=1.0).shift(1).fillna(1.0)
    return float(exposure.reindex(result.nav.index).loc[d])


def _orders(target: pd.Series, current: pd.Series, panel: pd.DataFrame, capital: float,
            strategy: str, signal_date: pd.Timestamp,
            order_revision: str = "") -> pd.DataFrame:
    idx = sorted(set(target.index) | set(current.index))
    rows = []
    for code in idx:
        tw = float(target.get(code, 0.0))
        cw = float(current.get(code, 0.0))
        diff = tw - cw
        row = _describe(code, panel)
        planned_price = row.get("price", "")
        row.update({
            "signal_date": signal_date.date().isoformat(),
            "strategy": strategy,
            "order_id": f"{signal_date.date().isoformat()}_{strategy}_{code}"
                        f"{'_' + order_revision if order_revision else ''}",
            "current_weight": round(cw, 6),
            "target_weight": round(tw, 6),
            "trade_weight": round(diff, 6),
            "trade_amount": round(diff * capital, 2),
            "planned_price": planned_price,
            "planned_amount": round(abs(diff) * capital, 2),
            "action": "BUY" if diff > 0.002 else "SELL" if diff < -0.002 else "HOLD",
        })
        rows.append(row)
    cols = ["order_id", "signal_date", "strategy", "bond_code", "bond_name", "action",
            "current_weight", "target_weight", "trade_weight", "trade_amount",
            "planned_price", "planned_amount", "price", "premium_pct", "conv_value",
            "rating", "maturity_date"]
    if not rows:
        # 空仓+无候选（如 --fresh-start 且当日无合格券）：返回带列的空表，
        # 不能让 sort_values 在无列 DataFrame 上 KeyError 崩掉整个流程
        return pd.DataFrame(columns=cols)
    out = pd.DataFrame(rows).sort_values(["action", "trade_weight"], ascending=[True, False])
    return out[[c for c in cols if c in out.columns]]


def _trade_template(orders: pd.DataFrame, signal_date: pd.Timestamp, strategy: str) -> pd.DataFrame:
    todo = orders[orders["action"].isin(["BUY", "SELL"])].copy()
    rows = []
    for _, r in todo.iterrows():
        rows.append({
            "order_id": r["order_id"],
            "signal_date": signal_date.date().isoformat(),
            "execution_date": "",
            "strategy": strategy,
            "bond_code": r["bond_code"],
            "bond_name": r.get("bond_name", ""),
            "action": r["action"],
            "planned_price": r.get("planned_price", ""),
            "actual_price": "",
            "planned_amount": r.get("planned_amount", ""),
            "actual_amount": "",
            "status": "PLANNED",
            "reason": "",
            "slippage_bp": "",
            "notes": "",
        })
    return pd.DataFrame(rows, columns=TRADE_COLUMNS)


def _plot_signal(out_dir: Path, strategy: str, orders: pd.DataFrame, candidates: pd.DataFrame) -> dict[str, Path]:
    charts: dict[str, Path] = {}
    if not candidates.empty and "double_low" in candidates.columns:
        top = candidates.head(20).copy()
        labels = top["bond_code"].astype(str)
        fig, ax = plt.subplots(figsize=(9.0, 4.8))
        ax.bar(range(len(top)), pd.to_numeric(top["double_low"], errors="coerce"), color="#2563eb")
        ax.set_title(f"{strategy}: Top Candidate Double-Low Scores")
        ax.set_ylabel("double_low")
        ax.set_xticks(range(len(top)), labels, rotation=60, ha="right", fontsize=8)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        path = out_dir / "candidate_scores.png"
        fig.savefig(path, dpi=140)
        plt.close(fig)
        charts["candidate_scores"] = path

    held = orders[pd.to_numeric(orders["target_weight"], errors="coerce") > 0].copy()
    if not held.empty:
        held = held.sort_values("target_weight", ascending=False)
        labels = held["bond_code"].astype(str)
        fig, ax = plt.subplots(figsize=(9.0, 4.8))
        ax.bar(range(len(held)), pd.to_numeric(held["target_weight"], errors="coerce") * 100, color="#16a34a")
        ax.set_title(f"{strategy}: Target Weights")
        ax.set_ylabel("weight %")
        ax.set_xticks(range(len(held)), labels, rotation=60, ha="right", fontsize=8)
        ax.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        path = out_dir / "target_weights.png"
        fig.savefig(path, dpi=140)
        plt.close(fig)
        charts["target_weights"] = path
    return charts


def _candidates(raw_score, eligible, d: pd.Timestamp, panel: pd.DataFrame, n: int = 50) -> pd.DataFrame:
    ok = eligible.loc[d].fillna(False).astype(bool)
    ranked = raw_score.loc[d][ok].dropna().sort_values().head(n)
    rows = []
    for rank, (code, score) in enumerate(ranked.items(), 1):
        row = _describe(code, panel)
        row.update({"rank": rank, "double_low": round(float(score), 4)})
        rows.append(row)
    return pd.DataFrame(rows)


def _describe(code: str, panel: pd.DataFrame) -> dict:
    if code in panel.index:
        r = panel.loc[code]
        return {
            "bond_code": code,
            "bond_name": r.get("bond_name", ""),
            "price": r.get("bond_price", ""),
            "premium_pct": r.get("premium_em_pct", ""),
            "conv_value": r.get("conv_value_em", ""),
            "rating": r.get("rating", ""),
            "maturity_date": r.get("maturity_date", ""),
        }
    return {"bond_code": code, "bond_name": "", "price": "", "premium_pct": "", "conv_value": "",
            "rating": "", "maturity_date": ""}


def _write_summary(path: Path, strategy: str, note: str, signal_date: pd.Timestamp,
                   cash_weight: float, orders: pd.DataFrame, candidates: pd.DataFrame,
                   charts: dict[str, Path]) -> None:
    lines = [f"# 模拟盘信号：{strategy}\n"]
    lines.append(f"信号日期：{signal_date.date()}")
    lines.append(f"策略说明：{note}")
    lines.append(f"目标现金仓位：{cash_weight:.2%}\n")
    lines.append("## 调仓摘要")
    lines.append(f"- 买入/加仓：{int((orders['action'] == 'BUY').sum())} 条")
    lines.append(f"- 卖出/减仓：{int((orders['action'] == 'SELL').sum())} 条")
    lines.append(f"- 保持：{int((orders['action'] == 'HOLD').sum())} 条\n")
    lines.append("## 前十候选")
    lines.append(candidates.head(10).to_markdown(index=False))
    if charts:
        lines.append("\n## 图表")
        for name, chart_path in charts.items():
            lines.append(f"- {name}: `{chart_path}`")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--strategy", default="baseline_buffer",
                        choices=["baseline_buffer", "layered_ma60", "layered_vol18_floor70",
                                 "rp_three", "dl_dv_blend"])
    parser.add_argument("--capital", default=100_000.0, type=float)
    parser.add_argument("--date", default=None)
    parser.add_argument("--fresh-start", action="store_true",
                        help="首日开跑时忽略既有 positions.csv，按空仓生成建仓订单。")
    parser.add_argument("--regenerate", action="store_true",
                        help="同一信号日已有订单时强制重出（默认跳过：一个信号日只调仓一次）。")
    parser.add_argument("--weekly-only", action="store_true",
                        help="只使用每周最后交易日信号，与正式主策略调仓频率一致。")
    parser.add_argument("--no-live-risk-guard", action="store_true",
                        help="仅供历史复现实验；当前纸面执行不得关闭强赎守门。")
    args = parser.parse_args()
    run(strategy=args.strategy, capital=args.capital, date=args.date,
        fresh_start=args.fresh_start, regenerate=args.regenerate,
        weekly_only=args.weekly_only, live_risk_guard=not args.no_live_risk_guard)


if __name__ == "__main__":
    main()
