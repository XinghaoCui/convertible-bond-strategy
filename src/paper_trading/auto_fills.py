"""自动记录纸面盘"真实成交价"：交易日 09:35 抓实时盘口写进 trades.csv。

用法（仓库根）：
    python -m src.paper_trading.auto_fills            # 自动判定模式并写台账
    python -m src.paper_trading.auto_fills --dry-run  # 只打印将记录什么，不写

配套 Windows 计划任务（每个交易日 09:35 自动跑），见 docs/paper_trading.md。

口径（诚实边界，写进每行 notes 供审计）：
    SPOT 模式（09:30~10:15 窗口内）：买单只能取卖一价、卖单只能取买一价（真实跨价差成交的
      保守口径）；盘口缺失、买卖盘交叉或报价陈旧都不成交，不再退回最新成交价。
    自动任务只在 SPOT 窗口成交。错过窗口就留单等待下一交易日，不用收盘后可见的
      今日开盘价倒填成交，也不拿日终成交量替早盘订单证明容量。
    t+1 纪律：只执行 signal_date < 今天 的待成交单，信号当日不执行。
    幂等：已写进 trades.csv 的 order_id 不会重复记录（复用 prepare_fills 去重），
      计划任务错过后重跑、一天跑多次都安全。
    没有报价的券跳过并警告，绝不硬造价格。
    盘口新鲜度护栏（SPOT 模式）：spot 的 ticktime 只有时分秒无日期，对停牌/退市券会
      返回上一交易日残留快照。ticktime 缺失/无法解析、晚于当前运行时刻、早于 09:25
      集合竞价出价，或距离运行时刻超过 5 分钟，都判为陈旧，剔除不成交。
"""
from __future__ import annotations

import argparse
import datetime as dt
from pathlib import Path

import pandas as pd

from src.config import DATA_DIR
from src.data.schema import normalize_bond_code
from src.paper_trading.generate_signals import TRADE_COLUMNS, TRADES_PATH
from src.paper_trading.prepare_fills import commit_fills, gather_pending

# 实时盘口窗口：计划任务 09:35 触发；迟到 10:15 以内仍算"执行时点附近"
SPOT_WINDOW = (dt.time(9, 30), dt.time(10, 15))
# 集合竞价出开盘价的时刻：正常交易的券当日 ticktime 不应早于此
AUCTION_OPEN = dt.time(9, 25)
MAX_QUOTE_AGE = dt.timedelta(minutes=5)
CALENDAR_PATH = DATA_DIR / "trade_calendar.csv"
CALENDAR_TTL_DAYS = 30


def _mode_for_time(now: dt.time) -> str | None:
    """Only record verifiable live quotes inside the configured SPOT window."""
    if now < SPOT_WINDOW[0]:
        return None
    if now <= SPOT_WINDOW[1]:
        return "SPOT"
    return None


def _refresh_execution_guard() -> pd.DataFrame:
    """Refresh both risk sources, without letting a JSL failure suppress CNInfo."""
    from src.data.fetch_cb_list import fetch_and_check
    from src.data.fetch_redemption_announcements import run as refresh_announcements

    errors = []
    try:
        fetch_and_check()
    except Exception as exc:  # noqa: BLE001 - official discovery remains independently useful
        errors.append(("JSL", exc))
    guard = None
    try:
        guard = refresh_announcements()
    except Exception as exc:  # noqa: BLE001 - caller applies the fail-closed buy policy
        errors.append(("CNInfo", exc))
    if errors:
        detail = "; ".join(f"{source}={error!r}" for source, error in errors)
        raise RuntimeError(f"强赎刷新未完整成功：{detail}")
    return guard


def _validated_guard(frame: pd.DataFrame) -> pd.DataFrame:
    """Reject malformed refresh results so an upstream bug cannot enable buys."""
    if not isinstance(frame, pd.DataFrame):
        raise RuntimeError("强赎守门刷新未返回表格")
    missing = {"bond_code", "risk_action"} - set(frame.columns)
    if missing:
        raise RuntimeError(f"强赎守门缺少字段：{sorted(missing)}")
    return frame


def _execution_blocked_codes(guard: pd.DataFrame, refresh_ok: bool) -> set[str]:
    """Treat stale allow evidence as blocked when this execution refresh failed."""
    from src.paper_trading.redemption_guard import blocked_codes

    blocked = blocked_codes(guard)
    if refresh_ok or guard.empty or "risk_action" not in guard:
        return blocked
    stale_allows = guard[guard["risk_action"].eq("ALLOW_OFFICIAL_NO_REDEEM")]
    if "bond_code" in stale_allows:
        blocked |= set(stale_allows["bond_code"].astype(str).str.zfill(6))
    return blocked


def _guard_with_effective_blocks(guard: pd.DataFrame, blocked: set[str]) -> pd.DataFrame:
    """Return the exact guard view shared by cancellation, staging, and fills."""
    out = guard.copy()
    if out.empty or not {"bond_code", "risk_action"}.issubset(out.columns):
        return out
    codes = out["bond_code"].astype(str).str.zfill(6)
    out.loc[codes.isin(blocked), "risk_action"] = "EXIT_BLOCK_BUY"
    return out


def _executable(pending: pd.DataFrame, today: dt.date) -> pd.DataFrame:
    """t+1 纪律：只留 signal_date 严格早于今天的待成交单。"""
    if pending.empty:
        return pending
    sd = pd.to_datetime(pending["signal_date"], errors="coerce").dt.date
    return pending[sd < today].reset_index(drop=True)


def _to_pos_float(value) -> float | None:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if v > 0 else None


def _pick_price(action: str, quote: dict, mode: str) -> tuple[float | None, str]:
    """按模式和方向取价。返回 (价格或 None, 来源标签)。

    SPOT：买单吃卖一、卖单砸买一（保守口径，把跨价差算进滑点）；盘口缺失即不成交。
    OPEN：今开（与引擎 t+1 开盘成交同口径）。
    """
    if mode == "OPEN":
        price = _to_pos_float(quote.get("open"))
        return (price, "open") if price is not None else (None, "none")
    bid = _to_pos_float(quote.get("buy"))
    ask = _to_pos_float(quote.get("sell"))
    if bid is not None and ask is not None and bid >= ask:
        return None, "crossed_book"
    side = "sell" if str(action).upper() == "BUY" else "buy"
    price = _to_pos_float(quote.get(side))
    if price is not None:
        return price, ("ask" if side == "sell" else "bid")
    return None, "none"


def _build_fills(pending: pd.DataFrame, quotes: dict[str, dict], mode: str,
                 today: dt.date) -> tuple[pd.DataFrame, list[str]]:
    """把待成交单和报价拼成可入账的成交行；无可用报价的券跳过并返回其代码清单。"""
    rows, missing = [], []
    for _, r in pending.iterrows():
        code = normalize_bond_code(r["bond_code"])
        quote = quotes.get(code)
        if quote is None:
            missing.append(code)
            continue
        price, src = _pick_price(r["action"], quote, mode)
        if price is None:
            missing.append(code)
            continue
        if _to_pos_float(r.get("planned_price")) is None:
            missing.append(code)
            continue
        row = {c: r.get(c, "") for c in TRADE_COLUMNS}
        row.update({
            "execution_date": today.isoformat(),
            "actual_price": price,
            "actual_amount": r.get("planned_amount", ""),
            "status": "FILLED",
            "notes": f"AUTO_{mode}({src}@{quote.get('ticktime', '')})",
        })
        rows.append(row)
    return pd.DataFrame(rows, columns=TRADE_COLUMNS), missing


def _parse_ticktime(value) -> dt.time | None:
    """解析盘口时间戳 'HH:MM:SS'。无法解析返回 None。"""
    s = str(value).strip()
    if not s:
        return None
    try:
        return dt.datetime.strptime(s.split(".")[0], "%H:%M:%S").time()
    except (ValueError, TypeError):
        return None


def _quote_is_stale(quote: dict, mode: str, now: dt.time) -> bool:
    """SPOT 模式下判断这条盘口是不是陈旧残留快照，不能当今日成交价用。

    新浪 spot 的 ticktime 只有时分秒、没有日期；对停牌/无成交/退市券它会返回
    上一交易日的最后状态（买卖一常为 0、只剩昨收 trade）。用两条"物理上不可能是
    今日有效行情"的硬判据识别，几乎无误伤：
      - ticktime 晚于当前运行时刻：今天不可能已产生未来时间的成交 → 昨日残留；
      - ticktime 早于 09:25 集合竞价出价：今天连开盘竞价都没参与 → 停牌/无成交；
      - ticktime 距抓取完成时刻超过 5 分钟：盘口已经过旧，不足以代表当前可成交价格。
    OPEN 模式取今开、且补跑时刻本就晚于盘中，ticktime 判据不适用，一律不判陈旧。
    ticktime 缺失或无法解析时无法证明报价属于今天，SPOT 模式按陈旧报价拒绝。
    """
    if mode != "SPOT":
        return False
    tick = _parse_ticktime(quote.get("ticktime"))
    if tick is None:
        return True
    if tick > now or tick < AUCTION_OPEN:
        return True
    today = dt.date.today()
    age = dt.datetime.combine(today, now) - dt.datetime.combine(today, tick)
    return age > MAX_QUOTE_AGE


def _filter_fresh_quotes(quotes: dict[str, dict], mode: str,
                         now: dt.time) -> tuple[dict[str, dict], list[str]]:
    """剔除陈旧盘口，返回 (可用报价, 被剔除的代码清单)。护新旧两条成交线。"""
    fresh, stale = {}, []
    for code, quote in quotes.items():
        if _quote_is_stale(quote, mode, now):
            stale.append(code)
        else:
            fresh[code] = quote
    return fresh, stale


def _fetch_quotes(fetcher=None) -> dict[str, dict]:
    """抓新浪可转债实时表，转成 {6位代码: {buy/sell/trade/open/ticktime}}。"""
    if fetcher is None:
        import akshare as ak

        fetcher = ak.bond_zh_hs_cov_spot
    from src.data.daily import _retry

    df = _retry(fetcher, "可转债实时盘口")
    out: dict[str, dict] = {}
    for _, r in df.iterrows():
        code = normalize_bond_code(r.get("code", r.get("symbol", "")))
        out[code] = {k: r.get(k) for k in ("buy", "sell", "trade", "open", "volume", "ticktime")}
    return out


def repair_last_fallback_trades(trades_path: Path = TRADES_PATH) -> int:
    """把旧 AUTO_SPOT(last@...) 成交改成 REVIEW_ONLY；它们没有可验证盘口。"""
    if not trades_path.exists():
        return 0
    trades = pd.read_csv(trades_path, dtype=str).reindex(columns=TRADE_COLUMNS).fillna("")
    mask = (
        trades["status"].astype(str).str.upper().eq("FILLED")
        & trades["notes"].astype(str).str.contains(r"AUTO_SPOT\(last@", regex=True, na=False)
    )
    if not mask.any():
        return 0
    empty_reason = trades.loc[mask, "reason"].astype(str).str.len().eq(0)
    reason_index = empty_reason[empty_reason].index
    trades.loc[reason_index, "reason"] = "spot_last_fallback_not_executable"
    trades.loc[mask, "status"] = "REVIEW_ONLY"
    trades.loc[mask, "notes"] = trades.loc[mask, "notes"].astype(str) + "|REPAIRED_NO_BOOK"
    tmp = trades_path.with_suffix(".tmp")
    trades.to_csv(tmp, index=False, encoding="utf-8-sig")
    tmp.replace(trades_path)
    return int(mask.sum())


def _is_trading_day(today: dt.date, trade_dates: set[dt.date] | None) -> bool:
    """交易日判定；日历不可得时退化为工作日判断（调用方需警告）。"""
    if trade_dates:
        return today in trade_dates
    return today.weekday() < 5


def _load_calendar() -> set[dt.date] | None:
    """交易日历：本地缓存 mtime TTL 30 天，过期重抓；失败退回旧缓存；全无返回 None。"""
    fresh = (CALENDAR_PATH.exists() and
             (dt.datetime.now() - dt.datetime.fromtimestamp(CALENDAR_PATH.stat().st_mtime)).days
             < CALENDAR_TTL_DAYS)
    if not fresh:
        try:
            import akshare as ak

            df = ak.tool_trade_date_hist_sina()
            tmp = CALENDAR_PATH.with_suffix(".tmp")
            df.to_csv(tmp, index=False, encoding="utf-8-sig")
            tmp.replace(CALENDAR_PATH)
        except Exception as exc:  # noqa: BLE001 - 失败不落盘，退回旧缓存
            print(f"[auto_fills] 警告：交易日历重抓失败（{exc!r}），退回旧缓存")
    if not CALENDAR_PATH.exists():
        return None
    try:
        df = pd.read_csv(CALENDAR_PATH)
        col = "trade_date" if "trade_date" in df.columns else df.columns[0]
        return set(pd.to_datetime(df[col], errors="coerce").dt.date.dropna())
    except Exception:  # noqa: BLE001
        return None


def run(dry_run: bool = False, now: dt.datetime | None = None,
        risk_refresher=None) -> dict:
    supplied_now = now is not None
    now = now or dt.datetime.now()
    today = now.date()

    calendar = _load_calendar()
    if calendar is None:
        print("[auto_fills] 警告：无交易日历，退化为工作日判断")
    if not _is_trading_day(today, calendar):
        print(f"[auto_fills] {today} 非交易日，退出")
        return {"committed": 0, "reason": "not_trading_day"}

    mode = _mode_for_time(now.time())
    if mode is None:
        reason = "before_open" if now.time() < SPOT_WINDOW[0] else "outside_spot_window"
        print(f"[auto_fills] 当前 {now.time():%H:%M} 不在可验证实时窗口，不倒填今开，退出")
        return {"committed": 0, "reason": reason}

    from src.paper_trading.redemption_guard import load_guard

    refresh_ok = True
    guard = pd.DataFrame()
    if dry_run:
        try:
            guard = _validated_guard(load_guard())
        except Exception as exc:  # noqa: BLE001 - dry-run must not mutate or fabricate safety state
            refresh_ok = False
            print(f"[auto_fills] --dry-run 无法读取强赎守门，买单按暂停预览：{exc!r}")
    else:
        try:
            guard = (risk_refresher or _refresh_execution_guard)()
            if guard is None:
                guard = load_guard()
            guard = _validated_guard(guard)
        except Exception as exc:  # noqa: BLE001 - fail closed for buys, keep sells executable
            refresh_ok = False
            print(f"[auto_fills] 强赎守门刷新失败，暂停全部买单、卖单继续：{exc!r}")
            try:
                guard = _validated_guard(load_guard())
            except Exception:
                guard = pd.DataFrame()
    blocked = _execution_blocked_codes(guard, refresh_ok)
    effective_guard = _guard_with_effective_blocks(guard, blocked)

    realistic = None
    try:
        from src.paper_trading import realistic_account as realistic

        if realistic.is_initialized() and not dry_run:
            reconciled = realistic.enforce_redemption_guard(
                effective_guard, today, fresh=refresh_ok,
            )
            if any(reconciled.values()):
                print(f"[auto_fills] 强赎执行边界已同步：{reconciled}")
    except Exception as exc:  # noqa: BLE001 - legacy evidence journal remains available
        print(f"[auto_fills] 现实账户强赎同步失败，继续旧台账且暂停买入：{exc!r}")
        realistic = None
        refresh_ok = False

    pending = gather_pending()
    todo = _executable(pending, today)
    if not todo.empty:
        codes = todo["bond_code"].astype(str).str.zfill(6)
        blocked_buy = todo["action"].astype(str).str.upper().eq("BUY") & codes.isin(blocked)
        if blocked_buy.any():
            print(f"[auto_fills] 强赎守门取消旧台账买单 {int(blocked_buy.sum())} 笔")
        todo = todo[~blocked_buy]
        if not refresh_ok:
            todo = todo[~todo["action"].astype(str).str.upper().eq("BUY")]

    real_todo = pd.DataFrame()
    if realistic is not None and realistic.is_initialized():
        real_todo = realistic.pending_orders(today)

    if todo.empty and real_todo.empty:
        print("[auto_fills] 没有可执行的待成交单（未到下一交易日或全部已记录），退出")
        return {"committed": 0, "realistic": {"fills": 0}, "reason": "no_pending",
                "risk_refresh_ok": refresh_ok}

    quotes = _fetch_quotes()
    raw_quote_count = len(quotes)
    quote_clock = now.time() if supplied_now else dt.datetime.now().time()
    quotes, stale = _filter_fresh_quotes(quotes, mode, quote_clock)
    if stale:
        print(f"[auto_fills] 剔除 {len(stale)} 只陈旧盘口（ticktime 非今日有效行情，"
              f"停牌/无成交/退市残留），不当今日成交价：{stale}")
    if raw_quote_count and not quotes:
        print("[auto_fills] 行情源本次返回的盘口全部陈旧，暂停成交，不消耗订单尝试次数")
        return {
            "committed": 0,
            "mode": mode,
            "reason": "quote_source_stale",
            "stale_quotes": len(stale),
            "realistic": {"fills": 0, "remaining": len(real_todo), "failed": 0},
            "risk_refresh_ok": refresh_ok,
        }
    fills, missing = _build_fills(todo, quotes, mode, today) if not todo.empty else (
        pd.DataFrame(columns=TRADE_COLUMNS), []
    )
    if missing:
        print(f"[auto_fills] 警告：{len(missing)} 只券无可用报价被跳过（留待下次或手工补）：{missing}")

    if not fills.empty:
        slip = (pd.to_numeric(fills["actual_price"]) - pd.to_numeric(fills["planned_price"])
                ) / pd.to_numeric(fills["planned_price"]) * 10000
        sign = fills["action"].astype(str).str.upper().map({"SELL": -1}).fillna(1)
        adverse = (slip * sign).round(1)
        print(f"[auto_fills] 模式={mode} 旧台账待记 {len(fills)} 笔，不利滑点中位 "
              f"{adverse.median():.1f}bp / 均值 {adverse.mean():.1f}bp")

    if dry_run:
        if not fills.empty:
            cols = ["order_id", "action", "planned_price", "actual_price", "notes"]
            print(fills[cols].to_string(index=False))
        print(f"[auto_fills] --dry-run：旧台账 {len(fills)} 笔，现实账户 {len(real_todo)} 笔，均未写入")
        return {"committed": 0, "reason": "dry_run", "would_commit": len(fills),
                "would_execute_realistic": len(real_todo)}

    committed = commit_fills(fills, trades_path=TRADES_PATH) if not fills.empty else 0
    real_result = {"fills": 0, "remaining": len(real_todo), "failed": 0}
    if realistic is not None and not real_todo.empty:
        real_result = realistic.execute_pending(
            quotes, mode, today, persistent_exit_codes=blocked, allow_buys=refresh_ok,
        )
        print(f"[auto_fills] 现实账户成交 {real_result['fills']} 笔，"
              f"待重试 {real_result['remaining']} 笔，失败 {real_result['failed']} 笔")
    if committed:
        print(f"[auto_fills] 旧证据台账已并入 {TRADES_PATH}：{committed} 行")
    if not committed and not real_result.get("fills"):
        print("[auto_fills] 本次没有可成交订单；原因已保留在现实账户待成交台账")
    return {"committed": committed, "mode": mode, "missing": missing,
            "realistic": real_result, "risk_refresh_ok": refresh_ok}

def main() -> None:
    parser = argparse.ArgumentParser(description="交易日实时窗口记录纸面盘成交价（不倒填今开）")
    parser.add_argument("--dry-run", action="store_true", help="只打印将记录什么，不写台账")
    parser.add_argument("--repair-last-fallback", action="store_true",
                        help="把旧 AUTO_SPOT(last@...) 成交改成 REVIEW_ONLY")
    args = parser.parse_args()
    if args.repair_last_fallback:
        print({"repaired": repair_last_fallback_trades()})
        return
    run(dry_run=args.dry_run)


if __name__ == "__main__":
    main()
