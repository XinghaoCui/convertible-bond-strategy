"""自动记录纸面盘"真实成交价"：交易日 09:35 抓实时盘口写进 trades.csv。

用法（仓库根）：
    python -m src.paper_trading.auto_fills            # 自动判定模式并写台账
    python -m src.paper_trading.auto_fills --dry-run  # 只打印将记录什么，不写

配套 Windows 计划任务（每个交易日 09:35 自动跑），见 docs/paper_trading.md。

口径（诚实边界，写进每行 notes 供审计）：
    SPOT 模式（09:30~10:15 窗口内）：买单取卖一价、卖单取买一价（真实跨价差成交的
      保守口径），盘口缺失退回最新价。这是"当时真能成交的市场价"，不是真实回报单。
    OPEN 模式（当日窗口外，如机器迟开或补录）：取今日开盘价，与回测引擎的
      t+1 开盘成交纪律同口径，标签区分、不假装是 09:35 的价。
    t+1 纪律：只执行 signal_date < 今天 的待成交单，信号当日不执行。
    幂等：已写进 trades.csv 的 order_id 不会重复记录（复用 prepare_fills 去重），
      计划任务错过后重跑、一天跑多次都安全。
    没有报价的券跳过并警告，绝不硬造价格。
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
CALENDAR_PATH = DATA_DIR / "trade_calendar.csv"
CALENDAR_TTL_DAYS = 30


def _mode_for_time(now: dt.time) -> str | None:
    """返回取价模式：窗口内 SPOT、当日窗口后 OPEN、开盘前 None（不记）。"""
    if now < SPOT_WINDOW[0]:
        return None
    if now <= SPOT_WINDOW[1]:
        return "SPOT"
    return "OPEN"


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

    SPOT：买单吃卖一、卖单砸买一（保守口径，把跨价差算进滑点）；盘口缺失退最新价。
    OPEN：今开（与引擎 t+1 开盘成交同口径）。
    """
    if mode == "OPEN":
        price = _to_pos_float(quote.get("open"))
        return (price, "open") if price is not None else (None, "none")
    side = "sell" if str(action).upper() == "BUY" else "buy"
    price = _to_pos_float(quote.get(side))
    if price is not None:
        return price, ("ask" if side == "sell" else "bid")
    price = _to_pos_float(quote.get("trade"))
    return (price, "last") if price is not None else (None, "none")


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


def _fetch_quotes() -> dict[str, dict]:
    """抓新浪可转债实时表，转成 {6位代码: {buy/sell/trade/open/ticktime}}。"""
    import akshare as ak

    df = ak.bond_zh_hs_cov_spot()
    out: dict[str, dict] = {}
    for _, r in df.iterrows():
        code = normalize_bond_code(r.get("code", r.get("symbol", "")))
        out[code] = {k: r.get(k) for k in ("buy", "sell", "trade", "open", "volume", "ticktime")}
    return out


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


def run(dry_run: bool = False, now: dt.datetime | None = None) -> dict:
    now = now or dt.datetime.now()
    today = now.date()

    pending = gather_pending()
    todo = _executable(pending, today)
    realistic = None
    real_todo = pd.DataFrame()
    try:
        from src.paper_trading import realistic_account as realistic

        if realistic.is_initialized():
            real_todo = realistic.pending_orders(today)
    except Exception as exc:  # noqa: BLE001 - legacy evidence journal remains available
        print(f"[auto_fills] 现实账户读取失败，继续旧台账：{exc!r}")
        realistic = None

    if todo.empty and real_todo.empty:
        print("[auto_fills] 没有可执行的待成交单（未到下一交易日或全部已记录），退出")
        return {"committed": 0, "realistic": {"fills": 0}, "reason": "no_pending"}

    calendar = _load_calendar()
    if calendar is None:
        print("[auto_fills] 警告：无交易日历，退化为工作日判断")
    if not _is_trading_day(today, calendar):
        print(f"[auto_fills] {today} 非交易日，退出")
        return {"committed": 0, "reason": "not_trading_day"}

    mode = _mode_for_time(now.time())
    if mode is None:
        print(f"[auto_fills] 当前 {now.time():%H:%M} 在开盘前，不记录，退出")
        return {"committed": 0, "reason": "before_open"}

    quotes = _fetch_quotes()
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
        real_result = realistic.execute_pending(quotes, mode, today)
        print(f"[auto_fills] 现实账户成交 {real_result['fills']} 笔，"
              f"待重试 {real_result['remaining']} 笔，失败 {real_result['failed']} 笔")
    if committed:
        print(f"[auto_fills] 旧证据台账已并入 {TRADES_PATH}：{committed} 行")
    if not committed and not real_result.get("fills"):
        print("[auto_fills] 本次没有可成交订单；原因已保留在现实账户待成交台账")
    return {"committed": committed, "mode": mode, "missing": missing,
            "realistic": real_result}

def main() -> None:
    parser = argparse.ArgumentParser(description="交易日自动记录纸面盘成交价（真实盘口/今开）")
    parser.add_argument("--dry-run", action="store_true", help="只打印将记录什么，不写台账")
    args = parser.parse_args()
    run(dry_run=args.dry_run)


if __name__ == "__main__":
    main()
