"""Live-only strong-redemption guard for paper orders and dashboard display."""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pandas as pd

from src.data.fetch_redemption_announcements import (
    COVERAGE_STATE_PATH, GUARD_COLUMNS, GUARD_PATH, QUERY_VERSION,
    RISKY_JSL_STATUSES, UNIVERSE_PATH,
)


def _require_fresh_sources(as_of: dt.date, coverage_path: Path,
                           universe_path: Path) -> None:
    try:
        state = json.loads(coverage_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError) as exc:
        raise RuntimeError("缺少可验证的巨潮全市场公告覆盖状态，实盘信号停止") from exc
    if (not isinstance(state, dict) or state.get("complete") is not True
            or state.get("query_version") != QUERY_VERSION):
        raise RuntimeError("巨潮全市场公告覆盖未更新到当天，实盘信号停止")
    try:
        coverage_start = dt.date.fromisoformat(str(state["coverage_start"]))
        covered_through = dt.date.fromisoformat(str(state["covered_through"]))
        checked_at = pd.to_datetime(state["checked_at"], errors="raise")
    except (KeyError, TypeError, ValueError) as exc:
        raise RuntimeError("巨潮全市场公告覆盖状态不完整，实盘信号停止") from exc
    if (coverage_start > covered_through or covered_through != as_of
            or checked_at.date() != as_of):
        raise RuntimeError("巨潮全市场公告覆盖未更新到当天，实盘信号停止")
    if not universe_path.exists():
        raise RuntimeError("缺少当天集思录全市场快照，实盘信号停止")
    try:
        universe = pd.read_csv(universe_path, usecols=["snapshot_date"])
        latest = pd.to_datetime(universe["snapshot_date"], errors="coerce").max()
    except (OSError, ValueError, pd.errors.ParserError) as exc:
        raise RuntimeError("集思录全市场快照日期无法核验，实盘信号停止") from exc
    if pd.isna(latest) or latest.date() != as_of:
        raise RuntimeError("集思录全市场快照未更新到当天，实盘信号停止")


def load_guard(path: Path = GUARD_PATH, *, require_fresh: bool = False,
               as_of: dt.date | None = None,
               coverage_path: Path = COVERAGE_STATE_PATH,
               universe_path: Path = UNIVERSE_PATH) -> pd.DataFrame:
    path = Path(path)
    if require_fresh:
        _require_fresh_sources(
            as_of or dt.date.today(), Path(coverage_path), Path(universe_path),
        )
    if path.exists():
        guard = pd.read_csv(path, dtype={"bond_code": str, "stock_code": str})
        guard["bond_code"] = guard["bond_code"].astype(str).str.zfill(6)
        return guard.reindex(columns=GUARD_COLUMNS)

    # Safety fallback: the current Jisilu snapshot still blocks risky names when
    # official verification has not run yet. Missing both sources is a hard error.
    universe_path = Path(universe_path)
    if not universe_path.exists():
        raise RuntimeError("缺少强赎守门缓存和当前可转债快照，不能安全生成实盘候选")
    universe = pd.read_csv(universe_path, dtype={"bond_code": str, "stock_code": str})
    if "redeem_status" not in universe:
        raise RuntimeError("当前可转债快照没有 redeem_status，不能安全生成实盘候选")
    risky = universe[universe["redeem_status"].fillna("").astype(str).str.strip().isin(RISKY_JSL_STATUSES)]
    out = pd.DataFrame({
        "bond_code": risky["bond_code"].astype(str).str.zfill(6),
        "bond_name": risky.get("bond_name", ""),
        "stock_code": risky.get("stock_code", "").astype(str).str.zfill(6),
        "stock_name": risky.get("stock_name", ""),
        "jsl_status": risky["redeem_status"],
        "risk_action": "EXIT_BLOCK_BUY",
        "official_status": "UNKNOWN",
        "announcement_date": "",
        "announcement_title": "",
        "announcement_url": "",
        "last_trade_date": risky.get("last_trade_date", ""),
        "verification_state": "SNAPSHOT_ONLY",
        "verified_at": "",
        "reason": risky["redeem_status"].map(lambda x: f"集思录当前状态为“{x}”，官方缓存缺失，按预警从严处理"),
    })
    return out.reindex(columns=GUARD_COLUMNS)


def blocked_codes(guard: pd.DataFrame) -> set[str]:
    if guard.empty:
        return set()
    blocked = guard[guard["risk_action"].eq("EXIT_BLOCK_BUY")]
    return set(blocked["bond_code"].astype(str).str.zfill(6))


def apply_to_eligibility(eligible: pd.DataFrame, signal_date: pd.Timestamp,
                         guard: pd.DataFrame) -> pd.DataFrame:
    out = eligible.copy()
    codes = list(blocked_codes(guard) & set(map(str, out.columns)))
    if signal_date in out.index and codes:
        out.loc[signal_date, codes] = False
    return out


def apply_to_target(target: pd.Series, guard: pd.DataFrame) -> pd.Series:
    out = target.copy()
    for code in blocked_codes(guard):
        if code in out.index:
            out.loc[code] = 0.0
    return out[out > 0]


def enrich(frame: pd.DataFrame, guard: pd.DataFrame) -> pd.DataFrame:
    if frame.empty or "bond_code" not in frame:
        return frame
    meta = guard.rename(columns={
        "jsl_status": "redeem_status", "risk_action": "redemption_action",
        "reason": "redemption_reason",
    })
    keep = ["bond_code", "redeem_status", "redemption_action", "official_status",
            "announcement_date", "announcement_title", "announcement_url",
            "last_trade_date", "verification_state", "redemption_reason"]
    out = frame.copy()
    out["bond_code"] = out["bond_code"].astype(str).str.zfill(6)
    return out.merge(meta[keep], on="bond_code", how="left")
