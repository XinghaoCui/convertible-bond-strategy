"""Live-only strong-redemption guard for paper orders and dashboard display."""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.config import CB_UNIVERSE_DIR
from src.data.fetch_redemption_announcements import (
    GUARD_COLUMNS, GUARD_PATH, RISKY_JSL_STATUSES,
)


def load_guard(path: Path = GUARD_PATH) -> pd.DataFrame:
    if path.exists():
        guard = pd.read_csv(path, dtype={"bond_code": str, "stock_code": str})
        guard["bond_code"] = guard["bond_code"].astype(str).str.zfill(6)
        return guard.reindex(columns=GUARD_COLUMNS)

    # Safety fallback: the current Jisilu snapshot still blocks risky names when
    # official verification has not run yet. Missing both sources is a hard error.
    universe_path = CB_UNIVERSE_DIR / "cb_universe_latest.csv"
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
