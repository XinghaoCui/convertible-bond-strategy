"""Read and validate strategy-independent corporate-action history."""
from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

import pandas as pd

from src.data.fetch_corporate_action_history import (
    EVENT_COLUMNS,
    EVENT_HISTORY_PATH,
    HISTORY_COVERAGE_PATH,
    HISTORY_QUERY_VERSION,
)

FORMAL_EXIT_TYPES = {"OFFICIAL_REDEEM", "OFFICIAL_MATURITY_REDEMPTION"}


def _read_state(path: Path) -> dict:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError) as exc:
        raise RuntimeError("缺少历史公司行为连续覆盖状态") from exc
    if not isinstance(value, dict):
        raise RuntimeError("历史公司行为覆盖状态格式错误")
    return value


def load_history(path: Path = EVENT_HISTORY_PATH, *, require_complete: bool = False,
                 start: str | dt.date | pd.Timestamp | None = None,
                 through: str | dt.date | pd.Timestamp | None = None,
                 coverage_path: Path = HISTORY_COVERAGE_PATH) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"缺少历史公司行为事件表：{path}")
    events = pd.read_csv(path, dtype=str).reindex(columns=EVENT_COLUMNS).fillna("")
    events["bond_code"] = events["bond_code"].astype(str).str.zfill(6)
    if require_complete:
        state = _read_state(Path(coverage_path))
        if (state.get("query_version") != HISTORY_QUERY_VERSION
                or state.get("complete") is not True):
            raise RuntimeError("历史公司行为公告尚未完整回补，拒绝启动事件回测")
        try:
            coverage_start = dt.date.fromisoformat(str(state["coverage_start"]))
            covered_through = dt.date.fromisoformat(str(state["covered_through"]))
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError("历史公司行为覆盖区间无效") from exc
        if coverage_start > covered_through:
            raise RuntimeError("历史公司行为覆盖区间倒置")
        if start is not None:
            target_start = pd.Timestamp(start).date()
            if coverage_start > target_start:
                raise RuntimeError(
                    f"历史公司行为从 {coverage_start} 才开始，未覆盖回测起点 {target_start}"
                )
        if through is not None:
            target = pd.Timestamp(through).date()
            if covered_through < target:
                raise RuntimeError(
                    f"历史公司行为只覆盖到 {covered_through}，未覆盖回测末日 {target}"
                )
    return events


def executable_actions(events: pd.DataFrame) -> pd.DataFrame:
    """Return strict formal exits; ambiguous or multi-bond documents stay audit-only."""
    if events.empty:
        return pd.DataFrame(columns=EVENT_COLUMNS)
    out = events.copy().reindex(columns=EVENT_COLUMNS).fillna("")
    out["bond_code"] = out["bond_code"].astype(str).str.zfill(6)
    out["known_at"] = pd.to_datetime(out["known_at"], errors="coerce")
    valid = (
        out["status"].eq("ACTIVE")
        & out["match_state"].eq("MATCHED")
        & out["action"].eq("EXIT_BLOCK_BUY")
        & out["event_type"].isin(FORMAL_EXIT_TYPES)
        & out["event_stage"].ne("RESULT")
        & out["bond_code"].str.fullmatch(r"\d{6}")
        & out["known_at"].notna()
    )
    out = out[valid].copy()
    if out.empty:
        return out
    # One official document cannot be executable for multiple bond identities.
    ids = out["announcement_id"].astype(str)
    conflicted_ids = set(
        out[ids.ne("")].groupby("announcement_id")["bond_code"].nunique()
        .loc[lambda s: s.gt(1)].index
    )
    out = out[~out["announcement_id"].isin(conflicted_ids)]
    # The first formal decision is the point-in-time exit signal; later reminders
    # are evidence updates, not new trades.
    out = out.sort_values(["known_at", "event_id"]).drop_duplicates(
        "bond_code", keep="first"
    )
    out["known_at"] = out["known_at"].dt.normalize()
    return out


def apply_permanent_blocks(eligible: pd.DataFrame,
                           actions: pd.DataFrame) -> pd.DataFrame:
    """Block formal redemption/maturity names from their public date onward."""
    out = eligible.copy()
    for _, event in executable_actions(actions).iterrows():
        code = str(event["bond_code"])
        if code in out.columns:
            out.loc[out.index >= pd.Timestamp(event["known_at"]), code] = False
    return out


def coverage_summary(events: pd.DataFrame | None = None,
                     coverage_path: Path = HISTORY_COVERAGE_PATH) -> dict:
    state = _read_state(Path(coverage_path))
    out = {
        "coverage_start": state.get("coverage_start"),
        "covered_through": state.get("covered_through"),
        "complete": state.get("complete") is True,
        "query_version": state.get("query_version"),
        "keywords": state.get("keywords", []),
    }
    if events is not None:
        strict = executable_actions(events)
        out.update({
            "event_rows": int(len(events)),
            "formal_exit_bonds": int(strict["bond_code"].nunique()) if len(strict) else 0,
            "review_rows": int(events["status"].ne("ACTIVE").sum()) if "status" in events else 0,
        })
    return out
