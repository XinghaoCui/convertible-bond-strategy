"""Executable paper-account weekly NAV and interval P&L.

This module is deliberately independent from the legacy target-weight P&L.
Historical values come only from ``nav_realistic.csv``.  The other executable
sidecars are used to validate the latest actual state, explain fills and
corporate-action cash changes, and disclose open orders.  Pending shares are
instructions, never assets.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

from src.config import DATA_DIR
from src.paper_trading.realistic_account import (
    EVIDENCE_CLASSES,
    EVIDENCE_LIVE_PROXY,
    EVIDENCE_RECONSTRUCTION,
    EVIDENCE_UNCLASSIFIED,
    classify_fill_evidence,
)

PAPER_DIR = DATA_DIR / "paper"
MIGRATION_SOURCE = "MIGRATED_WEIGHT_SNAPSHOT"
PANEL_CLOSE_SOURCE = "PANEL_CLOSE"
ACTIVE_ORDER_STATUSES = frozenset({"PLANNED", "PARTIAL"})
VALUATION_POLICIES = frozenset({"fail_closed", "allow_degraded"})

_SIDECAR_FILES = {
    "accounts": "accounts_realistic.csv",
    "positions": "positions_realistic.csv",
    "pending": "pending_realistic.csv",
    "fills": "fills_realistic.csv",
    "nav": "nav_realistic.csv",
    "actions": "corporate_actions_realistic.csv",
}
_REQUIRED_COLUMNS = {
    "accounts": {"strategy", "cash", "initial_capital", "updated_at"},
    "positions": {
        "strategy", "bond_code", "shares", "last_price", "market_value",
    },
    "pending": {
        "strategy", "action", "remaining_shares", "status",
    },
    "fills": {
        "fill_id", "strategy", "execution_date", "action", "price", "shares",
        "gross_amount", "fee", "status",
    },
    "nav": {
        "date", "strategy", "nav", "cash", "market_value", "source",
    },
    "actions": {
        "event_id", "strategy", "status", "applied_date", "shares",
        "cash_amount",
    },
}
_MONEY_TOLERANCE = 0.02


class AccountLedgerError(ValueError):
    """The executable account ledger is structurally unsafe to report."""


@dataclass(frozen=True)
class WeeklyAccountResult:
    """Dashboard-ready weekly view of one executable paper account."""

    strategy: str
    migration_date: pd.Timestamp
    weekly_nav: pd.DataFrame
    intervals: pd.DataFrame
    current_positions: pd.DataFrame
    pending_summary: dict[str, int]
    status: str
    warnings: tuple[str, ...]
    notes: tuple[str, ...]

    def nav_series(self, normalized: bool = True) -> pd.Series:
        """Return a date-indexed weekly NAV series for charting."""
        if self.weekly_nav.empty:
            return pd.Series(dtype=float)
        column = "normalized_nav" if normalized else "nav"
        series = self.weekly_nav.set_index("date")[column].copy()
        series.index = pd.DatetimeIndex(series.index)
        return series.sort_index()

    def period_records(self) -> list[dict]:
        """Return interval rows in the shape expected by a bar-chart layer."""
        return self.intervals.to_dict("records")


def _require_columns(frame: pd.DataFrame, name: str) -> None:
    missing = _REQUIRED_COLUMNS[name] - set(frame.columns)
    if missing:
        raise AccountLedgerError(
            f"{_SIDECAR_FILES[name]} missing columns: {sorted(missing)}"
        )


def _read_sidecars(paper_dir: Path) -> dict[str, pd.DataFrame]:
    frames: dict[str, pd.DataFrame] = {}
    for name, filename in _SIDECAR_FILES.items():
        path = paper_dir / filename
        if not path.exists():
            raise AccountLedgerError(f"missing executable sidecar: {path}")
        try:
            frame = pd.read_csv(
                path,
                dtype={
                    "strategy": str,
                    "bond_code": str,
                    "fill_id": str,
                    "order_id": str,
                    "status": str,
                    "action": str,
                    "evidence_class": str,
                    "event_id": str,
                    "event_type": str,
                    "source": str,
                },
            )
        except (OSError, pd.errors.EmptyDataError) as exc:
            raise AccountLedgerError(f"cannot read executable sidecar: {path}") from exc
        if name == "actions":
            # 2026-07-29 之前的事件账本没有保存这三项兑现证据。兼容读取，
            # 但后续校验会把已应用的旧事件明确标成降级，绝不猜张数或现金额。
            for column in ("applied_date", "shares", "cash_amount"):
                if column not in frame:
                    frame[column] = pd.NA
        _require_columns(frame, name)
        frames[name] = frame
    return frames


def _strategy_rows(frame: pd.DataFrame, strategy: str) -> pd.DataFrame:
    values = frame["strategy"].fillna("").astype(str)
    return frame.loc[values.eq(strategy)].copy()


def _number(frame: pd.DataFrame, column: str, ledger: str) -> pd.Series:
    values = pd.to_numeric(frame[column], errors="coerce")
    if not np.isfinite(values).all():
        raise AccountLedgerError(f"{ledger}.{column} contains non-finite values")
    return values.astype(float)


def _money_close(left: float, right: float) -> bool:
    tolerance = max(_MONEY_TOLERANCE, abs(left) * 1e-9, abs(right) * 1e-9)
    return bool(abs(left - right) <= tolerance)


def _valuation_quality(source: str) -> tuple[str, bool]:
    source = str(source).strip()
    if source == MIGRATION_SOURCE:
        return "MIGRATION_BOUNDARY", True
    if source == PANEL_CLOSE_SOURCE:
        return "RECORDED_PANEL_CLOSE", True
    if "NO_FRESH_QUOTES" in source:
        return "DEGRADED_NO_FRESH_QUOTES", False
    if source.startswith("REALISTIC_PAPER_"):
        return "DEGRADED_EXECUTION_MARK", False
    return "DEGRADED_UNVERIFIED_SOURCE", False


def _validate_nav(nav: pd.DataFrame, strategy: str) -> tuple[pd.DataFrame, pd.Timestamp, list[str]]:
    rows = _strategy_rows(nav, strategy)
    if rows.empty:
        raise AccountLedgerError(f"nav_realistic.csv has no rows for {strategy}")
    rows["date"] = pd.to_datetime(rows["date"], errors="coerce")
    if rows["date"].isna().any():
        raise AccountLedgerError("nav_realistic.csv contains invalid dates")
    if rows["date"].duplicated().any():
        duplicates = rows.loc[rows["date"].duplicated(keep=False), "date"]
        values = sorted({day.date().isoformat() for day in duplicates})
        raise AccountLedgerError(f"duplicate NAV dates for {strategy}: {values}")

    for column in ("nav", "cash", "market_value"):
        rows[column] = _number(rows, column, "nav_realistic.csv")
    if (rows["nav"] <= 0).any():
        raise AccountLedgerError("nav_realistic.csv contains non-positive NAV")
    if (rows["cash"] < -_MONEY_TOLERANCE).any():
        raise AccountLedgerError("nav_realistic.csv contains negative cash")
    if (rows["market_value"] < -_MONEY_TOLERANCE).any():
        raise AccountLedgerError("nav_realistic.csv contains negative market value")
    mismatch = ~rows.apply(
        lambda row: _money_close(
            float(row["nav"]),
            float(row["cash"]) + float(row["market_value"]),
        ),
        axis=1,
    )
    if mismatch.any():
        dates = rows.loc[mismatch, "date"].dt.date.astype(str).tolist()
        raise AccountLedgerError(
            f"NAV != cash + market value for {strategy}: {dates}"
        )

    rows["source"] = rows["source"].fillna("").astype(str)
    quality = rows["source"].map(_valuation_quality)
    rows["valuation_quality"] = quality.map(lambda item: item[0])
    rows["reliable_valuation"] = quality.map(lambda item: item[1])
    rows = rows.sort_values("date").reset_index(drop=True)

    migration = rows.loc[rows["source"].eq(MIGRATION_SOURCE)]
    if len(migration) != 1:
        raise AccountLedgerError(
            f"{strategy} needs exactly one {MIGRATION_SOURCE} row; found {len(migration)}"
        )
    migration_date = pd.Timestamp(migration.iloc[0]["date"])
    warnings: list[str] = []
    pre_migration = rows["date"] < migration_date
    if pre_migration.any():
        warnings.append(
            f"dropped {int(pre_migration.sum())} pre-migration NAV row(s)"
        )
        rows = rows.loc[~pre_migration].copy()
    return rows, migration_date, warnings


def _validate_account(
    accounts: pd.DataFrame,
    strategy: str,
) -> tuple[pd.Series, float]:
    rows = _strategy_rows(accounts, strategy)
    if len(rows) != 1:
        raise AccountLedgerError(
            f"accounts_realistic.csv needs one row for {strategy}; found {len(rows)}"
        )
    row = rows.iloc[0].copy()
    cash = pd.to_numeric(row["cash"], errors="coerce")
    initial = pd.to_numeric(row["initial_capital"], errors="coerce")
    if not np.isfinite(cash) or cash < -_MONEY_TOLERANCE:
        raise AccountLedgerError("accounts_realistic.csv contains invalid cash")
    if not np.isfinite(initial) or initial <= 0:
        raise AccountLedgerError("accounts_realistic.csv contains invalid initial capital")
    return row, float(cash)


def _validate_positions(
    positions: pd.DataFrame,
    strategy: str,
) -> tuple[pd.DataFrame, float]:
    rows = _strategy_rows(positions, strategy)
    if rows.empty:
        return rows, 0.0
    raw_codes = rows["bond_code"].fillna("").astype(str).str.strip()
    if raw_codes.eq("").any():
        raise AccountLedgerError(
            f"positions_realistic.csv has blank bonds for {strategy}"
        )
    rows["bond_code"] = raw_codes.str.zfill(6)
    if rows["bond_code"].duplicated().any():
        raise AccountLedgerError(
            f"positions_realistic.csv has duplicate bonds for {strategy}"
        )
    rows["shares"] = _number(rows, "shares", "positions_realistic.csv")
    rows["last_price"] = pd.to_numeric(rows["last_price"], errors="coerce")
    if not np.isfinite(rows["last_price"]).all() or (rows["last_price"] <= 0).any():
        raise AccountLedgerError(
            "positions_realistic.csv has no reliable positive valuation price"
        )
    rows["last_price"] = rows["last_price"].astype(float)
    rows["market_value"] = _number(
        rows, "market_value", "positions_realistic.csv"
    )
    if (rows["shares"] <= 0).any():
        raise AccountLedgerError("positions_realistic.csv contains non-positive shares")
    if (rows["market_value"] < 0).any():
        raise AccountLedgerError("positions_realistic.csv contains negative market value")
    expected = rows["shares"] * rows["last_price"]
    inconsistent = [
        not _money_close(float(actual), float(calc))
        for actual, calc in zip(rows["market_value"], expected)
    ]
    if any(inconsistent):
        codes = rows.loc[inconsistent, "bond_code"].tolist()
        raise AccountLedgerError(
            f"position market value does not match actual shares x price: {codes}"
        )
    keep = [
        column
        for column in (
            "strategy", "bond_code", "bond_name", "shares", "last_price",
            "market_value", "current_weight", "updated_at", "valuation_at",
        )
        if column in rows.columns
    ]
    return rows[keep].sort_values("bond_code").reset_index(drop=True), float(
        rows["market_value"].sum()
    )


def _validate_fills(fills: pd.DataFrame, strategy: str) -> pd.DataFrame:
    rows = _strategy_rows(fills, strategy)
    if "evidence_class" not in rows.columns:
        rows["evidence_class"] = ""
    if rows.empty:
        rows["execution_date"] = pd.to_datetime(rows["execution_date"])
        return rows
    rows["fill_id"] = rows["fill_id"].fillna("").astype(str).str.strip()
    if rows["fill_id"].eq("").any() or rows["fill_id"].duplicated().any():
        raise AccountLedgerError(
            f"fills_realistic.csv has blank or duplicate fill IDs for {strategy}"
        )
    rows["execution_date"] = pd.to_datetime(
        rows["execution_date"], errors="coerce"
    )
    if rows["execution_date"].isna().any():
        raise AccountLedgerError("fills_realistic.csv contains invalid execution dates")
    rows["action"] = rows["action"].fillna("").astype(str).str.upper()
    if not rows["action"].isin(["BUY", "SELL"]).all():
        raise AccountLedgerError("fills_realistic.csv contains invalid actions")
    for column in ("price", "shares", "gross_amount", "fee"):
        rows[column] = _number(rows, column, "fills_realistic.csv")
    if (rows[["price", "shares", "gross_amount"]] <= 0).any().any():
        raise AccountLedgerError("fills_realistic.csv contains non-positive fills")
    if (rows["fee"] < 0).any():
        raise AccountLedgerError("fills_realistic.csv contains negative fees")
    expected = rows["price"] * rows["shares"]
    inconsistent = [
        not _money_close(float(actual), float(calc))
        for actual, calc in zip(rows["gross_amount"], expected)
    ]
    if any(inconsistent):
        fill_ids = rows.loc[inconsistent, "fill_id"].tolist()
        raise AccountLedgerError(
            f"fill gross amount does not match price x shares: {fill_ids}"
        )
    rows["status"] = rows["status"].fillna("").astype(str).str.upper()
    rows["evidence_class"] = rows.apply(
        lambda row: classify_fill_evidence(
            row.get("evidence_class", ""),
            notes=row.get("notes", ""),
            price_source=row.get("price_source", ""),
        ),
        axis=1,
    )
    invalid_evidence = ~rows["evidence_class"].isin(EVIDENCE_CLASSES)
    if invalid_evidence.any():
        values = sorted(rows.loc[invalid_evidence, "evidence_class"].unique())
        raise AccountLedgerError(
            f"fills_realistic.csv contains invalid evidence classes: {values}"
        )
    return rows.sort_values(["execution_date", "fill_id"]).reset_index(drop=True)


def _validate_actions(
    actions: pd.DataFrame,
    strategy: str,
) -> tuple[pd.DataFrame, list[str], bool]:
    rows = _strategy_rows(actions, strategy)
    if rows.empty:
        rows["applied_date"] = pd.to_datetime(rows["applied_date"])
        rows["cash_amount"] = pd.to_numeric(rows["cash_amount"])
        return rows, [], False
    rows["event_id"] = rows["event_id"].fillna("").astype(str).str.strip()
    if rows["event_id"].eq("").any() or rows["event_id"].duplicated().any():
        raise AccountLedgerError(
            f"corporate_actions_realistic.csv has blank or duplicate event IDs "
            f"for {strategy}"
        )
    rows["status"] = rows["status"].fillna("").astype(str).str.upper()
    applied = rows.loc[rows["status"].eq("APPLIED")].copy()
    if applied.empty:
        applied["applied_date"] = pd.to_datetime(applied["applied_date"])
        applied["cash_amount"] = pd.to_numeric(applied["cash_amount"])
        return applied, [], False
    applied["applied_date"] = pd.to_datetime(
        applied["applied_date"], errors="coerce",
    )
    applied["shares"] = pd.to_numeric(applied["shares"], errors="coerce")
    applied["cash_amount"] = pd.to_numeric(
        applied["cash_amount"], errors="coerce",
    )
    invalid = (
        applied["applied_date"].isna()
        | ~np.isfinite(applied["shares"])
        | applied["shares"].lt(0)
        | ~np.isfinite(applied["cash_amount"])
        | applied["cash_amount"].lt(0)
    )
    warnings: list[str] = []
    if invalid.any():
        ids = applied.loc[invalid, "event_id"].astype(str).tolist()
        warnings.append(
            "applied corporate actions lack accounting-date/share/cash evidence: "
            + ", ".join(ids)
        )
        applied = applied.loc[~invalid].copy()
    return (
        applied.sort_values(["applied_date", "event_id"]).reset_index(drop=True),
        warnings,
        bool(invalid.any()),
    )


def _pending_summary(pending: pd.DataFrame, strategy: str) -> dict[str, int]:
    rows = _strategy_rows(pending, strategy)
    if rows.empty:
        return {
            "active_order_count": 0,
            "partial_order_count": 0,
            "remaining_buy_shares": 0,
            "remaining_sell_shares": 0,
            "active_remaining_shares": 0,
        }
    rows["status"] = rows["status"].fillna("").astype(str).str.upper()
    rows["action"] = rows["action"].fillna("").astype(str).str.upper()
    active = rows.loc[rows["status"].isin(ACTIVE_ORDER_STATUSES)].copy()
    if active.empty:
        remaining = pd.Series(dtype=float)
    else:
        if not active["action"].isin(["BUY", "SELL"]).all():
            raise AccountLedgerError("pending_realistic.csv contains invalid actions")
        remaining = pd.to_numeric(active["remaining_shares"], errors="coerce")
        if not np.isfinite(remaining).all() or (remaining < 0).any():
            raise AccountLedgerError(
                "pending_realistic.csv contains invalid remaining shares"
            )
    active["_remaining"] = remaining
    buy = active.loc[active["action"].eq("BUY"), "_remaining"].sum()
    sell = active.loc[active["action"].eq("SELL"), "_remaining"].sum()
    return {
        "active_order_count": int(len(active)),
        "partial_order_count": int(active["status"].eq("PARTIAL").sum()),
        "remaining_buy_shares": int(round(float(buy))),
        "remaining_sell_shares": int(round(float(sell))),
        "active_remaining_shares": int(round(float(remaining.sum()))),
    }


def _select_weekly_points(
    nav: pd.DataFrame,
    migration_date: pd.Timestamp,
    valuation_policy: str,
) -> tuple[pd.DataFrame, list[str], bool]:
    migration = nav.loc[nav["date"].eq(migration_date)].iloc[-1].copy()
    migration["point_kind"] = "MIGRATION_BOUNDARY"
    selected = [migration]
    warnings: list[str] = []
    degraded = False

    post = nav.loc[nav["date"] > migration_date].copy()
    if not post.empty:
        post["_week"] = post["date"].dt.to_period("W-FRI")
        for week, group in post.groupby("_week", sort=True):
            reliable = group.loc[group["reliable_valuation"]]
            if not reliable.empty:
                row = reliable.sort_values("date").iloc[-1].copy()
            elif valuation_policy == "allow_degraded":
                row = group.sort_values("date").iloc[-1].copy()
                degraded = True
                warnings.append(
                    f"included degraded valuation for week ending {week.end_time.date()}"
                )
            else:
                degraded = True
                warnings.append(
                    f"excluded week ending {week.end_time.date()}: "
                    "no reliable close valuation"
                )
                continue
            row["point_kind"] = "WEEK_END"
            selected.append(row)

    weekly = pd.DataFrame(selected).drop(columns=["_week"], errors="ignore")
    weekly = weekly.sort_values("date").drop_duplicates("date", keep="last")
    base = float(weekly.iloc[0]["nav"])
    weekly["normalized_nav"] = weekly["nav"] / base
    weekly["cash_pct"] = weekly["cash"] / weekly["nav"] * 100.0
    columns = [
        "date", "strategy", "nav", "normalized_nav", "cash", "cash_pct",
        "market_value", "source", "valuation_quality", "point_kind",
    ]
    return weekly[columns].reset_index(drop=True), warnings, degraded


def _intervals(
    weekly: pd.DataFrame,
    fills: pd.DataFrame,
    actions: pd.DataFrame,
) -> tuple[pd.DataFrame, list[str], bool]:
    rows: list[dict] = []
    warnings: list[str] = []
    degraded = False
    for index in range(1, len(weekly)):
        start = weekly.iloc[index - 1]
        end = weekly.iloc[index]
        start_date = pd.Timestamp(start["date"])
        end_date = pd.Timestamp(end["date"])
        period_fills = fills.loc[
            (fills["execution_date"] > start_date)
            & (fills["execution_date"] <= end_date)
        ]
        buys = float(
            period_fills.loc[
                period_fills["action"].eq("BUY"), "gross_amount"
            ].sum()
        )
        sells = float(
            period_fills.loc[
                period_fills["action"].eq("SELL"), "gross_amount"
            ].sum()
        )
        fees = float(period_fills["fee"].sum())
        net_trade_cash = sells - buys - fees
        period_actions = actions.loc[
            (actions["applied_date"] > start_date)
            & (actions["applied_date"] <= end_date)
        ]
        corporate_cash = float(period_actions["cash_amount"].sum())
        cash_change = float(end["cash"]) - float(start["cash"])
        explained_cash = net_trade_cash + corporate_cash
        residual = cash_change - explained_cash
        reconciled = _money_close(cash_change, explained_cash)
        if not reconciled:
            degraded = True
            warnings.append(
                f"{start_date.date()}->{end_date.date()} cash residual "
                f"{residual:.2f}; corporate action or ledger gap needs evidence"
            )
        start_nav = float(start["nav"])
        end_nav = float(end["nav"])
        start_week = start_date.to_period("W-FRI")
        end_week = end_date.to_period("W-FRI")
        weeks = int(end_week.ordinal - start_week.ordinal)
        if weeks > 1:
            degraded = True
            warnings.append(
                f"{start_date.date()}->{end_date.date()} spans {weeks} trading "
                "weeks; one or more weekly close snapshots are missing"
            )
        rows.append({
            "start": start_date.date().isoformat(),
            "end": end_date.date().isoformat(),
            "start_nav": start_nav,
            "end_nav": end_nav,
            "pnl_amount": end_nav - start_nav,
            "portfolio_return_pct": (end_nav / start_nav - 1.0) * 100.0,
            "start_cash": float(start["cash"]),
            "end_cash": float(end["cash"]),
            "cash_change": cash_change,
            "buy_gross": buys,
            "sell_gross": sells,
            "fees": fees,
            "net_trade_cash": net_trade_cash,
            "corporate_action_cash": corporate_cash,
            "corporate_action_count": int(len(period_actions)),
            "other_cash_flow": residual,
            "cash_reconciliation": (
                (
                    "MATCHED_FILLS_AND_ACTIONS"
                    if len(period_actions)
                    else "MATCHED_FILLS"
                )
                if reconciled
                else "UNEXPLAINED_OR_CORPORATE_ACTION"
            ),
            "fill_count": int(len(period_fills)),
            "live_proxy_fill_count": int(
                period_fills["evidence_class"].eq(EVIDENCE_LIVE_PROXY).sum()
            ),
            "reconstruction_fill_count": int(
                period_fills["evidence_class"].eq(EVIDENCE_RECONSTRUCTION).sum()
            ),
            "unclassified_fill_count": int(
                period_fills["evidence_class"].eq(EVIDENCE_UNCLASSIFIED).sum()
            ),
            "partial_fill_count": int(
                period_fills["status"].eq("PARTIAL").sum()
            ),
            "filled_shares": int(round(float(period_fills["shares"].sum()))),
            "start_cash_pct": float(start["cash_pct"]),
            "end_cash_pct": float(end["cash_pct"]),
            "weeks_spanned": weeks,
            "is_migration_stub": bool(
                start["point_kind"] == "MIGRATION_BOUNDARY"
                and start_week == end_week
            ),
        })
    return pd.DataFrame(rows), warnings, degraded


def build_weekly_account_nav(
    strategy: str,
    *,
    accounts: pd.DataFrame,
    positions: pd.DataFrame,
    pending: pd.DataFrame,
    fills: pd.DataFrame,
    nav: pd.DataFrame,
    actions: pd.DataFrame | None = None,
    valuation_policy: Literal["fail_closed", "allow_degraded"] = "fail_closed",
) -> WeeklyAccountResult:
    """Build one strategy's weekly actual-account NAV and interval P&L.

    ``fail_closed`` omits weeks without a recorded close valuation.
    ``allow_degraded`` includes the last recorded aggregate NAV for such weeks,
    with an explicit quality label and a degraded result status.
    """
    if not strategy:
        raise AccountLedgerError("strategy must be non-empty")
    if valuation_policy not in VALUATION_POLICIES:
        raise ValueError(
            f"valuation_policy must be one of {sorted(VALUATION_POLICIES)}"
        )
    frames = {
        "accounts": accounts,
        "positions": positions,
        "pending": pending,
        "fills": fills,
        "nav": nav,
    }
    for name, frame in frames.items():
        _require_columns(frame, name)

    if actions is None:
        actions = pd.DataFrame(columns=sorted(_REQUIRED_COLUMNS["actions"]))
    _require_columns(actions, "actions")

    nav_rows, migration_date, warnings = _validate_nav(nav, strategy)
    _, current_cash = _validate_account(accounts, strategy)
    current_positions, current_market = _validate_positions(positions, strategy)
    fill_rows = _validate_fills(fills, strategy)
    action_rows, action_warnings, action_degraded = _validate_actions(
        actions, strategy,
    )
    warnings.extend(action_warnings)
    pending_summary = _pending_summary(pending, strategy)
    weekly, valuation_warnings, degraded = _select_weekly_points(
        nav_rows, migration_date, valuation_policy,
    )
    warnings.extend(valuation_warnings)
    intervals, cash_warnings, cash_degraded = _intervals(
        weekly, fill_rows, action_rows,
    )
    warnings.extend(cash_warnings)
    degraded = degraded or cash_degraded or action_degraded

    latest = nav_rows.iloc[-1]
    if not _money_close(current_cash, float(latest["cash"])):
        degraded = True
        warnings.append(
            "current account cash differs from latest NAV snapshot; "
            "no synthetic current point was added"
        )
    if not _money_close(current_market, float(latest["market_value"])):
        degraded = True
        warnings.append(
            "current position market value differs from latest NAV snapshot; "
            "no synthetic current point was added"
        )

    if degraded:
        status = "DEGRADED"
    elif len(weekly) < 2:
        status = "INSUFFICIENT_HISTORY"
    else:
        status = "OK"
    notes = (
        "History starts at MIGRATED_WEIGHT_SNAPSHOT; it is an initialization "
        "boundary, not evidence of pre-migration fills.",
        "NAV and interval returns use nav_realistic.csv; fills and explicit "
        "corporate-action cash only explain cash movements. Target weights "
        "and orders.csv are never read.",
        "Historical-open reconstructions remain in fill_count and cash "
        "reconciliation, but only LIVE_PUBLIC_QUOTE_PROXY rows count as live "
        "execution proxies; reconstructions are not slippage evidence.",
        "Open and partially filled order remainders are disclosed separately "
        "and never counted as holdings or return.",
        "PANEL_CLOSE is accepted as the recorded close mark, but the current "
        "sidecar keeps valuation_at separate from position updated_at; legacy "
        "rows without valuation_at remain readable.",
    )
    return WeeklyAccountResult(
        strategy=strategy,
        migration_date=migration_date,
        weekly_nav=weekly,
        intervals=intervals,
        current_positions=current_positions,
        pending_summary=pending_summary,
        status=status,
        warnings=tuple(dict.fromkeys(warnings)),
        notes=notes,
    )


def load_weekly_account_nav(
    strategy: str,
    paper_dir: Path = PAPER_DIR,
    valuation_policy: Literal["fail_closed", "allow_degraded"] = "fail_closed",
) -> WeeklyAccountResult:
    """Load the five executable sidecars and build one dashboard-ready view."""
    frames = _read_sidecars(Path(paper_dir))
    return build_weekly_account_nav(
        strategy,
        accounts=frames["accounts"],
        positions=frames["positions"],
        pending=frames["pending"],
        fills=frames["fills"],
        nav=frames["nav"],
        actions=frames["actions"],
        valuation_policy=valuation_policy,
    )


def load_all_weekly_account_nav(
    strategies: list[str] | None = None,
    paper_dir: Path = PAPER_DIR,
    valuation_policy: Literal["fail_closed", "allow_degraded"] = "fail_closed",
) -> dict[str, WeeklyAccountResult]:
    """Load each executable strategy once without consulting legacy ledgers."""
    frames = _read_sidecars(Path(paper_dir))
    if strategies is None:
        strategies = sorted(
            set(frames["accounts"]["strategy"].dropna().astype(str))
        )
    return {
        strategy: build_weekly_account_nav(
            strategy,
            accounts=frames["accounts"],
            positions=frames["positions"],
            pending=frames["pending"],
            fills=frames["fills"],
            nav=frames["nav"],
            actions=frames["actions"],
            valuation_policy=valuation_policy,
        )
        for strategy in strategies
    }
