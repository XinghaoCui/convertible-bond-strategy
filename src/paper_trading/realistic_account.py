"""可执行纸面账户：真实张数、现金、部分成交与重试。

这是旧 positions/trades 权重台账的旁路升级。旧文件保持不变，新账本从迁移日开始，
避免把历史目标权重伪装成真实成交账户。
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import uuid
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DATA_DIR

PAPER_DIR = DATA_DIR / "paper"
ACCOUNTS_PATH = PAPER_DIR / "accounts_realistic.csv"
POSITIONS_PATH = PAPER_DIR / "positions_realistic.csv"
PENDING_PATH = PAPER_DIR / "pending_realistic.csv"
FILLS_PATH = PAPER_DIR / "fills_realistic.csv"
NAV_PATH = PAPER_DIR / "nav_realistic.csv"
ACTIONS_PATH = PAPER_DIR / "corporate_actions_realistic.csv"
LEGACY_POSITIONS_PATH = PAPER_DIR / "positions.csv"

CAPITAL = 100_000.0
LOT = 10
FEE_RATE = 0.00026
OPEN_SLIPPAGE_BPS = 12.0
VOLUME_CAP_PCT = 0.01
MAX_ATTEMPTS = 2

ACCOUNT_COLUMNS = ["strategy", "cash", "initial_capital", "updated_at", "source"]
POSITION_COLUMNS = [
    "strategy", "bond_code", "bond_name", "shares", "last_price", "market_value",
    "current_weight", "target_weight", "updated_at", "valuation_at",
]
PENDING_COLUMNS = [
    "order_id", "signal_date", "strategy", "bond_code", "bond_name", "action",
    "planned_price", "current_shares", "target_shares", "target_weight", "planned_shares",
    "remaining_shares", "attempts", "last_attempt_date", "status", "last_reason", "order_kind",
    "created_at", "updated_at",
]
FILL_COLUMNS = [
    "fill_id", "order_id", "signal_date", "execution_date", "strategy", "bond_code",
    "bond_name", "action", "price", "shares", "gross_amount", "fee", "price_source",
    "evidence_class", "recorded_at", "quote_timestamp", "run_id",
    "status", "reason", "notes",
]
NAV_COLUMNS = ["date", "strategy", "nav", "cash", "market_value", "source"]
ACTION_COLUMNS = [
    "event_id", "date", "strategy", "bond_code", "event_type", "cash_per_share",
    "status", "applied_date", "shares", "cash_amount", "notes", "applied_at",
]

EVIDENCE_LIVE_PROXY = "LIVE_PUBLIC_QUOTE_PROXY"
EVIDENCE_RECONSTRUCTION = "HISTORICAL_OPEN_RECONSTRUCTION"
EVIDENCE_UNCLASSIFIED = "LEGACY_UNCLASSIFIED"
EVIDENCE_CLASSES = frozenset({
    EVIDENCE_LIVE_PROXY,
    EVIDENCE_RECONSTRUCTION,
    EVIDENCE_UNCLASSIFIED,
})


def classify_fill_evidence(evidence_class: object = "", *, notes: object = "",
                           price_source: object = "") -> str:
    """Return a conservative evidence class, including for legacy rows."""
    explicit = "" if pd.isna(evidence_class) else str(evidence_class).strip().upper()
    if explicit:
        return explicit
    note = "" if pd.isna(notes) else str(notes).strip().upper()
    source = "" if pd.isna(price_source) else str(price_source).strip().lower()
    if "REALISTIC_PAPER_OPEN" in note or source == "open":
        return EVIDENCE_RECONSTRUCTION
    if "REALISTIC_PAPER_SPOT" in note or source in {"ask", "bid"}:
        return EVIDENCE_LIVE_PROXY
    return EVIDENCE_UNCLASSIFIED


def _read(path: Path, columns: list[str]) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=columns)
    text_names = {
        "strategy", "bond_code", "bond_name", "order_id", "fill_id", "event_id", "signal_date",
        "execution_date", "action", "last_attempt_date", "status", "last_reason", "order_kind",
        "created_at", "updated_at", "valuation_at", "applied_date", "applied_at",
        "price_source", "evidence_class", "recorded_at", "quote_timestamp", "run_id",
        "reason", "notes",
        "source", "date", "event_type",
    }
    text_columns = [column for column in columns if column in text_names]
    frame = pd.read_csv(path, dtype={column: str for column in text_columns}).reindex(columns=columns)
    for column in text_columns:
        frame[column] = frame[column].fillna("")
    if "evidence_class" in frame.columns:
        frame["evidence_class"] = frame.apply(
            lambda row: classify_fill_evidence(
                row.get("evidence_class", ""),
                notes=row.get("notes", ""),
                price_source=row.get("price_source", ""),
            ),
            axis=1,
        )
    return frame


def _write(path: Path, frame: pd.DataFrame, columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    frame.reindex(columns=columns).to_csv(tmp, index=False, encoding="utf-8-sig")
    tmp.replace(path)


def migrate_ledger_evidence_schema(as_of: str | None = None) -> dict:
    """Persist evidence and valuation columns without changing account values."""
    def _raw(path: Path, columns: list[str]) -> pd.DataFrame:
        if not path.exists():
            return pd.DataFrame(columns=columns)
        frame = pd.read_csv(path, dtype=str).fillna("")
        for column in columns:
            if column not in frame.columns:
                frame[column] = ""
        return frame.reindex(columns=columns)

    # Read every existing cell as text so schema-only migration cannot alter
    # floating-point spellings in the audit ledger.
    fills = _raw(FILLS_PATH, FILL_COLUMNS)
    fills["evidence_class"] = fills.apply(
        lambda row: classify_fill_evidence(
            row.get("evidence_class", ""),
            notes=row.get("notes", ""),
            price_source=row.get("price_source", ""),
        ),
        axis=1,
    )
    invalid = ~fills["evidence_class"].isin(EVIDENCE_CLASSES)
    if invalid.any():
        values = sorted(fills.loc[invalid, "evidence_class"].astype(str).unique())
        raise ValueError(f"invalid fill evidence classes: {values}")

    positions = _raw(POSITIONS_PATH, POSITION_COLUMNS)
    panel_path = DATA_DIR / "daily" / "double_low_panel.csv"
    unresolved: list[str] = []
    if panel_path.exists() and not positions.empty:
        panel = pd.read_csv(
            panel_path, dtype={"bond_code": str}, parse_dates=["date"],
        )
        if as_of is not None:
            panel = panel[panel["date"] <= pd.Timestamp(as_of)]
        panel["bond_code"] = panel["bond_code"].astype(str).str.zfill(6)
        panel["bond_price"] = pd.to_numeric(
            panel.get("bond_price"), errors="coerce",
        )
        panel = panel.dropna(subset=["date", "bond_price"])
        panel = panel[panel["bond_price"] > 0]
        by_code = {
            str(code): group.sort_values("date")
            for code, group in panel.groupby("bond_code", sort=False)
        }
        for index, row in positions.iterrows():
            if str(row.get("valuation_at", "")).strip():
                continue
            code = str(row["bond_code"]).zfill(6)
            price = pd.to_numeric(row["last_price"], errors="coerce")
            candidates = by_code.get(code)
            if candidates is None or pd.isna(price) or price <= 0:
                unresolved.append(f"{row['strategy']}:{code}")
                continue
            matched = candidates[np.isclose(
                candidates["bond_price"].to_numpy(dtype=float),
                float(price),
                rtol=1e-9,
                atol=1e-8,
            )]
            if matched.empty:
                unresolved.append(f"{row['strategy']}:{code}")
                continue
            positions.loc[index, "valuation_at"] = (
                pd.Timestamp(matched.iloc[-1]["date"]).date().isoformat()
            )
    elif not positions.empty:
        unresolved = [
            f"{row['strategy']}:{str(row['bond_code']).zfill(6)}"
            for _, row in positions.iterrows()
            if not str(row.get("valuation_at", "")).strip()
        ]

    _write(FILLS_PATH, fills, FILL_COLUMNS)
    _write(POSITIONS_PATH, positions, POSITION_COLUMNS)
    return {
        "fills": int(len(fills)),
        "live_proxy_fills": int(
            fills["evidence_class"].eq(EVIDENCE_LIVE_PROXY).sum()
        ),
        "reconstruction_fills": int(
            fills["evidence_class"].eq(EVIDENCE_RECONSTRUCTION).sum()
        ),
        "unclassified_fills": int(
            fills["evidence_class"].eq(EVIDENCE_UNCLASSIFIED).sum()
        ),
        "positions": int(len(positions)),
        "valuation_rows": int(positions["valuation_at"].astype(str).ne("").sum()),
        "unresolved_valuation_rows": unresolved,
    }


def _floor_lot(value: float) -> int:
    return int(np.floor(max(float(value), 0.0) / LOT) * LOT)


def _order_batch_revision(rows: list[dict], requested_revision: str = "") -> str:
    """Create a stable instruction-set fingerprint for idempotent restaging."""
    semantic_fields = [
        "signal_date", "strategy", "bond_code", "action", "planned_price",
        "current_shares", "target_shares", "target_weight", "planned_shares",
        "order_kind",
    ]
    payload = [
        {field: row.get(field) for field in semantic_fields}
        for row in rows
    ]
    digest = hashlib.sha1(
        json.dumps(
            payload,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()[:12]
    parts = [f"batch_{digest}"]
    if requested_revision:
        parts.append(str(requested_revision))
    return "_".join(parts)


def repair_duplicate_pending_order_ids() -> dict:
    """Repair duplicate pending IDs only when no fill ledger references them."""
    pending = _read(PENDING_PATH, PENDING_COLUMNS)
    if pending.empty:
        return {"duplicate_ids": 0, "renamed_rows": 0}
    order_ids = pending["order_id"].fillna("").astype(str)
    duplicate_mask = order_ids.ne("") & order_ids.duplicated(keep=False)
    duplicate_ids = set(order_ids[duplicate_mask])
    if not duplicate_ids:
        return {"duplicate_ids": 0, "renamed_rows": 0}

    fills = _read(FILLS_PATH, FILL_COLUMNS)
    referenced = set(fills["order_id"].fillna("").astype(str))
    unsafe = sorted(duplicate_ids & referenced)
    if unsafe:
        raise ValueError(
            "重复订单号已被成交表引用，拒绝自动改号："
            + ", ".join(unsafe[:5])
        )

    used = set(order_ids)
    renamed = 0
    for order_id in sorted(duplicate_ids):
        indices = pending.index[order_ids.eq(order_id)].tolist()
        for ordinal, index in enumerate(indices[1:], start=2):
            seed = "|".join([
                order_id,
                str(pending.at[index, "created_at"]),
                str(pending.at[index, "updated_at"]),
                str(index),
                str(ordinal),
            ])
            suffix = hashlib.sha1(seed.encode("utf-8")).hexdigest()[:8]
            replacement = f"{order_id}_legacy_{suffix}"
            counter = 2
            while replacement in used:
                replacement = f"{order_id}_legacy_{suffix}_{counter}"
                counter += 1
            pending.at[index, "order_id"] = replacement
            used.add(replacement)
            renamed += 1
    _write(PENDING_PATH, pending, PENDING_COLUMNS)
    return {"duplicate_ids": len(duplicate_ids), "renamed_rows": renamed}


def is_initialized() -> bool:
    return ACCOUNTS_PATH.exists() and POSITIONS_PATH.exists()


def migrate_from_legacy(capital: float = CAPITAL, overwrite: bool = False,
                        as_of: str | None = None) -> dict:
    """把旧权重持仓按最后价格离散成真实张数，剩余作为现金。

    这是迁移快照，不追认历史真实成交。默认已有新账本时拒绝覆盖。
    """
    if is_initialized() and not overwrite:
        return {"migrated": False, "reason": "already_initialized"}
    legacy = pd.read_csv(LEGACY_POSITIONS_PATH, dtype={"bond_code": str})
    day = as_of or dt.date.today().isoformat()
    name_map: dict[str, str] = {}
    universe_path = DATA_DIR / "cb_universe" / "cb_universe_latest.csv"
    if universe_path.exists():
        universe = pd.read_csv(universe_path, dtype={"bond_code": str})
        if {"bond_code", "bond_name"}.issubset(universe.columns):
            name_map = dict(zip(universe["bond_code"].astype(str).str.zfill(6),
                                universe["bond_name"].fillna("").astype(str)))
    accounts, positions = [], []
    for strategy, group in legacy.groupby("strategy"):
        group = group.copy()
        raw_weights = pd.to_numeric(group["current_weight"], errors="coerce").clip(lower=0.0)
        weight_sum = float(raw_weights.fillna(0.0).sum())
        scale = 1.0 / weight_sum if weight_sum > 1.0 else 1.0
        spent = 0.0
        rows = []
        for row_pos, (_, row) in enumerate(group.iterrows()):
            price = pd.to_numeric(row.get("last_price"), errors="coerce")
            weight = raw_weights.iloc[row_pos] * scale
            if pd.isna(price) or price <= 0 or pd.isna(weight) or weight <= 0:
                continue
            shares = _floor_lot(capital * float(weight) / float(price))
            if shares <= 0:
                continue
            value = shares * float(price)
            spent += value
            rows.append({
                "strategy": strategy, "bond_code": str(row["bond_code"]).zfill(6),
                "bond_name": name_map.get(str(row["bond_code"]).zfill(6), ""),
                "shares": shares, "last_price": float(price),
                "market_value": value, "current_weight": value / capital,
                "target_weight": float(row.get("target_weight", weight)),
                "updated_at": day, "valuation_at": day,
            })
        cash = max(capital - spent, 0.0)
        accounts.append({
            "strategy": strategy, "cash": cash, "initial_capital": capital,
            "updated_at": day, "source": "MIGRATED_WEIGHT_SNAPSHOT",
        })
        positions.extend(rows)
    _write(ACCOUNTS_PATH, pd.DataFrame(accounts), ACCOUNT_COLUMNS)
    _write(POSITIONS_PATH, pd.DataFrame(positions), POSITION_COLUMNS)
    _write(PENDING_PATH, pd.DataFrame(columns=PENDING_COLUMNS), PENDING_COLUMNS)
    _write(FILLS_PATH, pd.DataFrame(columns=FILL_COLUMNS), FILL_COLUMNS)
    _write(NAV_PATH, pd.DataFrame(columns=NAV_COLUMNS), NAV_COLUMNS)
    _write(ACTIONS_PATH, pd.DataFrame(columns=ACTION_COLUMNS), ACTION_COLUMNS)
    snapshot_nav(day, source="MIGRATED_WEIGHT_SNAPSHOT")
    return {"migrated": True, "strategies": len(accounts), "positions": len(positions)}


def _strategy_state(strategy: str) -> tuple[pd.Series, pd.DataFrame]:
    accounts = _read(ACCOUNTS_PATH, ACCOUNT_COLUMNS)
    positions = _read(POSITIONS_PATH, POSITION_COLUMNS)
    account = accounts[accounts["strategy"] == strategy]
    if account.empty:
        raise ValueError(f"现实纸面账户未初始化：{strategy}")
    return account.iloc[0].copy(), positions[positions["strategy"] == strategy].copy()


def stage_orders(strategy: str, signal_date: str, target: pd.Series,
                 price_map: dict[str, float], name_map: dict[str, str] | None = None,
                 order_revision: str = "", risk_codes: set[str] | None = None) -> pd.DataFrame:
    """冻结目标并生成整手订单，旧未完成指令由新信号覆盖。"""
    if not is_initialized():
        return pd.DataFrame(columns=PENDING_COLUMNS)
    risk_codes = {str(code).zfill(6) for code in (risk_codes or set())}
    target = pd.Series(
        pd.to_numeric(target, errors="coerce").fillna(0.0).to_numpy(),
        index=[str(code).zfill(6) for code in target.index],
        dtype=float,
    ).groupby(level=0).sum().clip(lower=0.0)
    target_sum = float(target.sum())
    if target_sum > 1.0:
        target = target / target_sum
    account, positions = _strategy_state(strategy)
    cash = float(account["cash"])
    pos = positions.set_index("bond_code") if len(positions) else pd.DataFrame()
    current_value = 0.0
    for _, row in positions.iterrows():
        code = str(row["bond_code"])
        px = pd.to_numeric(price_map.get(code), errors="coerce")
        if pd.isna(px) or px <= 0:
            px = pd.to_numeric(row["last_price"], errors="coerce")
        if pd.isna(px) or px <= 0:
            raise ValueError(f"持仓 {code} 同时缺少面板价和账面最后价，无法冻结目标")
        current_value += float(row["shares"]) * px
    nav = cash + current_value
    codes = sorted(set(map(str, target.index)) | set(positions["bond_code"].astype(str)))
    now = dt.datetime.now().isoformat(timespec="seconds")
    rows = []
    for code in codes:
        price = pd.to_numeric(price_map.get(code), errors="coerce")
        if (pd.isna(price) or price <= 0) and code in pos.index:
            price = pd.to_numeric(pos.loc[code, "last_price"], errors="coerce")
        if pd.isna(price) or price <= 0:
            continue
        price = float(price)
        current_shares = int(float(pos.loc[code, "shares"])) if code in pos.index else 0
        target_weight = float(target.get(code, 0.0))
        target_shares = _floor_lot(nav * target_weight / price)
        delta = target_shares - current_shares
        if delta == 0:
            continue
        action = "BUY" if delta > 0 else "SELL"
        planned = abs(delta)
        rows.append({
            "order_id": "",
            "signal_date": signal_date, "strategy": strategy, "bond_code": code,
            "bond_name": (name_map or {}).get(code, ""), "action": action,
            "planned_price": price, "current_shares": current_shares,
            "target_shares": target_shares, "target_weight": target_weight, "planned_shares": planned,
            "remaining_shares": planned, "attempts": 0, "last_attempt_date": "",
            "status": "PLANNED", "order_kind": (
                "REDEMPTION_EXIT" if action == "SELL" and code in risk_codes
                and target_shares == 0 else "REBALANCE"
            ),
            "last_reason": "", "created_at": now, "updated_at": now,
        })
    if rows:
        batch_revision = _order_batch_revision(rows, order_revision)
        for row in rows:
            row["order_id"] = (
                f"{signal_date}_{strategy}_{row['bond_code']}_{batch_revision}"
            )
    all_positions = _read(POSITIONS_PATH, POSITION_COLUMNS)
    strategy_mask = all_positions["strategy"].eq(strategy)
    all_positions.loc[strategy_mask, "target_weight"] = 0.0
    for code, weight in target.items():
        mask = strategy_mask & all_positions["bond_code"].astype(str).eq(str(code))
        if mask.any():
            all_positions.loc[mask, "target_weight"] = float(weight)

    pending = _read(PENDING_PATH, PENDING_COLUMNS)
    incoming_ids = {str(row["order_id"]) for row in rows}
    existing_ids = set(pending["order_id"].fillna("").astype(str))
    overlap = incoming_ids & existing_ids
    if overlap:
        if overlap != incoming_ids:
            raise RuntimeError(
                "现实订单批次仅部分命中既有订单号，账本可能损坏，拒绝追加"
            )
        _write(POSITIONS_PATH, all_positions, POSITION_COLUMNS)
        latest = pending.drop_duplicates("order_id", keep="last").set_index("order_id")
        existing_rows = latest.loc[[row["order_id"] for row in rows]].reset_index()
        return existing_rows.reindex(columns=PENDING_COLUMNS)

    _write(POSITIONS_PATH, all_positions, POSITION_COLUMNS)
    active = pending["status"].isin(["PLANNED", "PARTIAL"])
    pending.loc[active & pending["strategy"].eq(strategy), ["status", "last_reason"]] = [
        "CANCELLED", "superseded_by_new_signal",
    ]
    pending = pd.concat([pending, pd.DataFrame(rows)], ignore_index=True)
    _write(PENDING_PATH, pending, PENDING_COLUMNS)
    return pd.DataFrame(rows, columns=PENDING_COLUMNS)


def pending_orders(today: dt.date | None = None) -> pd.DataFrame:
    pending = _read(PENDING_PATH, PENDING_COLUMNS)
    if pending.empty:
        return pending
    out = pending[pending["status"].isin(["PLANNED", "PARTIAL"])].copy()
    if today is not None:
        signal_day = pd.to_datetime(out["signal_date"], errors="coerce").dt.date
        out = out[signal_day < today]
    order = pd.Categorical(out["action"], categories=["SELL", "BUY"], ordered=True)
    return out.assign(_order=order).sort_values(["strategy", "_order", "order_id"]).drop(columns="_order")


def _previous_close_map(today: dt.date) -> dict[str, float]:
    """Load one prior close per bond once for the whole execution batch."""
    from src.data.panel import load_all

    cb = load_all("cb")
    rows = cb[cb["date"] < pd.Timestamp(today)].copy()
    if rows.empty:
        return {}
    rows["bond_code"] = rows["bond_code"].astype(str).str.zfill(6)
    rows = rows.sort_values("date").groupby("bond_code", as_index=False).tail(1)
    values = pd.to_numeric(rows["close"], errors="coerce")
    return {
        code: float(value)
        for code, value in zip(rows["bond_code"], values)
        if pd.notna(value) and value > 0
    }


def _quote_price(action: str, quote: dict, mode: str) -> tuple[float | None, float | None, str]:
    """Return raw market price, conservative execution price and source."""
    if mode == "OPEN":
        candidates = [("open", "open")]
    else:
        bid = pd.to_numeric(quote.get("buy"), errors="coerce")
        ask = pd.to_numeric(quote.get("sell"), errors="coerce")
        if pd.notna(bid) and pd.notna(ask) and bid > 0 and ask > 0 and bid >= ask:
            return None, None, "crossed_book"
        candidates = [("sell", "ask")] if action == "BUY" else [("buy", "bid")]
    market_price, source = None, "none"
    for field, label in candidates:
        try:
            value = float(quote.get(field))
        except (TypeError, ValueError):
            continue
        if np.isfinite(value) and value > 0:
            market_price, source = value, label
            break
    if market_price is None:
        return None, None, "none"
    execution_price = market_price
    if mode == "OPEN":
        slip = OPEN_SLIPPAGE_BPS / 10_000
        execution_price *= 1 + slip if action == "BUY" else 1 - slip
    return market_price, execution_price, source

def execute_pending(quotes: dict[str, dict], mode: str, today: dt.date | None = None,
                    persistent_exit_codes: set[str] | None = None,
                    allow_buys: bool = True) -> dict:
    """按卖出优先、现金约束、整手和容量限制执行待处理订单。"""
    mode = str(mode).upper()
    if mode not in {"SPOT", "OPEN"}:
        raise ValueError("mode must be SPOT or OPEN")
    today = today or dt.date.today()
    recorded_at = dt.datetime.now().astimezone().isoformat(timespec="seconds")
    execution_run_id = f"{mode.lower()}-{today.isoformat()}-{uuid.uuid4().hex[:12]}"
    persistent_exit_codes = {
        str(code).zfill(6) for code in (persistent_exit_codes or set())
    }
    todo = pending_orders(today)
    if todo.empty:
        return {"fills": 0, "remaining": 0, "failed": 0}
    accounts = _read(ACCOUNTS_PATH, ACCOUNT_COLUMNS)
    positions = _read(POSITIONS_PATH, POSITION_COLUMNS)
    pending = _read(PENDING_PATH, PENDING_COLUMNS)
    fills = _read(FILLS_PATH, FILL_COLUMNS)
    previous_closes = _previous_close_map(today)
    new_fills = []
    batch_failed = 0
    for _, order in todo.iterrows():
        strategy, code, action = order["strategy"], str(order["bond_code"]).zfill(6), order["action"]
        pidx = pending.index[pending["order_id"].eq(order["order_id"])][-1]
        quote = quotes.get(code, {})
        market_price, price, source = _quote_price(action, quote, mode)
        already_attempted = str(order.get("last_attempt_date", "")) == today.isoformat()
        if already_attempted:
            continue
        if action == "BUY" and not allow_buys:
            pending.loc[pidx, ["last_reason", "updated_at"]] = [
                "risk_guard_refresh_failed",
                dt.datetime.now().isoformat(timespec="seconds"),
            ]
            continue
        attempts = int(float(order["attempts"])) + 1
        persistent_exit = (
            action == "SELL"
            and (code in persistent_exit_codes
                 or str(order.get("order_kind", "")) == "REDEMPTION_EXIT")
        )
        reason = ""
        fill_shares = 0
        if market_price is None or price is None:
            reason = "no_quote_or_suspended"
        else:
            prev = previous_closes.get(code)
            if prev and ((action == "BUY" and market_price >= prev * 1.20 - 1e-9)
                         or (action == "SELL" and market_price <= prev * 0.80 + 1e-9)):
                reason = "price_limit"
            else:
                remaining = int(float(order["remaining_shares"]))
                volume = pd.to_numeric(quote.get("volume"), errors="coerce")
                capacity = 0
                if pd.notna(volume) and volume > 0:
                    capacity = min(remaining, _floor_lot(float(volume) * VOLUME_CAP_PCT))
                else:
                    reason = "no_reliable_volume"
                if action == "SELL":
                    held = positions[(positions["strategy"] == strategy)
                                     & (positions["bond_code"].astype(str) == code)]
                    available = int(float(held.iloc[0]["shares"])) if len(held) else 0
                    fill_shares = _floor_lot(min(remaining, capacity, available))
                else:
                    aidx = accounts.index[accounts["strategy"] == strategy][0]
                    cash = float(accounts.loc[aidx, "cash"])
                    affordable = _floor_lot(cash / (price * (1 + FEE_RATE)))
                    fill_shares = _floor_lot(min(remaining, capacity, affordable))
                if fill_shares <= 0:
                    reason = reason or "cash_or_capacity"
        if fill_shares > 0:
            gross = fill_shares * price
            fee = gross * FEE_RATE
            aidx = accounts.index[accounts["strategy"] == strategy][0]
            signed = fill_shares if action == "BUY" else -fill_shares
            accounts.loc[aidx, "cash"] = float(accounts.loc[aidx, "cash"]) - signed * price - fee
            mask = positions["strategy"].eq(strategy) & positions["bond_code"].astype(str).eq(code)
            if mask.any():
                ridx = positions.index[mask][0]
                new_shares = int(float(positions.loc[ridx, "shares"])) + signed
                if new_shares <= 0:
                    positions = positions.drop(index=ridx)
                else:
                    positions.loc[ridx, [
                        "shares", "last_price", "updated_at", "valuation_at",
                    ]] = [
                        new_shares, price, today.isoformat(), today.isoformat(),
                    ]
            elif action == "BUY":
                positions = pd.concat([positions, pd.DataFrame([{
                    "strategy": strategy, "bond_code": code, "bond_name": order["bond_name"],
                    "shares": fill_shares, "last_price": price, "market_value": fill_shares * price,
                    "current_weight": 0.0, "target_weight": float(order["target_weight"]),
                    "updated_at": today.isoformat(), "valuation_at": today.isoformat(),
                }])], ignore_index=True)
            remaining = int(float(order["remaining_shares"])) - fill_shares
            fill_status = "FILLED" if remaining <= 0 else "PARTIAL"
            if remaining <= 0:
                status = "FILLED"
                reason = "filled"
            elif persistent_exit:
                status = "PARTIAL"
                reason = "redemption_exit_partial_retry"
            elif attempts >= MAX_ATTEMPTS:
                status = "FAILED"
                reason = "retry_exhausted_after_partial"
                batch_failed += 1
            else:
                status = "PARTIAL"
                reason = "capacity_or_cash_partial"
            new_fills.append({
                "fill_id": uuid.uuid4().hex, "order_id": order["order_id"],
                "signal_date": order["signal_date"], "execution_date": today.isoformat(),
                "strategy": strategy, "bond_code": code, "bond_name": order["bond_name"],
                "action": action, "price": price, "shares": fill_shares,
                "gross_amount": gross, "fee": fee, "price_source": source,
                "evidence_class": (
                    EVIDENCE_LIVE_PROXY if mode == "SPOT"
                    else EVIDENCE_RECONSTRUCTION
                ),
                "recorded_at": recorded_at,
                "quote_timestamp": (
                    f"{today.isoformat()}T{str(quote.get('ticktime', '')).strip()}"
                    if mode == "SPOT" and str(quote.get("ticktime", "")).strip()
                    else f"{today.isoformat()}T09:30:00" if mode == "OPEN" else ""
                ),
                "run_id": execution_run_id,
                "status": fill_status, "reason": reason,
                "notes": f"REALISTIC_PAPER_{mode}({source}@{quote.get('ticktime', '')})",
            })
        else:
            remaining = int(float(order["remaining_shares"]))
            if persistent_exit:
                status = "PLANNED"
            else:
                status = "FAILED" if attempts >= MAX_ATTEMPTS else "PLANNED"
                batch_failed += int(status == "FAILED")
        pending.loc[pidx, [
            "remaining_shares", "attempts", "last_attempt_date", "status",
            "last_reason", "updated_at",
        ]] = [
            remaining, attempts, today.isoformat(), status, reason,
            dt.datetime.now().isoformat(timespec="seconds"),
        ]
    if new_fills:
        fills = pd.concat([fills, pd.DataFrame(new_fills)], ignore_index=True)
    accounts["updated_at"] = today.isoformat()
    _write(ACCOUNTS_PATH, accounts, ACCOUNT_COLUMNS)
    _write(POSITIONS_PATH, positions, POSITION_COLUMNS)
    _write(PENDING_PATH, pending, PENDING_COLUMNS)
    _write(FILLS_PATH, fills, FILL_COLUMNS)
    nav_source = f"REALISTIC_PAPER_{mode}"
    if mode == "SPOT" and not new_fills:
        nav_source = (f"REALISTIC_PAPER_{mode}_NO_FRESH_QUOTES"
                      if not quotes else f"REALISTIC_PAPER_{mode}_NO_FILL")
    snapshot_nav(today.isoformat(), quotes=quotes, source=nav_source)
    active = pending["status"].isin(["PLANNED", "PARTIAL"])
    return {
        "fills": len(new_fills), "remaining": int(active.sum()),
        "failed": batch_failed,
    }


def enforce_redemption_guard(guard: pd.DataFrame, today: dt.date | None = None,
                             fresh: bool = True) -> dict:
    """Reconcile executable orders with the latest live redemption guard.

    Known blocked buys are cancelled, held blocked bonds always have a persistent
    sell order, and a freshly cleared risk cancels only orders explicitly tagged
    as redemption exits. This is an execution-boundary safety net, not a strategy
    rebalance.
    """
    if not is_initialized():
        return {"cancelled_buys": 0, "cancelled_exits": 0,
                "superseded_sells": 0, "staged_exits": 0}
    from src.paper_trading.redemption_guard import blocked_codes

    today = today or dt.date.today()
    blocked = blocked_codes(guard)
    pending = _read(PENDING_PATH, PENDING_COLUMNS)
    positions = _read(POSITIONS_PATH, POSITION_COLUMNS)
    active = pending["status"].isin(["PLANNED", "PARTIAL"])
    codes = pending["bond_code"].astype(str).str.zfill(6)

    blocked_buys = active & pending["action"].eq("BUY") & codes.isin(blocked)
    cancelled_buys = int(blocked_buys.sum())
    if cancelled_buys:
        pending.loc[blocked_buys, ["status", "last_reason"]] = [
            "CANCELLED", "blocked_by_redemption_guard",
        ]

    cancelled_exits = 0
    if fresh:
        cleared = (active & pending["order_kind"].eq("REDEMPTION_EXIT")
                   & ~codes.isin(blocked))
        cancelled_exits = int(cleared.sum())
        if cancelled_exits:
            pending.loc[cleared, ["status", "last_reason"]] = [
                "CANCELLED", "redemption_risk_cleared",
            ]

    revision_payload = ",".join(sorted(blocked)).encode("ascii")
    revision = hashlib.sha1(revision_payload).hexdigest()[:8] if blocked else ""
    evidence = guard.copy()
    if not evidence.empty:
        evidence["bond_code"] = evidence["bond_code"].astype(str).str.zfill(6)
        evidence = evidence.drop_duplicates("bond_code", keep="last").set_index("bond_code")
    now = dt.datetime.now().isoformat(timespec="seconds")
    rows = []
    superseded_sells = 0
    for _, position in positions.iterrows():
        code = str(position["bond_code"]).zfill(6)
        if code not in blocked or int(float(position["shares"])) <= 0:
            continue
        strategy = str(position["strategy"])
        active = pending["status"].isin(["PLANNED", "PARTIAL"])
        same_sell = (active & pending["strategy"].eq(strategy)
                     & pending["bond_code"].astype(str).str.zfill(6).eq(code)
                     & pending["action"].eq("SELL"))
        same_risk_exit = same_sell & pending["order_kind"].eq("REDEMPTION_EXIT")
        if same_risk_exit.any():
            continue
        if same_sell.any():
            # A normal rebalance SELL may leave a non-zero target. Cancel it and
            # replace it with a versioned full exit instead of merely relabeling it.
            superseded_sells += int(same_sell.sum())
            pending.loc[same_sell, ["status", "last_reason", "updated_at"]] = [
                "CANCELLED", "superseded_by_redemption_exit", now,
            ]
        announcement = (evidence.loc[code].get("announcement_date", "")
                        if code in evidence.index else "")
        announcement_day = pd.to_datetime(announcement, errors="coerce")
        if pd.notna(announcement_day) and announcement_day.date() < today:
            signal_date = announcement_day.date().isoformat()
        else:
            signal_date = (today - dt.timedelta(days=1)).isoformat()
        shares = int(float(position["shares"]))
        price = float(position["last_price"])
        rows.append({
            "order_id": f"{signal_date}_{strategy}_{code}_redeem_{revision}_risk",
            "signal_date": signal_date, "strategy": strategy, "bond_code": code,
            "bond_name": position.get("bond_name", ""), "action": "SELL",
            "planned_price": price, "current_shares": shares, "target_shares": 0,
            "target_weight": 0.0, "planned_shares": shares,
            "remaining_shares": shares, "attempts": 0, "last_attempt_date": "",
            "status": "PLANNED", "last_reason": "", "order_kind": "REDEMPTION_EXIT",
            "created_at": now, "updated_at": now,
        })
    if rows:
        pending = pd.concat([pending, pd.DataFrame(rows)], ignore_index=True)
    _write(PENDING_PATH, pending, PENDING_COLUMNS)
    return {
        "cancelled_buys": cancelled_buys,
        "cancelled_exits": cancelled_exits,
        "superseded_sells": superseded_sells,
        "staged_exits": len(rows),
    }


def snapshot_nav(date: str, quotes: dict[str, dict] | None = None,
                 source: str = "DAILY_CLOSE") -> pd.DataFrame:
    accounts = _read(ACCOUNTS_PATH, ACCOUNT_COLUMNS)
    positions = _read(POSITIONS_PATH, POSITION_COLUMNS)
    rows = []
    for _, account in accounts.iterrows():
        strategy = account["strategy"]
        group = positions[positions["strategy"] == strategy].copy()
        market = 0.0
        for ridx, row in group.iterrows():
            code = str(row["bond_code"]).zfill(6)
            quote = (quotes or {}).get(code, {})
            quote_price = quote.get("trade")
            price = quote_price if quote_price is not None else row["last_price"]
            fresh_quote = quote_price is not None
            try:
                price = float(price)
            except (TypeError, ValueError):
                price = float(row["last_price"])
                fresh_quote = False
            if not np.isfinite(price) or price <= 0:
                price = float(row["last_price"])
                fresh_quote = False
            value = float(row["shares"]) * price
            market += value
            positions.loc[ridx, ["last_price", "market_value"]] = [price, value]
            if fresh_quote:
                positions.loc[ridx, "valuation_at"] = str(
                    quote.get("valuation_at") or date
                )
        cash = float(account["cash"])
        nav = cash + market
        if nav > 0 and len(group):
            mask = positions["strategy"] == strategy
            positions.loc[mask, "current_weight"] = (
                pd.to_numeric(positions.loc[mask, "market_value"]) / nav
            )
        rows.append({
            "date": date, "strategy": strategy, "nav": nav, "cash": cash,
            "market_value": market, "source": source,
        })
    nav_log = _read(NAV_PATH, NAV_COLUMNS)
    keys = {(str(r["date"]), r["strategy"]) for r in rows}
    if len(nav_log):
        keep = ~nav_log.apply(lambda r: (str(r["date"]), r["strategy"]) in keys, axis=1)
        nav_log = nav_log[keep]
    nav_log = pd.concat([nav_log, pd.DataFrame(rows)], ignore_index=True)
    _write(POSITIONS_PATH, positions, POSITION_COLUMNS)
    _write(NAV_PATH, nav_log, NAV_COLUMNS)
    return pd.DataFrame(rows)


def apply_corporate_actions(as_of: str) -> dict:
    """Apply explicit, auditable cash events; never infer a default from missing prices."""
    actions = _read(ACTIONS_PATH, ACTION_COLUMNS)
    if actions.empty:
        return {"applied": 0, "failed": 0}
    accounts = _read(ACCOUNTS_PATH, ACCOUNT_COLUMNS)
    positions = _read(POSITIONS_PATH, POSITION_COLUMNS)
    event_dates = pd.to_datetime(actions["date"], errors="coerce")
    due = actions["status"].isin(["", "PLANNED"]) & (event_dates <= pd.Timestamp(as_of))
    applied = failed = 0
    close_types = {"REDEMPTION", "MATURITY", "PUT", "DELIST", "DEFAULT_RECOVERY", "DEFAULT_ZERO"}
    due_actions = actions[due].copy()
    due_actions["_event_date"] = pd.to_datetime(due_actions["date"], errors="coerce")
    due_actions["_priority"] = due_actions["event_type"].astype(str).str.upper().ne("COUPON").astype(int)
    due_actions = due_actions.sort_values(["_event_date", "_priority", "event_id"])
    seen_event_ids = set(
        actions.loc[actions["status"].eq("APPLIED"), "event_id"].astype(str).str.strip()
    )
    valid_indices = []
    for idx, event in due_actions.iterrows():
        event_id = str(event["event_id"]).strip()
        if not event_id or event_id in seen_event_ids:
            reason = "missing_event_id" if not event_id else "duplicate_event_id"
            actions.loc[idx, ["status", "notes", "applied_at"]] = [
                "FAILED", f"{event.get('notes', '')}|{reason}".strip("|"),
                dt.datetime.now().isoformat(timespec="seconds"),
            ]
            failed += 1
            continue
        seen_event_ids.add(event_id)
        valid_indices.append(idx)
    due_actions = due_actions.loc[valid_indices]
    for idx, event in due_actions.iterrows():
        strategy = event["strategy"]
        code = str(event["bond_code"]).zfill(6)
        event_type = str(event["event_type"]).upper()
        pmask = positions["strategy"].eq(strategy) & positions["bond_code"].astype(str).eq(code)
        amask = accounts["strategy"].eq(strategy)
        if not pmask.any() or not amask.any() or event_type not in close_types | {"COUPON"}:
            actions.loc[idx, ["status", "notes", "applied_at"]] = [
                "FAILED", f"{event.get('notes', '')}|position_or_event_missing".strip("|"),
                dt.datetime.now().isoformat(timespec="seconds"),
            ]
            failed += 1
            continue
        cash_per_share = pd.to_numeric(event["cash_per_share"], errors="coerce")
        if pd.isna(cash_per_share) or cash_per_share < 0:
            actions.loc[idx, ["status", "notes", "applied_at"]] = [
                "FAILED", f"{event.get('notes', '')}|invalid_cash_per_share".strip("|"),
                dt.datetime.now().isoformat(timespec="seconds"),
            ]
            failed += 1
            continue
        shares = float(positions.loc[pmask, "shares"].iloc[0])
        aidx = accounts.index[amask][0]
        cash_amount = shares * float(cash_per_share)
        accounts.loc[aidx, "cash"] = float(accounts.loc[aidx, "cash"]) + cash_amount
        accounts.loc[aidx, "updated_at"] = as_of
        if event_type in close_types:
            positions = positions.loc[~pmask].copy()
        actions.loc[
            idx,
            ["status", "applied_date", "shares", "cash_amount", "applied_at"],
        ] = [
            "APPLIED",
            as_of,
            shares,
            cash_amount,
            dt.datetime.now().isoformat(timespec="seconds"),
        ]
        applied += 1
    _write(ACCOUNTS_PATH, accounts, ACCOUNT_COLUMNS)
    _write(POSITIONS_PATH, positions, POSITION_COLUMNS)
    _write(ACTIONS_PATH, actions, ACTION_COLUMNS)
    return {"applied": applied, "failed": failed}


def snapshot_from_panel(as_of: str | None = None) -> pd.DataFrame:
    """Mark executable accounts once per panel day, even when there are no orders."""
    panel_path = DATA_DIR / "daily" / "double_low_panel.csv"
    if not is_initialized() or not panel_path.exists():
        return pd.DataFrame(columns=NAV_COLUMNS)
    panel = pd.read_csv(panel_path, dtype={"bond_code": str}, parse_dates=["date"])
    if as_of is not None:
        panel = panel[panel["date"] <= pd.Timestamp(as_of)]
    if panel.empty:
        return pd.DataFrame(columns=NAV_COLUMNS)
    mark_date = pd.Timestamp(panel["date"].max()).date().isoformat()
    existing_nav = _read(NAV_PATH, NAV_COLUMNS)
    migration_same_day = existing_nav[
        existing_nav["date"].eq(mark_date)
        & existing_nav["source"].eq("MIGRATED_WEIGHT_SNAPSHOT")
    ]
    if not migration_same_day.empty:
        return migration_same_day.copy()
    migration_dates = existing_nav.loc[
        existing_nav["source"].eq("MIGRATED_WEIGHT_SNAPSHOT"), "date"
    ]
    if len(migration_dates) and mark_date < migration_dates.min():
        return pd.DataFrame(columns=NAV_COLUMNS)
    apply_corporate_actions(mark_date)
    latest = (panel.sort_values(["bond_code", "date"])
              .drop_duplicates("bond_code", keep="last"))
    quotes = {}
    for _, row in latest.iterrows():
        price = pd.to_numeric(row.get("bond_price"), errors="coerce")
        if pd.notna(price) and price > 0:
            quotes[str(row["bond_code"]).zfill(6)] = {
                "trade": float(price),
                "valuation_at": pd.Timestamp(row["date"]).date().isoformat(),
            }
    return snapshot_nav(mark_date, quotes=quotes, source="PANEL_CLOSE")


def current_weights(strategy: str) -> pd.Series:
    """Actual current weights used by the next signal's holding buffer."""
    if not is_initialized():
        return pd.Series(dtype=float)
    positions = _read(POSITIONS_PATH, POSITION_COLUMNS)
    held = positions[positions["strategy"].eq(strategy)].copy()
    if held.empty:
        return pd.Series(dtype=float)
    weights = pd.to_numeric(held["current_weight"], errors="coerce").fillna(0.0)
    return pd.Series(weights.values, index=held["bond_code"].astype(str)).groupby(level=0).sum()


def account_summary() -> dict:
    if not is_initialized():
        return {}
    accounts = _read(ACCOUNTS_PATH, ACCOUNT_COLUMNS)
    positions = _read(POSITIONS_PATH, POSITION_COLUMNS)
    nav = _read(NAV_PATH, NAV_COLUMNS)
    out = {"accounts": {}, "holdings": {}, "nav": {}}
    for _, account in accounts.iterrows():
        strategy = account["strategy"]
        latest = nav[nav["strategy"] == strategy].sort_values("date").tail(1)
        nav_value = float(latest.iloc[0]["nav"]) if len(latest) else float(account["initial_capital"])
        cash = float(account["cash"])
        out["accounts"][strategy] = {
            "nav": nav_value, "cash": cash,
            "cash_pct": round(cash / nav_value * 100, 2) if nav_value > 0 else None,
        }
        held = positions[positions["strategy"] == strategy].copy()
        if len(held):
            out["holdings"][strategy] = held.sort_values("market_value", ascending=False)
        hist = nav[nav["strategy"] == strategy].copy()
        if len(hist):
            hist["date"] = pd.to_datetime(hist["date"])
            out["nav"][strategy] = hist.set_index("date")["nav"].sort_index()
    return out


def main() -> None:
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--migrate", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--repair-duplicate-pending-ids",
        action="store_true",
        help="仅在重复订单号未被成交表引用时，为历史重复行补唯一后缀",
    )
    parser.add_argument("--apply-actions-as-of",
                        help="应用不晚于 YYYY-MM-DD 的显式公司行为")
    parser.add_argument("--snapshot-as-of",
                        help="应用公司行为并按不晚于 YYYY-MM-DD 的最新面板盯市")
    parser.add_argument("--enforce-redemption-as-of",
                        help="用当天新鲜强赎守门取消买单并补齐退出单；不执行成交")
    args = parser.parse_args()
    if args.migrate:
        print(migrate_from_legacy(overwrite=args.overwrite))
    if args.repair_duplicate_pending_ids:
        print(repair_duplicate_pending_order_ids())
    if args.apply_actions_as_of:
        print(apply_corporate_actions(args.apply_actions_as_of))
    if args.snapshot_as_of:
        print(snapshot_from_panel(args.snapshot_as_of).to_dict("records"))
    if args.enforce_redemption_as_of:
        from src.paper_trading.redemption_guard import load_guard

        as_of = dt.date.fromisoformat(args.enforce_redemption_as_of)
        guard = load_guard(require_fresh=True, as_of=as_of)
        print(enforce_redemption_guard(guard, as_of, fresh=True))


if __name__ == "__main__":
    main()
