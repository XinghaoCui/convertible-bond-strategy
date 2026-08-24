"""Shared historical-account contract used by formal strategy reports."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

import pandas as pd

from src.config import DATA_DIR


FORMAL_N_HOLD = 20
FORMAL_FREQUENCY = "W"
FORMAL_COST_BPS = 10.0
FORMAL_BUFFER_MULT = 2.0
FORMAL_TERMINAL_VALUE_POLICY = "freeze"
FORMAL_TERMINAL_EVIDENCE_MODE = "strict"
FORMAL_ACCOUNT_CAPITAL_CNY = 100_000.0
FORMAL_ACCOUNT_MODEL = "continuous_weight_research_path"

FORMAL_BACKTEST_CONTRACT = {
    "eligibility": "main_strategy_eligible",
    "rebalance_frequency": FORMAL_FREQUENCY,
    "signal_targets_frozen": True,
    "execution": "next_trading_day_open",
    "n_hold": FORMAL_N_HOLD,
    "buffer_mult": FORMAL_BUFFER_MULT,
    "one_way_cost_bps": FORMAL_COST_BPS,
    "terminal_value_policy": FORMAL_TERMINAL_VALUE_POLICY,
    "terminal_evidence_mode": FORMAL_TERMINAL_EVIDENCE_MODE,
    "terminal_account_capital_cny": FORMAL_ACCOUNT_CAPITAL_CNY,
    "account_model": FORMAL_ACCOUNT_MODEL,
    "executable_account": False,
    "corporate_action_history": "complete_required",
    "last_trade_dates": "official_verified_only",
    "account_dependent_recovery": True,
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_terminal_gate(
    index: pd.DatetimeIndex,
    *,
    data_dir: Path = DATA_DIR,
) -> dict:
    """Require the identity-bound all-market terminal audit to be READY."""
    redemption_dir = Path(data_dir) / "redemption"
    json_path = redemption_dir / "terminal_evidence_gap_manifest.json"
    csv_path = redemption_dir / "terminal_evidence_gap_manifest.csv"
    try:
        payload = json.loads(json_path.read_text(encoding="utf-8"))
    except (OSError, TypeError, ValueError) as exc:
        raise RuntimeError("terminal evidence gate manifest is missing or invalid") from exc
    if not isinstance(payload, dict):
        raise RuntimeError("terminal evidence gate manifest is invalid")
    if payload.get("gate_status") != "READY":
        raise RuntimeError(
            "terminal evidence all-market gate is not READY: "
            f"{payload.get('gate_status', 'MISSING')}"
        )
    if payload.get("official_universe_binding_status") != "BOUND":
        raise RuntimeError("terminal evidence gate is not identity-bound")
    if int(payload.get("coverage_blocker_count", -1)) != 0:
        raise RuntimeError("terminal evidence gate has coverage blockers")
    if payload.get("verified_cash_sidecar_loaded") is not True:
        raise RuntimeError("terminal evidence gate did not load verified cash")

    recorded_csv = str(payload.get("manifest_csv", "")).strip()
    expected_hash = str(payload.get("manifest_csv_sha256", "")).strip().lower()
    semantic_hash = str(payload.get("manifest_semantic_sha256", "")).strip().lower()
    if (
        not recorded_csv
        or Path(recorded_csv).resolve() != csv_path.resolve()
        or not re.fullmatch(r"[0-9a-f]{64}", expected_hash)
        or not re.fullmatch(r"[0-9a-f]{64}", semantic_hash)
        or not csv_path.is_file()
        or _sha256(csv_path) != expected_hash
    ):
        raise RuntimeError("terminal evidence gate CSV/JSON contract is invalid")

    from src.data.audit_terminal_evidence import (
        TERMINAL_MANIFEST_SEMANTIC_HASH_VERSION,
        terminal_manifest_semantic_sha256,
    )

    if (
        payload.get("manifest_semantic_hash_version")
        != TERMINAL_MANIFEST_SEMANTIC_HASH_VERSION
        or terminal_manifest_semantic_sha256(csv_path) != semantic_hash
    ):
        raise RuntimeError("terminal evidence gate semantic fingerprint mismatch")

    cutoff = pd.to_datetime(payload.get("market_cutoff"), errors="coerce")
    if pd.isna(cutoff):
        raise RuntimeError("terminal evidence gate cutoff is invalid")
    requested = pd.DatetimeIndex(index).dropna()
    if len(requested) and pd.Timestamp(requested.max()).normalize() > pd.Timestamp(cutoff).normalize():
        raise RuntimeError("terminal evidence gate does not cover the requested history")

    frame = pd.read_csv(csv_path, dtype=str, keep_default_na=False)
    expected_rows = int(payload.get("manifest_row_count", -1))
    if len(frame) != expected_rows or "research_status" not in frame.columns:
        raise RuntimeError("terminal evidence gate row contract changed")
    if len(frame) and not frame["research_status"].eq("READY").all():
        raise RuntimeError("terminal evidence gate contains unresolved terminal rows")
    _validate_verified_cash_sidecar(
        requested,
        data_dir=Path(data_dir),
    )
    return payload


def _validate_verified_cash_sidecar(
    index: pd.DatetimeIndex,
    *,
    data_dir: Path,
) -> None:
    """Run the same fingerprint-bound cash loader used by the event engine."""

    from src.data.corporate_actions import (
        VERIFIED_CASH_EVENT_PREFIX,
        load_history,
    )

    redemption_dir = Path(data_dir) / "redemption"
    history_path = redemption_dir / "corporate_action_history.csv"
    coverage_path = redemption_dir / "corporate_action_history_coverage.json"
    raw_path = redemption_dir / "corporate_action_history_raw.csv"
    event_path = redemption_dir / "terminal_verified_cash_events.csv"
    manifest_path = redemption_dir / "terminal_verified_cash_events.json"
    if not event_path.is_file() or not manifest_path.is_file():
        raise RuntimeError(
            "verified terminal cash sidecar is missing; all-market gate cannot be READY"
        )
    try:
        cash_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, TypeError, ValueError) as exc:
        raise RuntimeError("verified terminal cash manifest is invalid") from exc
    if not isinstance(cash_manifest, dict):
        raise RuntimeError("verified terminal cash manifest is invalid")
    recorded_output = str(cash_manifest.get("output_path", "")).strip()
    if not recorded_output or Path(recorded_output).resolve() != event_path.resolve():
        raise RuntimeError("verified terminal cash manifest points to another CSV")

    requested = pd.DatetimeIndex(index).dropna()
    start = pd.Timestamp(requested.min()) if len(requested) else None
    through = pd.Timestamp(requested.max()) if len(requested) else None
    events = load_history(
        path=history_path,
        require_complete=True,
        start=start,
        through=through,
        coverage_path=coverage_path,
        raw_path=raw_path,
        include_verified_cash=True,
        verified_cash_path=event_path,
        verified_cash_manifest_path=manifest_path,
    )
    expected = int(cash_manifest.get("event_count", -1))
    actual = int(
        events["event_id"].astype(str).str.startswith(
            VERIFIED_CASH_EVENT_PREFIX
        ).sum()
    )
    if expected < 0 or actual != expected:
        raise RuntimeError("verified terminal cash event count changed")


def formal_backtest_kwargs(
    *,
    eligible_wide: pd.DataFrame,
    target_weight_builder,
    corporate_actions: pd.DataFrame,
    account_dependent_recovery: pd.DataFrame,
    last_trade_date: dict[str, pd.Timestamp],
) -> dict:
    """Return one canonical kwargs bundle for every formal historical curve."""
    return {
        "n_hold": FORMAL_N_HOLD,
        "freq": FORMAL_FREQUENCY,
        "cost_bps": FORMAL_COST_BPS,
        "eligible_wide": eligible_wide,
        "buffer_mult": FORMAL_BUFFER_MULT,
        "target_weight_builder": target_weight_builder,
        "freeze_targets": True,
        "corporate_actions": corporate_actions,
        "account_dependent_recovery": account_dependent_recovery,
        "terminal_account_capital_cny": FORMAL_ACCOUNT_CAPITAL_CNY,
        "last_trade_date": last_trade_date,
        "terminal_value_policy": FORMAL_TERMINAL_VALUE_POLICY,
        "terminal_evidence_mode": FORMAL_TERMINAL_EVIDENCE_MODE,
    }


def load_complete_corporate_actions(
    index: pd.DatetimeIndex,
    *,
    data_dir: Path = DATA_DIR,
) -> pd.DataFrame:
    from src.data.corporate_actions import load_history

    load_terminal_gate(index, data_dir=data_dir)
    return load_history(
        require_complete=True,
        start=pd.Timestamp(index.min()),
        through=pd.Timestamp(index.max()),
    )


def load_verified_last_trade_dates(
    data_dir: Path = DATA_DIR,
) -> dict[str, pd.Timestamp]:
    from src.data.corporate_actions import load_verified_last_trade_dates as load

    return load(Path(data_dir) / "redemption" / "redemption_guard_latest.csv")


def load_account_dependent_recovery() -> pd.DataFrame:
    from src.data.corporate_actions import load_account_dependent_recovery as load

    return load()


def load_formal_terminal_context(
    index: pd.DatetimeIndex,
    *,
    data_dir: Path = DATA_DIR,
) -> dict:
    return {
        "corporate_actions": load_complete_corporate_actions(
            index,
            data_dir=data_dir,
        ),
        "account_dependent_recovery": load_account_dependent_recovery(),
        "last_trade_date": load_verified_last_trade_dates(data_dir),
    }


def strategy_backtest_error(exc: Exception) -> str:
    """Turn a strict terminal-data failure into a concise disclosure."""
    message = str(exc)
    marker = "拒绝输出历史净值："
    if marker in message:
        reasons = [item.strip() for item in message.split(marker, 1)[1].split(",")]
        codes = sorted({item.split(":", 1)[0] for item in reasons if item})
        sample = "、".join(codes[:6])
        suffix = "等" if len(codes) > 6 else ""
        return (
            f"严格终值证据尚未覆盖{len(codes)}只历史持仓券"
            f"（{sample}{suffix}），为避免制造退出价格，历史曲线暂不展示"
        )
    compact = " ".join(message.split())
    if len(compact) > 180:
        compact = compact[:177] + "..."
    return f"回测生成失败：{compact or type(exc).__name__}"
