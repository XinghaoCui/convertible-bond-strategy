"""Read and validate strategy-independent corporate-action history."""
from __future__ import annotations

import datetime as dt
import json
import re
from pathlib import Path

import pandas as pd

from src.config import DATA_DIR
from src.data.fetch_corporate_action_history import (
    EVENT_COLUMNS,
    EVENT_HISTORY_PATH,
    HISTORY_CLASSIFIER_VERSION,
    HISTORY_COVERAGE_PATH,
    HISTORY_INTEGRITY_VERSION,
    HISTORY_QUERY_VERSION,
    RAW_HISTORY_PATH,
)

FORMAL_EXIT_TYPES = {"OFFICIAL_REDEEM", "OFFICIAL_MATURITY_REDEMPTION"}
REDEMPTION_GUARD_PATH = DATA_DIR / "redemption" / "redemption_guard_latest.csv"
VERIFIED_CASH_EVENT_PATH = (
    DATA_DIR / "redemption" / "terminal_verified_cash_events.csv"
)
VERIFIED_CASH_MANIFEST_PATH = (
    DATA_DIR / "redemption" / "terminal_verified_cash_events.json"
)
VERIFIED_CASH_SCHEMA_VERSION = "terminal_verified_cash_v1"
VERIFIED_CASH_EVIDENCE_LEVEL = "PDF_BODY_VERIFIED"
VERIFIED_CASH_BASIS = "OFFICIAL_PDF_GROSS_PER_BOND"
VERIFIED_CASH_EVENT_PREFIX = "verified_cash:"
ACCOUNT_DEPENDENT_RECOVERY_PATH = (
    DATA_DIR / "redemption" / "terminal_account_dependent_recovery.csv"
)
ACCOUNT_DEPENDENT_RECOVERY_MANIFEST_PATH = (
    DATA_DIR / "redemption" / "terminal_account_dependent_recovery.json"
)


def _read_state(path: Path) -> dict:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError) as exc:
        raise RuntimeError("缺少历史公司行为连续覆盖状态") from exc
    if not isinstance(value, dict):
        raise RuntimeError("历史公司行为覆盖状态格式错误")
    return value


def _sha256(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _validate_source_hash(source: object, *, label: str) -> None:
    if not isinstance(source, dict):
        raise RuntimeError(f"verified terminal cash manifest has no {label}")
    path_text = str(source.get("path", "")).strip()
    expected = str(source.get("sha256", "")).strip().lower()
    if not path_text or not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise RuntimeError(
            f"verified terminal cash manifest has invalid {label} fingerprint"
        )
    path = Path(path_text)
    if not path.exists() or _sha256(path) != expected:
        raise RuntimeError(
            f"verified terminal cash source changed: {label}; regenerate promotion"
        )


def _load_verified_cash_events(
    *,
    base_events: pd.DataFrame,
    base_path: Path,
    event_path: Path,
    manifest_path: Path,
) -> pd.DataFrame:
    event_path = Path(event_path)
    manifest_path = Path(manifest_path)
    if not event_path.exists() and not manifest_path.exists():
        return pd.DataFrame(columns=EVENT_COLUMNS)
    if not event_path.exists() or not manifest_path.exists():
        raise RuntimeError(
            "verified terminal cash sidecar is incomplete; regenerate promotion"
        )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, TypeError, ValueError) as exc:
        raise RuntimeError("verified terminal cash manifest is invalid") from exc
    if not isinstance(manifest, dict):
        raise RuntimeError("verified terminal cash manifest is invalid")
    if manifest.get("schema_version") != VERIFIED_CASH_SCHEMA_VERSION:
        raise RuntimeError("verified terminal cash schema version is stale")

    expected_output_hash = str(manifest.get("output_sha256", "")).lower()
    if (
        not re.fullmatch(r"[0-9a-f]{64}", expected_output_hash)
        or _sha256(event_path) != expected_output_hash
    ):
        raise RuntimeError("verified terminal cash sidecar hash mismatch")
    inputs = manifest.get("inputs")
    if not isinstance(inputs, dict):
        raise RuntimeError("verified terminal cash manifest has no inputs")
    _validate_source_hash(inputs.get("corporate_action_history"), label="history")
    _validate_source_hash(inputs.get("review_queue"), label="review queue")
    pdf_sources = inputs.get("pdf_extract_files")
    if not isinstance(pdf_sources, list) or not pdf_sources:
        raise RuntimeError("verified terminal cash manifest has no PDF sources")
    for index, source in enumerate(pdf_sources):
        _validate_source_hash(source, label=f"PDF source {index + 1}")

    history_source = inputs["corporate_action_history"]
    if Path(str(history_source["path"])).resolve() != Path(base_path).resolve():
        raise RuntimeError("verified terminal cash history path mismatch")

    rows = pd.read_csv(event_path, dtype=str, keep_default_na=False)
    missing = set(EVENT_COLUMNS) - set(rows.columns)
    if missing:
        raise RuntimeError(
            f"verified terminal cash sidecar missing columns: {sorted(missing)}"
        )
    rows = rows.reindex(columns=EVENT_COLUMNS).fillna("")
    if int(manifest.get("event_count", -1)) != len(rows):
        raise RuntimeError("verified terminal cash row count mismatch")
    if int(manifest.get("bond_count", -1)) != rows["bond_code"].nunique():
        raise RuntimeError("verified terminal cash bond count mismatch")
    if rows.empty:
        return rows

    rows["bond_code"] = rows["bond_code"].astype(str).str.zfill(6)
    cash = pd.to_numeric(rows["cash_per_bond"], errors="coerce")
    known = pd.to_datetime(
        rows["known_at"], errors="coerce", format="mixed", utc=True
    )
    effective = pd.to_datetime(
        rows["effective_date"], errors="coerce", format="mixed", utc=True
    )
    reviewed = pd.to_datetime(
        rows["reviewed_at"], errors="coerce", format="mixed", utc=True
    )
    valid = (
        rows["event_id"].str.startswith(VERIFIED_CASH_EVENT_PREFIX)
        & rows["event_id"].str.len().gt(len(VERIFIED_CASH_EVENT_PREFIX))
        & rows["announcement_id"].ne("")
        & rows["bond_code"].str.fullmatch(r"\d{6}")
        & rows["event_type"].isin(FORMAL_EXIT_TYPES)
        & rows["event_stage"].isin({"IMPLEMENTATION", "RESULT"})
        & rows["action"].eq("CASH_SETTLE")
        & rows["cash_basis"].eq(VERIFIED_CASH_BASIS)
        & rows["evidence_level"].eq(VERIFIED_CASH_EVIDENCE_LEVEL)
        & rows["match_state"].eq("MATCHED")
        & rows["status"].eq("ACTIVE")
        & cash.notna()
        & cash.between(80, 200)
        & known.notna()
        & effective.notna()
        & known.le(effective)
        & rows["source_pdf_sha256"].str.lower().str.fullmatch(r"[0-9a-f]{64}")
        & rows["review_fingerprint"].str.lower().str.fullmatch(r"[0-9a-f]{64}")
        & rows["reviewer"].ne("")
        & reviewed.notna()
        & rows["announcement_url"].str.match(r"https?://", case=False)
    )
    if not valid.all():
        raise RuntimeError("verified terminal cash sidecar contains invalid rows")
    if rows["event_id"].duplicated().any() or rows["bond_code"].duplicated().any():
        raise RuntimeError("verified terminal cash sidecar has duplicate identities")
    if set(rows["event_id"]) & set(base_events["event_id"].astype(str)):
        raise RuntimeError("verified terminal cash event identities collide with history")
    return rows


def load_account_dependent_recovery(
    path: Path = ACCOUNT_DEPENDENT_RECOVERY_PATH,
    manifest_path: Path = ACCOUNT_DEPENDENT_RECOVERY_MANIFEST_PATH,
) -> pd.DataFrame:
    """Load hashed account-dependent recovery evidence for conditional use.

    The returned rows are not universal cash events. The backtest engine may
    settle one only after converting its actual position to a complete creditor
    claim and proving that claim is inside the official all-cash tier.
    """
    from src.data.build_terminal_account_dependent_recovery import (
        OUTPUT_COLUMNS,
        SCHEMA_VERSION,
        SOURCE_PATH,
        validate_output,
    )

    path = Path(path)
    manifest_path = Path(manifest_path)
    if not path.exists() or not manifest_path.exists():
        raise FileNotFoundError(
            "缺少账户依赖型重整清偿侧车或其完整性清单"
        )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, TypeError, ValueError) as exc:
        raise RuntimeError("账户依赖型重整清偿清单格式错误") from exc
    if not isinstance(manifest, dict):
        raise RuntimeError("账户依赖型重整清偿清单格式错误")
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise RuntimeError("账户依赖型重整清偿侧车版本过期，需重新构建")
    expected_output_hash = str(manifest.get("output_sha256", "")).lower()
    if (
        not re.fullmatch(r"[0-9a-f]{64}", expected_output_hash)
        or _sha256(path) != expected_output_hash
    ):
        raise RuntimeError("账户依赖型重整清偿侧车哈希不一致")
    source_path = Path(str(manifest.get("source_path", "")))
    expected_source_hash = str(manifest.get("source_sha256", "")).lower()
    if (
        source_path.resolve() != Path(SOURCE_PATH).resolve()
        or not source_path.exists()
        or not re.fullmatch(r"[0-9a-f]{64}", expected_source_hash)
        or _sha256(source_path) != expected_source_hash
    ):
        raise RuntimeError("账户依赖型重整清偿来源发生变化，需重新构建")

    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = set(OUTPUT_COLUMNS) - set(rows.columns)
    if missing:
        raise RuntimeError(
            f"账户依赖型重整清偿侧车缺列：{sorted(missing)}"
        )
    try:
        rows = validate_output(rows.reindex(columns=OUTPUT_COLUMNS))
    except ValueError as exc:
        raise RuntimeError("账户依赖型重整清偿侧车未通过校验") from exc
    if int(manifest.get("record_count", -1)) != len(rows):
        raise RuntimeError("账户依赖型重整清偿侧车行数不一致")
    return rows


def _validate_integrity(
    events: pd.DataFrame,
    state: dict,
    *,
    event_path: Path,
    raw_path: Path,
) -> None:
    if state.get("integrity_version") != HISTORY_INTEGRITY_VERSION:
        raise RuntimeError("历史公司行为覆盖状态缺少当前完整性版本")
    if state.get("classifier_version") != HISTORY_CLASSIFIER_VERSION:
        raise RuntimeError("历史公司行为事件分类器版本已过期，需从原始缓存重建")
    required = {
        "raw_documents",
        "matched_events",
        "raw_sha256",
        "event_sha256",
    }
    missing = required - set(state)
    if missing:
        raise RuntimeError(
            f"历史公司行为覆盖状态缺少完整性字段：{sorted(missing)}"
        )
    if not raw_path.exists():
        raise RuntimeError("历史公司行为原始公告缓存缺失")
    if int(state["matched_events"]) != len(events):
        raise RuntimeError("历史公司行为事件行数与覆盖状态不一致")
    if str(state["event_sha256"]) != _sha256(event_path):
        raise RuntimeError("历史公司行为事件文件哈希与覆盖状态不一致")
    if str(state["raw_sha256"]) != _sha256(raw_path):
        raise RuntimeError("历史公司行为原始文件哈希与覆盖状态不一致")


def load_history(path: Path = EVENT_HISTORY_PATH, *, require_complete: bool = False,
                 start: str | dt.date | pd.Timestamp | None = None,
                 through: str | dt.date | pd.Timestamp | None = None,
                 coverage_path: Path = HISTORY_COVERAGE_PATH,
                 raw_path: Path = RAW_HISTORY_PATH,
                 include_verified_cash: bool = True,
                 verified_cash_path: Path | None = None,
                 verified_cash_manifest_path: Path | None = None) -> pd.DataFrame:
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
        _validate_integrity(
            events,
            state,
            event_path=path,
            raw_path=Path(raw_path),
        )
    if include_verified_cash:
        use_default_sidecar = path.resolve() == EVENT_HISTORY_PATH.resolve()
        sidecar_path = (
            Path(verified_cash_path)
            if verified_cash_path is not None
            else VERIFIED_CASH_EVENT_PATH if use_default_sidecar else None
        )
        sidecar_manifest = (
            Path(verified_cash_manifest_path)
            if verified_cash_manifest_path is not None
            else VERIFIED_CASH_MANIFEST_PATH if use_default_sidecar else None
        )
        if sidecar_path is not None and sidecar_manifest is not None:
            verified = _load_verified_cash_events(
                base_events=events,
                base_path=path,
                event_path=sidecar_path,
                manifest_path=sidecar_manifest,
            )
            if not verified.empty:
                events = pd.concat([events, verified], ignore_index=True).reindex(
                    columns=EVENT_COLUMNS
                )
    return events


def load_verified_last_trade_dates(
    path: Path = REDEMPTION_GUARD_PATH,
) -> dict[str, pd.Timestamp]:
    """Load only official last-trading dates; unverified snapshot fields are ignored."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"缺少官方强赎核验快照：{path}")
    raw = pd.read_csv(path, dtype={"bond_code": str})
    required = {"bond_code", "last_trade_date", "verification_state"}
    missing = required - set(raw.columns)
    if missing:
        raise RuntimeError(f"强赎核验快照缺列：{sorted(missing)}")
    dates = pd.to_datetime(raw["last_trade_date"], errors="coerce")
    official = raw["verification_state"].astype(str).eq("OFFICIAL") & dates.notna()
    return {
        str(code).zfill(6): pd.Timestamp(day).normalize()
        for code, day in zip(raw.loc[official, "bond_code"], dates[official])
    }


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
