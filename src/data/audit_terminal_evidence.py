"""Build a fail-closed evidence gap manifest for historical CB terminations.

The output is an audit sidecar.  It never creates an exit price and never
promotes PDF parser output into executable corporate-action cash.  Its purpose
is to define the exact data backlog before account backtests may leave
``BLOCKED_TERMINAL_DATA``.
"""
from __future__ import annotations

import argparse
import copy
import datetime as dt
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DATA_DIR, ensure_dirs
from src.data import corporate_actions
from src.data.build_terminal_account_dependent_recovery import (
    OUTPUT_COLUMNS as ACCOUNT_DEPENDENT_COLUMNS,
    OUTPUT_PATH as ACCOUNT_DEPENDENT_PATH,
    validate_output as validate_account_dependent_recovery,
)
from src.data.build_terminal_staged_recovery import (
    OUTPUT_COLUMNS as STAGED_RECOVERY_COLUMNS,
    OUTPUT_PATH as STAGED_RECOVERY_PATH,
    validate_output as validate_staged_recovery,
)
from src.data.build_terminal_review_queue import (
    QUEUE_COLUMNS,
    REVIEW_QUEUE_PATH,
    _deduplicate_pdf_sources,
    build_review_queue,
    candidate_fingerprint,
)
from src.data.audit_terminal_pdf_consistency import audit_pdf_consistency
from src.data.corporate_actions import (
    FORMAL_EXIT_TYPES,
    VERIFIED_CASH_EVENT_PREFIX,
    VERIFIED_CASH_EVENT_STAGES,
    VERIFIED_CASH_MATCH_METHOD,
    is_official_verified_cash_pdf_url,
    load_history,
)
from src.data.extract_corporate_action_pdf import (
    PARSER_VERSION,
    PDF_EXTRACT_COLUMNS,
    PDF_EXTRACT_PATH,
    SUPPORTED_PARSER_VERSIONS,
)
from src.data.fetch_corporate_action_history import EVENT_COLUMNS
from src.data.file_lock import exclusive_artifact_lock
from src.data.panel import load_all
from src.data.terminal_cash_date_resolutions import (
    RESOLUTION_COLUMNS,
    RESOLUTION_MANIFEST_PATH,
    RESOLUTION_PATH,
    load_resolutions,
)


OUTPUT_CSV = DATA_DIR / "redemption" / "terminal_evidence_gap_manifest.csv"
OUTPUT_JSON = DATA_DIR / "redemption" / "terminal_evidence_gap_manifest.json"
RESEARCH_PANEL_PATH = DATA_DIR / "daily" / "double_low_panel.csv"
OFFICIAL_IDENTITY_PATH = (
    DATA_DIR / "reference" / "official_cb_listing_identity_history.csv"
)
OFFICIAL_IDENTITY_MANIFEST_PATH = (
    DATA_DIR / "reference" / "official_cb_listing_identity_history.json"
)
OFFICIAL_IDENTITY_PARSER_VERSION = "official_cb_listing_identity_v2"
REVIEW_EVENT_PATH = (
    DATA_DIR / "redemption" / "terminal_gap_official_event_candidates.csv"
)
MANUAL_REVIEW_EVENT_PATH = (
    DATA_DIR
    / "redemption"
    / "terminal_manual_official_event_candidates.csv"
)
STALE_SESSIONS = 10
RESEARCH_START = "2018-09-04"
VERIFIED_CASH_EVIDENCE_LEVEL = "PDF_BODY_VERIFIED"
ACCOUNT_DEPENDENT_GAP = "ACCOUNT_DEPENDENT_RECOVERY_POLICY_REQUIRED"
STAGED_RECOVERY_GAP = "STAGED_PARTIAL_RECOVERY_POLICY_REQUIRED"
_FORMAL_QUEUE_KINDS = frozenset({
    "FORMAL_REDEMPTION",
    "IDENTITY_FORMAL_REDEMPTION",
})
_OFFICIAL_IDENTITY_REQUIRED_COLUMNS = frozenset({
    "exchange",
    "bond_code",
    "announcement_id",
    "parsed_list_date",
    "pdf_sha256",
    "verification_state",
})
_COVERAGE_GAPS = frozenset({
    "LOCAL_DAILY_HISTORY_MISSING",
    "LOCAL_POSITIVE_CLOSE_MISSING",
    "DOUBLE_LOW_HISTORY_MISSING",
    "DOUBLE_LOW_FINITE_SCORE_MISSING",
    "OFFICIAL_IDENTITY_MISSING_FOR_LOCAL_HISTORY",
})


def _normalise_code(values: pd.Series) -> pd.Series:
    return (
        values.astype("string")
        .str.extract(r"(\d+)", expand=False)
        .str.zfill(6)
    )


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _identity_set_sha256(codes: set[str] | list[str] | pd.Index) -> str:
    normalised = sorted({str(code).zfill(6) for code in codes})
    return hashlib.sha256("\n".join(normalised).encode("ascii")).hexdigest()


def _canonical_sha256(value: object) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


TERMINAL_MANIFEST_SEMANTIC_HASH_VERSION = "csv_string_records_v1"


def terminal_manifest_semantic_sha256(path: Path) -> str:
    """Hash the persisted CSV semantics, not the pre-serialization dtypes."""

    rows = pd.read_csv(Path(path), dtype=str, keep_default_na=False)
    return _canonical_sha256(rows.to_dict(orient="records"))


def _validate_official_identity_frame(frame: pd.DataFrame) -> pd.DataFrame:
    missing = _OFFICIAL_IDENTITY_REQUIRED_COLUMNS - set(frame.columns)
    if missing:
        raise ValueError(
            "official listing identity missing columns: "
            f"{sorted(missing)}"
        )
    rows = frame.copy().fillna("")
    rows["bond_code"] = _normalise_code(rows["bond_code"])
    invalid_code = (
        rows["bond_code"].isna()
        | ~rows["bond_code"].astype(str).str.fullmatch(r"\d{6}")
    )
    if invalid_code.any():
        raise ValueError("official listing identity has invalid bond codes")
    duplicated = rows["bond_code"].duplicated(keep=False)
    if duplicated.any():
        raise ValueError(
            "official listing identity has duplicate bond codes: "
            f"{sorted(set(rows.loc[duplicated, 'bond_code'].astype(str)))[:10]}"
        )
    rows["parsed_list_date"] = pd.to_datetime(
        rows["parsed_list_date"], errors="coerce"
    )
    if rows["parsed_list_date"].isna().any():
        raise ValueError("official listing identity has invalid listing dates")
    if not rows["exchange"].isin({"SSE", "SZSE"}).all():
        raise ValueError("official listing identity has unsupported exchanges")
    if not rows["verification_state"].astype(str).str.startswith(
        "VERIFIED_"
    ).all():
        raise ValueError("official listing identity has unverified rows")
    if rows["announcement_id"].astype(str).str.strip().eq("").any():
        raise ValueError("official listing identity has empty announcement ids")
    valid_hash = rows["pdf_sha256"].astype(str).str.fullmatch(r"[0-9a-f]{64}")
    if not valid_hash.all():
        raise ValueError("official listing identity has invalid PDF hashes")
    return rows.sort_values("bond_code").reset_index(drop=True)


def _load_official_identity(
    path: Path = OFFICIAL_IDENTITY_PATH,
    manifest_path: Path = OFFICIAL_IDENTITY_MANIFEST_PATH,
    *,
    through: str | pd.Timestamp,
) -> tuple[pd.DataFrame, dict]:
    path = Path(path)
    manifest_path = Path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(f"official listing identity is missing: {path}")
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"official listing identity manifest is missing: {manifest_path}"
        )
    try:
        source_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError("official listing identity manifest is invalid") from exc
    if not isinstance(source_manifest, dict):
        raise ValueError("official listing identity manifest must be an object")
    if source_manifest.get("status") != "PASSED":
        raise ValueError("official listing identity manifest is not PASSED")
    if source_manifest.get("source_family") != "SSE_SZSE_OFFICIAL":
        raise ValueError("official listing identity source is not official")
    parser_version = str(source_manifest.get("parser_version", ""))
    if parser_version != OFFICIAL_IDENTITY_PARSER_VERSION:
        raise ValueError(
            "official listing identity parser version is not the accepted v2"
        )
    if source_manifest.get("exclusive_run_lock") is not True:
        raise ValueError("official listing identity was not built under a lock")
    if source_manifest.get("strict_pagination_and_count_checks") is not True:
        raise ValueError("official listing identity pagination was not strict")
    actual_csv_sha256 = _file_sha256(path)
    if source_manifest.get("csv_sha256") != actual_csv_sha256:
        raise ValueError("official listing identity CSV hash mismatch")
    complete_through = pd.to_datetime(
        source_manifest.get("complete_through"), errors="coerce"
    )
    required_through = pd.Timestamp(through).normalize()
    if (
        pd.isna(complete_through)
        or complete_through.normalize() < required_through
    ):
        raise ValueError(
            "official listing identity is not complete through market cutoff"
        )
    for field in (
        "failed_window_count",
        "malformed_announcement_count",
        "parse_failure_count",
        "listing_date_conflict_count",
    ):
        value = source_manifest.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value != 0:
            raise ValueError(
                f"official listing identity manifest has unresolved {field}"
            )
    for field in (
        "missing_official_codes",
        "official_codes_missing_target",
        "unresolved_duplicate_identity_codes",
        "unresolved_listing_date_resolution_codes",
    ):
        value = source_manifest.get(field)
        if not isinstance(value, list) or value:
            raise ValueError(
                f"official listing identity manifest has unresolved {field}"
            )

    rows = _validate_official_identity_frame(
        pd.read_csv(path, dtype=str, keep_default_na=False)
    )
    count = int(len(rows))
    for field in (
        "verified_row_count",
        "target_identity_count",
        "official_identity_count",
    ):
        value = source_manifest.get(field)
        if isinstance(value, bool) or not isinstance(value, int) or value != count:
            raise ValueError(
                f"official listing identity manifest count mismatch: {field}"
            )
    identity_hash = _identity_set_sha256(set(rows["bond_code"].astype(str)))
    if source_manifest.get("identity_set_sha256") != identity_hash:
        raise ValueError("official listing identity set hash mismatch")
    return rows, {
        "path": str(path),
        "sha256": actual_csv_sha256,
        "manifest_path": str(manifest_path),
        "manifest_sha256": _file_sha256(manifest_path),
        "identity_set_sha256": identity_hash,
        "row_count": count,
        "complete_through": complete_through.date().isoformat(),
        "source_status": "PASSED",
    }


def _pdf_extract_paths() -> list[Path]:
    paths = sorted(
        (DATA_DIR / "redemption").glob("corporate_action*_extracts.csv")
    )
    return [path for path in paths if path.is_file()]


def _read_pdf_extracts(path: Path | None = None) -> pd.DataFrame:
    paths = [Path(path)] if path is not None else _pdf_extract_paths()
    pieces = [
        pd.read_csv(item, dtype=str)
        .reindex(columns=PDF_EXTRACT_COLUMNS)
        .fillna("")
        for item in paths
        if item.exists()
    ]
    if not pieces:
        return pd.DataFrame(columns=PDF_EXTRACT_COLUMNS)
    combined = pd.concat(pieces, ignore_index=True).fillna("")
    return _deduplicate_pdf_sources(combined)


def _read_review_events(path: Path = REVIEW_EVENT_PATH) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        return pd.DataFrame(columns=EVENT_COLUMNS)
    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = set(EVENT_COLUMNS) - set(rows.columns)
    if missing:
        raise ValueError(
            f"terminal review event sidecar missing columns: {sorted(missing)}"
        )
    rows = rows.reindex(columns=EVENT_COLUMNS).fillna("")
    if rows["event_id"].eq("").any() or rows["event_id"].duplicated().any():
        raise ValueError("terminal review event sidecar has invalid event identities")
    if not rows["status"].eq("REVIEW_ONLY").all():
        raise ValueError("terminal review event sidecar contains active events")
    title_review = rows["evidence_level"].eq("EXCHANGE_TITLE_REVIEW")
    body_review = rows["evidence_level"].eq("OFFICIAL_BODY_REVIEW")
    if not (title_review | body_review).all():
        raise ValueError("terminal review event sidecar has invalid evidence level")
    forbidden_cash = (
        rows["cash_per_bond"].ne("")
        | rows["effective_date"].ne("")
        | rows["action"].eq("CASH_SETTLE")
    )
    if forbidden_cash.any():
        raise ValueError("terminal review event sidecar contains executable cash")
    title_types = FORMAL_EXIT_TYPES | {"OFFICIAL_DEFAULT"}
    body_types = {
        "OFFICIAL_DELISTING",
        "OFFICIAL_RESTRUCTURING",
    } | FORMAL_EXIT_TYPES
    supported = (
        title_review & rows["event_type"].isin(title_types)
    ) | (
        body_review & rows["event_type"].isin(body_types)
    )
    if not supported.all():
        raise ValueError("terminal review event sidecar has unsupported event types")
    return rows


def _read_account_dependent_recovery(
    path: Path = ACCOUNT_DEPENDENT_PATH,
) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"account-dependent recovery sidecar is missing: {path}"
        )
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    return validate_account_dependent_recovery(frame)


def _read_staged_recovery(
    path: Path = STAGED_RECOVERY_PATH,
) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"staged recovery sidecar is missing: {path}")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    return validate_staged_recovery(frame)


def _load_research_codes(
    path: Path = RESEARCH_PANEL_PATH,
    *,
    research_start: str | pd.Timestamp = RESEARCH_START,
) -> set[str]:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"research panel is missing: {path}")
    frame = pd.read_csv(
        path,
        usecols=["date", "bond_code", "double_low"],
        dtype={"bond_code": str},
    )
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame["bond_code"] = _normalise_code(frame["bond_code"])
    frame["double_low"] = pd.to_numeric(
        frame["double_low"],
        errors="coerce",
    )
    valid = (
        frame["date"].ge(pd.Timestamp(research_start).normalize())
        & frame["bond_code"].notna()
        & frame["double_low"].notna()
        & np.isfinite(frame["double_low"])
    )
    codes = set(frame.loc[valid, "bond_code"].astype(str))
    if not codes:
        raise ValueError("research panel has no valid in-scope bond scores")
    return codes


def _load_research_panel(path: Path = RESEARCH_PANEL_PATH) -> pd.DataFrame:
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"research panel is missing: {path}")
    required = {"date", "bond_code", "double_low"}
    frame = pd.read_csv(
        path,
        usecols=list(required),
        dtype={"bond_code": str},
    )
    missing = required - set(frame.columns)
    if missing:
        raise ValueError(f"research panel missing columns: {sorted(missing)}")
    frame["date"] = pd.to_datetime(frame["date"], errors="coerce")
    frame["bond_code"] = _normalise_code(frame["bond_code"])
    frame["double_low"] = pd.to_numeric(frame["double_low"], errors="coerce")
    frame = frame.dropna(subset=["date", "bond_code"])
    if frame.empty:
        raise ValueError("research panel has no valid dated bond rows")
    return frame.sort_values(["bond_code", "date"]).reset_index(drop=True)


def _build_official_universe_coverage(
    daily: pd.DataFrame,
    research_panel: pd.DataFrame,
    official_identity: pd.DataFrame,
    *,
    market_cutoff: pd.Timestamp,
    research_start: pd.Timestamp | None,
) -> tuple[list[dict[str, object]], dict[str, str]]:
    identity = _validate_official_identity_frame(official_identity)
    panel_required = {"date", "bond_code", "double_low"}
    missing = panel_required - set(research_panel.columns)
    if missing:
        raise ValueError(f"research panel missing columns: {sorted(missing)}")
    panel = research_panel.loc[:, sorted(panel_required)].copy()
    panel["date"] = pd.to_datetime(panel["date"], errors="coerce")
    panel["bond_code"] = _normalise_code(panel["bond_code"])
    panel["double_low"] = pd.to_numeric(panel["double_low"], errors="coerce")
    panel = panel.dropna(subset=["date", "bond_code"])
    panel = panel[panel["date"].le(market_cutoff)]
    if research_start is not None:
        panel = panel[panel["date"].ge(research_start)]

    official_codes = set(identity["bond_code"].astype(str))
    daily_codes = set(daily["bond_code"].dropna().astype(str))
    panel_codes = set(panel["bond_code"].dropna().astype(str))
    records: list[dict[str, object]] = []
    blockers: dict[str, str] = {}

    for identity_row in identity.itertuples(index=False):
        code = str(identity_row.bond_code)
        list_date = pd.Timestamp(identity_row.parsed_list_date).normalize()
        bond_daily = daily[daily["bond_code"].eq(code)]
        positive = bond_daily[bond_daily["close"].gt(0)]
        bond_panel = panel[panel["bond_code"].eq(code)]
        finite_score_count = int(
            np.isfinite(bond_panel["double_low"].to_numpy(dtype=float)).sum()
        )
        first_date = positive["date"].min() if not positive.empty else pd.NaT
        last_date = positive["date"].max() if not positive.empty else pd.NaT

        if list_date > market_cutoff:
            status = "LISTED_AFTER_MARKET_CUTOFF"
        elif bond_daily.empty:
            status = "LOCAL_DAILY_HISTORY_MISSING"
        elif positive.empty:
            status = "LOCAL_POSITIVE_CLOSE_MISSING"
        elif research_start is not None and last_date.normalize() < research_start:
            status = "PRE_RESEARCH_TERMINAL_OUT_OF_SCOPE"
        elif bond_panel.empty:
            status = "DOUBLE_LOW_HISTORY_MISSING"
        elif finite_score_count == 0:
            status = "DOUBLE_LOW_FINITE_SCORE_MISSING"
        else:
            status = "COVERED"
        if status in _COVERAGE_GAPS:
            blockers[code] = status
        records.append({
            "bond_code": code,
            "official_identity_present": True,
            "official_list_date": list_date.date().isoformat(),
            "local_daily_row_count": int(len(bond_daily)),
            "local_positive_close_count": int(len(positive)),
            "local_daily_first_date": (
                first_date.date().isoformat() if pd.notna(first_date) else ""
            ),
            "local_daily_last_date": (
                last_date.date().isoformat() if pd.notna(last_date) else ""
            ),
            "double_low_row_count": int(len(bond_panel)),
            "double_low_finite_score_count": finite_score_count,
            "coverage_status": status,
        })

    extras = sorted((daily_codes | panel_codes) - official_codes)
    for code in extras:
        bond_daily = daily[daily["bond_code"].eq(code)]
        positive = bond_daily[bond_daily["close"].gt(0)]
        bond_panel = panel[panel["bond_code"].eq(code)]
        finite_score_count = int(
            np.isfinite(bond_panel["double_low"].to_numpy(dtype=float)).sum()
        )
        last_date = positive["date"].max() if not positive.empty else pd.NaT
        relevant = (
            finite_score_count > 0
            and (
                not positive.empty
                or not bond_panel.empty
            )
        )
        status = (
            "OFFICIAL_IDENTITY_MISSING_FOR_LOCAL_HISTORY"
            if relevant
            else "LOCAL_NON_RESEARCH_INSTRUMENT"
        )
        if relevant:
            blockers[code] = status
        records.append({
            "bond_code": code,
            "official_identity_present": False,
            "official_list_date": "",
            "local_daily_row_count": int(len(bond_daily)),
            "local_positive_close_count": int(len(positive)),
            "local_daily_first_date": (
                positive["date"].min().date().isoformat()
                if not positive.empty else ""
            ),
            "local_daily_last_date": (
                last_date.date().isoformat() if pd.notna(last_date) else ""
            ),
            "double_low_row_count": int(len(bond_panel)),
            "double_low_finite_score_count": finite_score_count,
            "coverage_status": status,
        })
    records.sort(key=lambda row: str(row["bond_code"]))
    return records, blockers


def _event_sets(
    rows: pd.DataFrame,
    *,
    active: bool,
) -> str:
    if rows.empty:
        return ""
    matched = rows["status"].eq("ACTIVE") & rows["match_state"].eq("MATCHED")
    chosen = rows[matched if active else ~matched]
    return ",".join(sorted(set(chosen["event_type"].astype(str)) - {""}))


def _classification_event_types(
    rows: pd.DataFrame,
    *,
    active: bool,
) -> set[str]:
    """Resolve a later matched formal exit over older default warnings.

    The raw event sets remain visible in the manifest.  This helper only
    affects gap classification, and only for matched ACTIVE events whose
    chronology is unambiguous.  A missing date, a tie, or a later default
    remains fail-closed as default recovery.
    """
    if rows.empty:
        return set()
    matched = rows["status"].eq("ACTIVE") & rows["match_state"].eq("MATCHED")
    chosen = rows[matched if active else ~matched].copy()
    event_types = set(chosen["event_type"].astype(str)) - {""}
    if (
        not active
        or "OFFICIAL_DEFAULT" not in event_types
        or not (event_types & FORMAL_EXIT_TYPES)
    ):
        return event_types

    known = pd.to_datetime(chosen["known_at"], errors="coerce", utc=True)
    default_latest = known[chosen["event_type"].eq("OFFICIAL_DEFAULT")].max()
    formal_latest = known[chosen["event_type"].isin(FORMAL_EXIT_TYPES)].max()
    if (
        pd.notna(default_latest)
        and pd.notna(formal_latest)
        and formal_latest > default_latest
    ):
        event_types.remove("OFFICIAL_DEFAULT")
    return event_types


def _has_executable_cash(
    rows: pd.DataFrame,
    review_queue: pd.DataFrame | None = None,
    consistency_audit: pd.DataFrame | None = None,
    queue_source_complete: bool = False,
) -> bool:
    if (
        rows.empty
        or review_queue is None
        or review_queue.empty
        or not queue_source_complete
    ):
        return False
    missing = set(QUEUE_COLUMNS) - set(review_queue.columns)
    if missing:
        raise ValueError(
            "terminal review queue missing columns: "
            f"{sorted(missing)}"
        )
    queue = review_queue.reindex(columns=QUEUE_COLUMNS).fillna("").copy()
    queue["bond_code"] = _normalise_code(queue["bond_code"])
    if consistency_audit is None:
        consistency_audit = audit_pdf_consistency(queue)

    for _, event in rows.fillna("").iterrows():
        cash = pd.to_numeric(
            pd.Series([event.get("cash_per_bond")]), errors="coerce"
        ).iloc[0]
        effective = pd.to_datetime(
            event.get("effective_date"), errors="coerce"
        )
        known = pd.to_datetime(event.get("known_at"), errors="coerce")
        reviewed = pd.to_datetime(
            event.get("reviewed_at"), errors="coerce"
        )
        stage = str(event.get("event_stage", "")).strip()
        causal_date = (
            pd.notna(effective)
            and pd.notna(known)
            and known < effective
        )
        pdf_hash = str(event.get("source_pdf_sha256", "")).strip().lower()
        fingerprint = str(
            event.get("review_fingerprint", "")
        ).strip().lower()
        if not (
            event.get("status") == "ACTIVE"
            and event.get("match_state") == "MATCHED"
            and event.get("action") == "CASH_SETTLE"
            and event.get("event_type") in FORMAL_EXIT_TYPES
            and stage in VERIFIED_CASH_EVENT_STAGES
            and event.get("evidence_level")
            == VERIFIED_CASH_EVIDENCE_LEVEL
            and event.get("cash_basis")
            == corporate_actions.VERIFIED_CASH_BASIS
            and event.get("match_method") == VERIFIED_CASH_MATCH_METHOD
            and pd.notna(cash)
            and np.isfinite(cash)
            and cash > 0
            and causal_date
            and bool(pd.Series([pdf_hash]).str.fullmatch(
                r"[0-9a-f]{64}"
            ).iloc[0])
            and bool(pd.Series([fingerprint]).str.fullmatch(
                r"[0-9a-f]{64}"
            ).iloc[0])
            and str(event.get("reviewer", "")).strip()
            and pd.notna(reviewed)
            and str(event.get("event_id", "")).strip()
            and str(event.get("announcement_id", "")).strip()
            and is_official_verified_cash_pdf_url(
                event.get("announcement_url", "")
            )
        ):
            continue

        bond_code = _normalise_code(
            pd.Series([event.get("bond_code", "")])
        ).iloc[0]
        consistency = consistency_audit[
            consistency_audit["bond_code"].eq(bond_code)
        ]
        if not (
            len(consistency) == 1
            and consistency.iloc[0]["audit_status"]
            in {
                "READY_SINGLE_DOCUMENT_MANUAL_REVIEW",
                "READY_TWO_DOCUMENT_MANUAL_REVIEW",
            }
            and not str(consistency.iloc[0]["audit_reasons"]).strip()
        ):
            continue
        event_id = str(event.get("event_id", "")).strip()
        source_event_id = (
            event_id.removeprefix(VERIFIED_CASH_EVENT_PREFIX)
            if event_id.startswith(VERIFIED_CASH_EVENT_PREFIX)
            else event_id
        )
        candidates = queue[
            queue["event_id"].eq(source_event_id)
            & queue["announcement_id"].eq(
                str(event.get("announcement_id", "")).strip()
            )
            & queue["bond_code"].eq(bond_code)
            & queue["event_type"].eq(event.get("event_type"))
            & queue["event_stage"].eq(event.get("event_stage"))
            & queue["candidate_kind"].isin(_FORMAL_QUEUE_KINDS)
            & queue["pdf_sha256"].str.lower().eq(pdf_hash)
            & queue["pdf_url"].eq(
                str(event.get("announcement_url", "")).strip()
            )
            & queue["cash_basis"].eq("PDF_BODY_GROSS")
            & queue["parser_version"].eq(PARSER_VERSION)
            & queue["parse_status"].eq("PARSED_NEEDS_REVIEW")
            & queue["review_status"].eq("VERIFIED")
            & queue["reviewer"].eq(
                str(event.get("reviewer", "")).strip()
            )
            & queue["reviewed_at"].eq(
                str(event.get("reviewed_at", "")).strip()
            )
        ]
        for _, candidate in candidates.iterrows():
            current_fingerprint = candidate_fingerprint(candidate)
            if not (
                candidate["candidate_fingerprint"] == current_fingerprint
                and candidate["reviewed_candidate_fingerprint"]
                == current_fingerprint
                and fingerprint == current_fingerprint
            ):
                continue
            queue_cash = pd.to_numeric(
                pd.Series([
                    candidate["formal_cash_per_bond_personal_net"]
                ]),
                errors="coerce",
            ).iloc[0]
            if not (
                pd.notna(queue_cash)
                and np.isfinite(queue_cash)
                and np.isclose(
                    float(queue_cash),
                    float(cash),
                    rtol=0,
                    atol=1e-9,
                )
            ):
                continue
            queue_effective = pd.to_datetime(
                candidate["payment_date"], errors="coerce"
            )
            if (
                pd.isna(queue_effective)
                or pd.Timestamp(queue_effective).normalize()
                != pd.Timestamp(effective).normalize()
            ):
                continue
            announced = pd.to_datetime(
                candidate["announcement_date"], errors="coerce"
            )
            if (
                pd.isna(announced)
                or announced >= effective
                or known < announced
            ):
                continue
            return True
    return False


def _review_queue_source_integrity(
    manifest: pd.DataFrame,
    pdf_extracts: pd.DataFrame,
    review_queue: pd.DataFrame,
) -> dict[str, object]:
    missing = set(QUEUE_COLUMNS) - set(review_queue.columns)
    if missing:
        raise ValueError(
            "terminal review queue missing columns: "
            f"{sorted(missing)}"
        )
    missing_manifest = {"bond_code", "gap_class", "priority"} - set(
        manifest.columns
    )
    if missing_manifest:
        raise ValueError(
            "terminal evidence manifest missing columns: "
            f"{sorted(missing_manifest)}"
        )
    target_rows = manifest.copy().fillna("")
    target_rows["bond_code"] = _normalise_code(target_rows["bond_code"])
    invalid_target_count = int(target_rows["bond_code"].isna().sum())
    target_rows = target_rows[target_rows["bond_code"].notna()].copy()
    duplicate_target_keys = bool(target_rows["bond_code"].duplicated().any())
    target_rows["stable_gap_class"] = (
        target_rows["source_gap_class"]
        if "source_gap_class" in target_rows.columns
        else ""
    )
    target_rows["stable_priority"] = (
        target_rows["source_priority"]
        if "source_priority" in target_rows.columns
        else ""
    )
    target_rows["stable_gap_class"] = target_rows[
        "stable_gap_class"
    ].astype(str).str.strip().where(
        target_rows["stable_gap_class"].astype(str).str.strip().ne(""),
        target_rows["gap_class"].astype(str).str.strip(),
    )
    target_rows["stable_priority"] = target_rows[
        "stable_priority"
    ].astype(str).str.strip().where(
        target_rows["stable_priority"].astype(str).str.strip().ne(""),
        target_rows["priority"].astype(str).str.strip(),
    )
    target_payload = [
        {
            "bond_code": str(row["bond_code"]),
            "source_gap_class": str(row["stable_gap_class"]),
            "source_priority": str(row["stable_priority"]),
        }
        for _, row in target_rows.sort_values("bond_code").iterrows()
    ]
    target_set_sha256 = hashlib.sha256(
        json.dumps(
            target_payload,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()

    expected = build_review_queue(
        manifest,
        pdf_extracts,
        existing=None,
        now="SOURCE_INTEGRITY_AUDIT",
    )
    actual = review_queue[
        review_queue["review_status"].ne("RETIRED_SOURCE")
    ].copy()
    def normalized_key(row: pd.Series) -> tuple[str, str]:
        return (
            str(row["event_id"]).strip(),
            str(row["pdf_sha256"]).strip().lower(),
        )

    expected_keys = [
        normalized_key(row) for _, row in expected.iterrows()
    ]
    actual_keys = [
        normalized_key(row) for _, row in actual.iterrows()
    ]
    expected_unique_count = len(set(expected_keys))
    actual_unique_count = len(set(actual_keys))
    expected_duplicate = len(expected_keys) != expected_unique_count
    actual_duplicate = len(actual_keys) != actual_unique_count
    expected_map = {
        normalized_key(row): candidate_fingerprint(row)
        for _, row in expected.iterrows()
    }
    actual_map = {
        normalized_key(row): candidate_fingerprint(row)
        for _, row in actual.iterrows()
    }
    missing_keys = sorted(set(expected_map) - set(actual_map))
    extra_keys = sorted(set(actual_map) - set(expected_map))
    changed_keys = sorted(
        key for key in set(expected_map) & set(actual_map)
        if expected_map[key] != actual_map[key]
    )
    def candidate_set_sha256(
        values: dict[tuple[str, str], str],
    ) -> str:
        payload = [
            {
                "event_id": key[0],
                "pdf_sha256": key[1],
                "candidate_fingerprint": values[key],
            }
            for key in sorted(values)
        ]
        encoded = json.dumps(
            payload,
            ensure_ascii=True,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    expected_set_sha256 = candidate_set_sha256(expected_map)
    actual_set_sha256 = candidate_set_sha256(actual_map)
    complete = not (
        expected_duplicate
        or actual_duplicate
        or missing_keys
        or extra_keys
        or changed_keys
        or len(expected) != len(actual)
        or len(expected) != expected_unique_count
        or len(actual) != actual_unique_count
        or invalid_target_count
        or duplicate_target_keys
    )
    return {
        "complete": complete,
        "expected_candidate_count": int(len(expected)),
        "actual_candidate_count": int(len(actual)),
        "expected_unique_candidate_count": expected_unique_count,
        "actual_unique_candidate_count": actual_unique_count,
        "missing_candidate_count": int(len(missing_keys)),
        "extra_candidate_count": int(len(extra_keys)),
        "changed_candidate_count": int(len(changed_keys)),
        "expected_candidate_set_sha256": expected_set_sha256,
        "actual_candidate_set_sha256": actual_set_sha256,
        "duplicate_candidate_keys": bool(
            expected_duplicate or actual_duplicate
        ),
        "target_count": int(len(target_rows)),
        "target_set_sha256": target_set_sha256,
        "invalid_target_count": invalid_target_count,
        "duplicate_target_keys": duplicate_target_keys,
    }


def _relevant_pdf_rows(
    rows: pd.DataFrame,
    gap_class: str,
) -> pd.DataFrame:
    if rows.empty:
        return rows.copy()
    if gap_class in {
        "DEFAULT_RECOVERY_MANUAL",
        ACCOUNT_DEPENDENT_GAP,
        STAGED_RECOVERY_GAP,
    }:
        allowed = {"OFFICIAL_DEFAULT"}
    elif gap_class == "FORMAL_EXIT_BODY_CASH_REQUIRED":
        allowed = FORMAL_EXIT_TYPES
    elif gap_class == "PUTBACK_POLICY_AND_BODY_REQUIRED":
        allowed = {"OFFICIAL_PUT"}
    else:
        return rows.copy()
    return rows[rows["event_type"].isin(allowed)].copy()


def _pdf_flags(
    rows: pd.DataFrame,
    gap_class: str,
) -> tuple[bool, bool, bool, int, int]:
    if rows.empty:
        return False, False, False, 0, 0
    rows = _relevant_pdf_rows(rows, gap_class)
    if rows.empty:
        return False, False, False, 0, 0
    parsed = (
        rows["parse_status"].eq("PARSED_NEEDS_REVIEW")
        & rows["parser_version"].isin(SUPPORTED_PARSER_VERSIONS)
    )
    if gap_class in {
        "DEFAULT_RECOVERY_MANUAL",
        ACCOUNT_DEPENDENT_GAP,
        STAGED_RECOVERY_GAP,
    }:
        cash = pd.to_numeric(
            rows["default_recovery_per_bond"], errors="coerce",
        ).ge(0)
        basis = rows["cash_basis"].eq("PDF_BODY_DEFAULT_RECOVERY")
    elif gap_class == "PUTBACK_POLICY_AND_BODY_REQUIRED":
        cash = pd.to_numeric(
            rows["put_price_per_bond"], errors="coerce",
        ).ge(0)
        basis = rows["cash_basis"].eq("PDF_BODY_PUT_PRICE")
    else:
        cash = pd.to_numeric(
            rows["cash_per_bond_gross"], errors="coerce",
        ).ge(0)
        basis = rows["cash_basis"].eq("PDF_BODY_GROSS")
    dates = (
        pd.to_datetime(rows["payment_date"], errors="coerce").notna()
        | pd.to_datetime(rows["delist_date"], errors="coerce").notna()
    )
    hashed = rows["pdf_sha256"].astype(str).str.fullmatch(r"[0-9a-f]{64}")
    parsed_cash = parsed & basis & cash
    complete = parsed_cash & dates & hashed
    return (
        bool(parsed_cash.any()),
        bool((parsed & dates).any()),
        bool(complete.any()),
        int(parsed.sum()),
        int(complete.sum()),
    )


def _gap_class(
    *,
    active_types: set[str],
    review_types: set[str],
    has_executable_cash: bool,
) -> str:
    if has_executable_cash:
        return "EXECUTABLE_CASH_EVIDENCE_PRESENT"
    all_types = active_types | review_types
    if "OFFICIAL_DEFAULT" in all_types:
        return "DEFAULT_RECOVERY_MANUAL"
    if not all_types:
        return "NO_OFFICIAL_EVENT_MATCH"
    if review_types & FORMAL_EXIT_TYPES and not (
        active_types & FORMAL_EXIT_TYPES
    ):
        return "IDENTITY_REVIEW_REQUIRED"
    if not active_types:
        return "TERMINATION_CAUSE_UNRESOLVED"
    if active_types & FORMAL_EXIT_TYPES:
        return "FORMAL_EXIT_BODY_CASH_REQUIRED"
    if "OFFICIAL_PUT" in active_types:
        return "PUTBACK_POLICY_AND_BODY_REQUIRED"
    return "TERMINATION_CAUSE_UNRESOLVED"


def _account_dependent_gap(
    gap_class: str,
    bond_code: str,
    evidence_codes: set[str],
) -> str:
    if (
        gap_class == "DEFAULT_RECOVERY_MANUAL"
        and bond_code in evidence_codes
    ):
        return ACCOUNT_DEPENDENT_GAP
    return gap_class


def _staged_recovery_gap(
    gap_class: str,
    bond_code: str,
    evidence_codes: set[str],
) -> str:
    if gap_class == "DEFAULT_RECOVERY_MANUAL" and bond_code in evidence_codes:
        return STAGED_RECOVERY_GAP
    return gap_class


def _priority(gap_class: str, last_close: float) -> int:
    if gap_class in {
        "DEFAULT_RECOVERY_MANUAL",
        ACCOUNT_DEPENDENT_GAP,
        STAGED_RECOVERY_GAP,
    }:
        return 0
    if np.isfinite(last_close) and last_close < 90:
        return 0
    if gap_class in {"NO_OFFICIAL_EVENT_MATCH", "IDENTITY_REVIEW_REQUIRED"}:
        return 1
    if gap_class == "FORMAL_EXIT_BODY_CASH_REQUIRED":
        return 2
    if gap_class == "PUTBACK_POLICY_AND_BODY_REQUIRED":
        return 3
    if gap_class == "EXECUTABLE_CASH_EVIDENCE_PRESENT":
        return 9
    return 4


def build_terminal_manifest(
    cb_daily: pd.DataFrame,
    events: pd.DataFrame,
    pdf_extracts: pd.DataFrame | None = None,
    review_queue: pd.DataFrame | None = None,
    account_dependent_recovery: pd.DataFrame | None = None,
    staged_recovery: pd.DataFrame | None = None,
    *,
    resolutions: pd.DataFrame | None = None,
    stale_sessions: int = STALE_SESSIONS,
    research_start: str | pd.Timestamp | None = RESEARCH_START,
    research_codes: set[str] | None = None,
    official_identity: pd.DataFrame | None = None,
    research_panel: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Return terminal candidates plus fail-closed universe coverage gaps.

    Production callers must provide both ``official_identity`` and
    ``research_panel``. Omitting both remains useful for focused unit tests,
    but the resulting audit is explicitly unbound and can never be READY.
    """

    if stale_sessions < 0:
        raise ValueError("stale_sessions must be non-negative")
    required = {"date", "bond_code", "close"}
    missing = required - set(cb_daily.columns)
    if missing:
        raise ValueError(f"CB daily history missing columns: {sorted(missing)}")

    daily = cb_daily.loc[:, sorted(required)].copy()
    daily["date"] = pd.to_datetime(daily["date"], errors="coerce")
    daily["bond_code"] = _normalise_code(daily["bond_code"])
    daily["close"] = pd.to_numeric(daily["close"], errors="coerce")
    daily = daily.dropna(subset=["date", "bond_code"])
    calendar = pd.DatetimeIndex(sorted(daily["date"].dropna().unique()))
    if calendar.empty:
        raise ValueError("CB daily history has no valid market dates")

    valid = daily[daily["close"].gt(0)].copy()
    if valid.empty:
        raise ValueError("CB daily history has no positive closes")
    valid = valid.sort_values(["bond_code", "date"])
    first = valid.groupby("bond_code", sort=True)["date"].first()
    last = valid.groupby("bond_code", sort=True)["date"].last()
    last_close = (
        valid.drop_duplicates("bond_code", keep="last")
        .set_index("bond_code")["close"]
    )
    positions = pd.Series(
        np.searchsorted(calendar.values, last.values),
        index=last.index,
        dtype=int,
    )
    stale = (len(calendar) - 1 - positions).astype(int)
    all_ended_codes = stale[stale > stale_sessions].index
    start_day = (
        pd.Timestamp(research_start).normalize()
        if research_start is not None else None
    )
    date_scoped_codes = [
        code for code in all_ended_codes
        if start_day is None
        or pd.Timestamp(last.loc[code]).normalize() >= start_day
    ]
    pre_research_excluded = len(all_ended_codes) - len(date_scoped_codes)
    if (official_identity is None) != (research_panel is None):
        raise ValueError(
            "official identity and research panel must be supplied together"
        )
    denominator_bound = official_identity is not None
    coverage_rows: list[dict[str, object]] = []
    coverage_blockers: dict[str, str] = {}
    coverage_by_code: dict[str, dict[str, object]] = {}
    if denominator_bound:
        coverage_rows, coverage_blockers = _build_official_universe_coverage(
            daily,
            research_panel,
            official_identity,
            market_cutoff=calendar[-1],
            research_start=start_day,
        )
        coverage_by_code = {
            str(row["bond_code"]): row for row in coverage_rows
        }
        covered_codes = {
            code for code, row in coverage_by_code.items()
            if row["coverage_status"] == "COVERED"
        }
        ended_codes = [
            code for code in date_scoped_codes if code in covered_codes
        ]
        outside_universe_excluded = int(
            len(date_scoped_codes) - len(ended_codes)
        )
    normalised_research_codes: set[str] | None = None
    if not denominator_bound and research_codes is not None:
        normalised_research_codes = set()
        for code in research_codes:
            match = _normalise_code(pd.Series([code])).iloc[0]
            if pd.notna(match) and str(match):
                normalised_research_codes.add(str(match))
    if not denominator_bound:
        if normalised_research_codes is None:
            ended_codes = date_scoped_codes
        else:
            ended_codes = [
                code for code in date_scoped_codes
                if code in normalised_research_codes
            ]
        outside_universe_excluded = len(date_scoped_codes) - len(ended_codes)

    event_rows = (
        events.copy().reindex(columns=EVENT_COLUMNS).fillna("")
        if isinstance(events, pd.DataFrame)
        else pd.DataFrame(columns=EVENT_COLUMNS)
    )
    if not event_rows.empty:
        event_rows["bond_code"] = _normalise_code(event_rows["bond_code"])
    source_event_rows = event_rows[
        ~event_rows["event_id"].astype(str).str.startswith(
            VERIFIED_CASH_EVENT_PREFIX
        )
    ].copy()

    pdf_rows = (
        pdf_extracts.copy().reindex(columns=PDF_EXTRACT_COLUMNS).fillna("")
        if isinstance(pdf_extracts, pd.DataFrame)
        else pd.DataFrame(columns=PDF_EXTRACT_COLUMNS)
    )
    if not pdf_rows.empty:
        pdf_rows["bond_code"] = _normalise_code(pdf_rows["bond_code"])
    if isinstance(review_queue, pd.DataFrame):
        queue_missing = set(QUEUE_COLUMNS) - set(review_queue.columns)
        if queue_missing:
            raise ValueError(
                "terminal review queue missing columns: "
                f"{sorted(queue_missing)}"
            )
        queue_rows = review_queue.copy().reindex(
            columns=QUEUE_COLUMNS
        ).fillna("")
    else:
        queue_rows = pd.DataFrame(columns=QUEUE_COLUMNS)
    account_rows = (
        validate_account_dependent_recovery(
            account_dependent_recovery.reindex(
                columns=ACCOUNT_DEPENDENT_COLUMNS
            ).fillna("")
        )
        if isinstance(account_dependent_recovery, pd.DataFrame)
        and not account_dependent_recovery.empty
        else pd.DataFrame(columns=ACCOUNT_DEPENDENT_COLUMNS)
    )
    account_evidence_codes = set(account_rows["bond_code"].astype(str))
    staged_rows = (
        validate_staged_recovery(
            staged_recovery.reindex(columns=STAGED_RECOVERY_COLUMNS).fillna("")
        )
        if isinstance(staged_recovery, pd.DataFrame)
        and not staged_recovery.empty
        else pd.DataFrame(columns=STAGED_RECOVERY_COLUMNS)
    )
    staged_evidence_codes = set(staged_rows["bond_code"].astype(str))
    overlap = account_evidence_codes & staged_evidence_codes
    if overlap:
        raise ValueError(
            "terminal recovery sidecars overlap: "
            f"{sorted(overlap)}"
        )

    provisional_manifest_rows: list[dict[str, object]] = []
    for code in ended_codes:
        bond_events = source_event_rows[
            source_event_rows["bond_code"].eq(code)
        ]
        active_text = _event_sets(bond_events, active=True)
        review_text = _event_sets(bond_events, active=False)
        active_types = _classification_event_types(
            bond_events,
            active=True,
        )
        review_types = _classification_event_types(
            bond_events,
            active=False,
        )
        provisional_gap = _gap_class(
            active_types=active_types,
            review_types=review_types,
            has_executable_cash=False,
        )
        provisional_gap = _account_dependent_gap(
            provisional_gap,
            str(code),
            account_evidence_codes,
        )
        provisional_gap = _staged_recovery_gap(
            provisional_gap,
            str(code),
            staged_evidence_codes,
        )
        provisional_manifest_rows.append({
            "bond_code": str(code),
            "gap_class": provisional_gap,
            "priority": _priority(
                provisional_gap,
                float(last_close.loc[code]),
            ),
        })
    provisional_manifest = pd.DataFrame(
        provisional_manifest_rows,
        columns=["bond_code", "gap_class", "priority"],
    )
    queue_source_integrity = _review_queue_source_integrity(
        provisional_manifest,
        pdf_rows,
        queue_rows,
    )
    resolution_rows = (
        resolutions.reindex(columns=RESOLUTION_COLUMNS).fillna("").copy()
        if isinstance(resolutions, pd.DataFrame)
        else pd.DataFrame(columns=RESOLUTION_COLUMNS)
    )
    consistency_audit = audit_pdf_consistency(queue_rows, resolution_rows)
    provisional_by_code = {
        str(row["bond_code"]): row
        for _, row in provisional_manifest.iterrows()
    }

    records: list[dict] = []
    for code in ended_codes:
        bond_events = event_rows[event_rows["bond_code"].eq(code)]
        active_text = _event_sets(bond_events, active=True)
        review_text = _event_sets(bond_events, active=False)
        active_types = _classification_event_types(
            bond_events,
            active=True,
        )
        review_types = _classification_event_types(
            bond_events,
            active=False,
        )
        executable_cash = _has_executable_cash(
            bond_events,
            review_queue=queue_rows,
            consistency_audit=consistency_audit,
            queue_source_complete=bool(
                queue_source_integrity["complete"]
            ),
        )
        close_value = float(last_close.loc[code])
        gap = _gap_class(
            active_types=active_types,
            review_types=review_types,
            has_executable_cash=executable_cash,
        )
        gap = _account_dependent_gap(
            gap,
            str(code),
            account_evidence_codes,
        )
        gap = _staged_recovery_gap(
            gap,
            str(code),
            staged_evidence_codes,
        )
        bond_pdf = pdf_rows[pdf_rows["bond_code"].eq(code)]
        (
            pdf_cash,
            pdf_date,
            pdf_complete,
            parsed_pdf_count,
            complete_pdf_count,
        ) = _pdf_flags(bond_pdf, gap)
        if active_types & FORMAL_EXIT_TYPES:
            market_end_state = "FORMAL_EXIT_MATCHED"
        elif active_types or review_types:
            market_end_state = "OFFICIAL_EVENT_REVIEW"
        else:
            market_end_state = "STALE_PRICE_UNCONFIRMED"
        coverage = coverage_by_code.get(str(code), {})
        records.append({
            "bond_code": str(code),
            "official_identity_present": coverage.get(
                "official_identity_present", False
            ),
            "official_list_date": coverage.get("official_list_date", ""),
            "local_daily_row_count": coverage.get("local_daily_row_count", ""),
            "local_positive_close_count": coverage.get(
                "local_positive_close_count", ""
            ),
            "double_low_row_count": coverage.get("double_low_row_count", ""),
            "double_low_finite_score_count": coverage.get(
                "double_low_finite_score_count", ""
            ),
            "coverage_status": coverage.get(
                "coverage_status", "UNBOUND_UNIT_INPUT"
            ),
            "first_trade_date": pd.Timestamp(first.loc[code]).date().isoformat(),
            "last_price_date": pd.Timestamp(last.loc[code]).date().isoformat(),
            "last_close": close_value,
            "stale_market_sessions": int(stale.loc[code]),
            "active_event_types": active_text,
            "review_event_types": review_text,
            "active_event_count": int(
                (
                    bond_events["status"].eq("ACTIVE")
                    & bond_events["match_state"].eq("MATCHED")
                ).sum()
            ),
            "review_event_count": int(
                (
                    ~(
                        bond_events["status"].eq("ACTIVE")
                        & bond_events["match_state"].eq("MATCHED")
                    )
                ).sum()
            ),
            "pdf_parsed_review_count": parsed_pdf_count,
            "pdf_review_has_cash": pdf_cash,
            "pdf_review_has_effective_date": pdf_date,
            "pdf_review_complete_candidate": pdf_complete,
            "pdf_review_complete_candidate_count": complete_pdf_count,
            "executable_cash_evidence": executable_cash,
            "account_dependent_recovery_evidence": (
                str(code) in account_evidence_codes
            ),
            "staged_partial_recovery_evidence": (
                str(code) in staged_evidence_codes
            ),
            "market_end_state": market_end_state,
            "gap_class": gap,
            "priority": _priority(gap, close_value),
            "source_gap_class": provisional_by_code[code]["gap_class"],
            "source_priority": provisional_by_code[code]["priority"],
            "research_status": (
                "READY_FOR_ENGINE_INPUT"
                if executable_cash
                else "BLOCKED_TERMINAL_DATA"
            ),
        })

    for code, gap in sorted(coverage_blockers.items()):
        coverage = coverage_by_code[code]
        bond_events = event_rows[event_rows["bond_code"].eq(code)]
        has_positive = code in last.index
        last_date = pd.Timestamp(last.loc[code]) if has_positive else pd.NaT
        first_date = pd.Timestamp(first.loc[code]) if has_positive else pd.NaT
        close_value = float(last_close.loc[code]) if has_positive else np.nan
        stale_value = int(stale.loc[code]) if code in stale.index else ""
        records.append({
            "bond_code": code,
            "official_identity_present": coverage["official_identity_present"],
            "official_list_date": coverage["official_list_date"],
            "local_daily_row_count": coverage["local_daily_row_count"],
            "local_positive_close_count": coverage[
                "local_positive_close_count"
            ],
            "double_low_row_count": coverage["double_low_row_count"],
            "double_low_finite_score_count": coverage[
                "double_low_finite_score_count"
            ],
            "coverage_status": coverage["coverage_status"],
            "first_trade_date": (
                first_date.date().isoformat() if pd.notna(first_date) else ""
            ),
            "last_price_date": (
                last_date.date().isoformat() if pd.notna(last_date) else ""
            ),
            "last_close": close_value,
            "stale_market_sessions": stale_value,
            "active_event_types": _event_sets(bond_events, active=True),
            "review_event_types": _event_sets(bond_events, active=False),
            "active_event_count": int((
                bond_events["status"].eq("ACTIVE")
                & bond_events["match_state"].eq("MATCHED")
            ).sum()),
            "review_event_count": int((~(
                bond_events["status"].eq("ACTIVE")
                & bond_events["match_state"].eq("MATCHED")
            )).sum()),
            "pdf_parsed_review_count": 0,
            "pdf_review_has_cash": False,
            "pdf_review_has_effective_date": False,
            "pdf_review_complete_candidate": False,
            "pdf_review_complete_candidate_count": 0,
            "executable_cash_evidence": False,
            "account_dependent_recovery_evidence": (
                code in account_evidence_codes
            ),
            "staged_partial_recovery_evidence": (
                code in staged_evidence_codes
            ),
            "market_end_state": "DATA_COVERAGE_UNRESOLVED",
            "gap_class": gap,
            "priority": 0,
            "source_gap_class": gap,
            "source_priority": 0,
            "research_status": "BLOCKED_TERMINAL_DATA",
        })

    manifest = pd.DataFrame(records)
    if not manifest.empty:
        manifest = manifest.sort_values(
            ["priority", "last_price_date", "bond_code"],
        ).reset_index(drop=True)
    counts = (
        manifest["gap_class"].value_counts().sort_index().to_dict()
        if not manifest.empty
        else {}
    )
    terminal_cash_ready = True
    if ended_codes:
        terminal_rows = manifest[
            manifest["bond_code"].isin({str(code) for code in ended_codes})
        ]
        terminal_cash_ready = (
            len(terminal_rows) == len(ended_codes)
            and terminal_rows["executable_cash_evidence"].all()
        )
    summary = {
        "market_cutoff": calendar[-1].date().isoformat(),
        "research_start": (
            start_day.date().isoformat() if start_day is not None else None
        ),
        "stale_sessions_threshold": int(stale_sessions),
        "all_bonds_with_positive_close": int(last.size),
        "all_stale_price_candidate_count": int(len(all_ended_codes)),
        "pre_research_terminal_excluded_count": int(pre_research_excluded),
        "outside_research_universe_excluded_count": int(
            outside_universe_excluded
        ),
        "stale_price_candidate_count": int(len(ended_codes)),
        "terminal_bond_count": int(len(ended_codes)),
        "manifest_row_count": int(len(manifest)),
        "gap_counts": {str(key): int(value) for key, value in counts.items()},
        "executable_cash_bond_count": int(
            manifest["executable_cash_evidence"].sum()
        ) if not manifest.empty else 0,
        "account_dependent_recovery_bond_count": int(
            manifest["account_dependent_recovery_evidence"].sum()
        ) if not manifest.empty else 0,
        "account_dependent_cash_tier_conditionally_usable_bond_count": int(
            manifest["account_dependent_recovery_evidence"].sum()
        ) if not manifest.empty else 0,
        "unused_account_dependent_recovery_codes": sorted(
            account_evidence_codes - set(manifest["bond_code"].astype(str))
        ) if not manifest.empty else sorted(account_evidence_codes),
        "staged_partial_recovery_bond_count": int(
            manifest["staged_partial_recovery_evidence"].sum()
        ) if not manifest.empty else 0,
        "unused_staged_recovery_codes": sorted(
            staged_evidence_codes - set(manifest["bond_code"].astype(str))
        ) if not manifest.empty else sorted(staged_evidence_codes),
        "pdf_review_cash_bond_count": int(
            manifest["pdf_review_has_cash"].sum()
        ) if not manifest.empty else 0,
        "pdf_review_complete_candidate_bond_count": int(
            manifest["pdf_review_complete_candidate"].sum()
        ) if not manifest.empty else 0,
        "priority_zero_count": int(
            manifest["priority"].eq(0).sum()
        ) if not manifest.empty else 0,
        "review_queue_source_integrity": queue_source_integrity,
        "official_universe_binding_status": (
            "BOUND" if denominator_bound else "UNBOUND_UNIT_INPUT"
        ),
        "official_identity_count": (
            int(len(official_identity)) if denominator_bound else 0
        ),
        "official_identity_set_sha256": (
            _identity_set_sha256(set(
                _validate_official_identity_frame(official_identity)[
                    "bond_code"
                ].astype(str)
            ))
            if denominator_bound else None
        ),
        "coverage_blocker_count": int(len(coverage_blockers)),
        "coverage_gap_counts": {
            str(key): int(value)
            for key, value in pd.Series(
                list(coverage_blockers.values()), dtype="string"
            ).value_counts().sort_index().to_dict().items()
        },
        "official_universe_coverage_sha256": (
            _canonical_sha256(coverage_rows) if denominator_bound else None
        ),
        "official_universe_coverage": coverage_rows,
        "gate_status": (
            "READY"
            if denominator_bound
            and not coverage_blockers
            and terminal_cash_ready
            else "BLOCKED_TERMINAL_DATA"
        ),
        "boundary": (
            "A stale price series is only a terminal-evidence candidate, not "
            "proof of delisting. PDF parser output remains review-only; "
            "account-dependent cash tiers are usable only by an account-aware "
            "engine after the complete creditor claim is proven below the "
            "official threshold, while any excess and all staged recovery "
            "remain non-executable; "
            "the denominator is bound to a hash-verified official listing "
            "identity universe; missing whole-bond daily or double-low data "
            "is a blocking gap and never shrinks the denominator; "
            "missing evidence never creates an exit price or zero recovery."
        ),
    }
    return manifest, summary


def _unique_temporary_path(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=path.parent,
        prefix=f".{path.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        return Path(handle.name)


def _write_csv_temporary(frame: pd.DataFrame, path: Path) -> Path:
    tmp = _unique_temporary_path(path)
    try:
        frame.to_csv(tmp, index=False, encoding="utf-8-sig")
        return tmp
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _write_json_temporary(payload: dict, path: Path) -> Path:
    tmp = _unique_temporary_path(path)
    try:
        tmp.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return tmp
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise


def _publish_terminal_outputs(
    manifest: pd.DataFrame,
    summary: dict,
    output_csv: Path,
    output_json: Path,
) -> dict:
    output_csv = Path(output_csv)
    output_json = Path(output_json)
    if output_csv.resolve() == output_json.resolve():
        raise ValueError("terminal CSV and JSON outputs must be different files")
    csv_tmp: Path | None = None
    json_tmp: Path | None = None
    with exclusive_artifact_lock(output_csv):
        try:
            csv_tmp = _write_csv_temporary(manifest, output_csv)
            payload = copy.deepcopy(summary)
            payload["manifest_csv"] = str(output_csv)
            payload["manifest_csv_sha256"] = _file_sha256(csv_tmp)
            payload["manifest_semantic_hash_version"] = (
                TERMINAL_MANIFEST_SEMANTIC_HASH_VERSION
            )
            payload["manifest_semantic_sha256"] = (
                terminal_manifest_semantic_sha256(csv_tmp)
            )
            json_tmp = _write_json_temporary(payload, output_json)
            csv_tmp.replace(output_csv)
            csv_tmp = None
            json_tmp.replace(output_json)
            json_tmp = None
            return payload
        finally:
            if csv_tmp is not None:
                csv_tmp.unlink(missing_ok=True)
            if json_tmp is not None:
                json_tmp.unlink(missing_ok=True)


def run(
    *,
    output_csv: Path = OUTPUT_CSV,
    output_json: Path = OUTPUT_JSON,
    stale_sessions: int = STALE_SESSIONS,
    research_start: str | pd.Timestamp | None = RESEARCH_START,
    through: str | pd.Timestamp | None = None,
    research_panel_path: Path = RESEARCH_PANEL_PATH,
    official_identity_path: Path = OFFICIAL_IDENTITY_PATH,
    official_identity_manifest_path: Path = OFFICIAL_IDENTITY_MANIFEST_PATH,
    review_event_path: Path = REVIEW_EVENT_PATH,
    manual_review_event_path: Path = MANUAL_REVIEW_EVENT_PATH,
    review_queue_path: Path = REVIEW_QUEUE_PATH,
    account_dependent_path: Path = ACCOUNT_DEPENDENT_PATH,
    staged_recovery_path: Path = STAGED_RECOVERY_PATH,
    resolution_path: Path = RESOLUTION_PATH,
    resolution_manifest_path: Path = RESOLUTION_MANIFEST_PATH,
    include_verified_cash: bool = True,
) -> dict:
    ensure_dirs()
    cb_daily = load_all("cb")
    daily_dates = pd.to_datetime(cb_daily["date"], errors="coerce")
    if daily_dates.notna().sum() == 0:
        raise ValueError("convertible-bond daily history has no valid dates")
    latest_local_date = daily_dates.max().normalize()
    market_cutoff = (
        pd.Timestamp(through).normalize()
        if through is not None else latest_local_date
    )
    if market_cutoff > latest_local_date:
        raise ValueError("requested terminal audit cutoff exceeds local market data")
    cb_daily = cb_daily[
        pd.to_datetime(cb_daily["date"], errors="coerce").le(market_cutoff)
    ].copy()
    official_identity, official_identity_input = _load_official_identity(
        official_identity_path,
        official_identity_manifest_path,
        through=market_cutoff,
    )
    events = load_history(
        require_complete=True,
        start=research_start or RESEARCH_START,
        through=market_cutoff,
        include_verified_cash=include_verified_cash,
    )
    review_events = _read_review_events(review_event_path)
    manual_review_events = _read_review_events(manual_review_event_path)
    combined_review_events = pd.concat(
        [review_events, manual_review_events],
        ignore_index=True,
    ).reindex(columns=EVENT_COLUMNS)
    if not combined_review_events.empty:
        duplicated = combined_review_events["event_id"].duplicated(
            keep=False
        )
        if duplicated.any():
            raise ValueError(
                "terminal review event sidecars collide: "
                f"{sorted(combined_review_events.loc[duplicated, 'event_id'])[:10]}"
            )
        collisions = (
            set(events["event_id"])
            & set(combined_review_events["event_id"])
        )
        if collisions:
            raise ValueError(
                "terminal review event identities collide with history: "
                f"{sorted(collisions)[:10]}"
            )
        events = pd.concat(
            [events, combined_review_events],
            ignore_index=True,
        ).reindex(columns=EVENT_COLUMNS)
    pdf_extracts = _read_pdf_extracts()
    review_queue = (
        pd.read_csv(
            review_queue_path,
            dtype=str,
            keep_default_na=False,
        )
        if Path(review_queue_path).exists()
        else pd.DataFrame(columns=QUEUE_COLUMNS)
    )
    account_dependent_recovery = _read_account_dependent_recovery(
        account_dependent_path
    )
    staged_recovery = _read_staged_recovery(staged_recovery_path)
    resolutions = load_resolutions(
        resolution_path,
        resolution_manifest_path,
        required=False,
    )
    research_panel = _load_research_panel(research_panel_path)
    manifest, summary = build_terminal_manifest(
        cb_daily,
        events,
        pdf_extracts,
        review_queue,
        account_dependent_recovery,
        staged_recovery,
        resolutions=resolutions,
        stale_sessions=stale_sessions,
        research_start=research_start,
        official_identity=official_identity,
        research_panel=research_panel,
    )
    summary.update({
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "verified_cash_sidecar_loaded": bool(include_verified_cash),
        "inputs": {
            "corporate_action_history_sha256": _file_sha256(
                DATA_DIR / "redemption" / "corporate_action_history.csv"
            ),
            "research_panel_sha256": _file_sha256(research_panel_path),
            "official_listing_identity": official_identity_input,
            "review_event_sidecar": (
                {
                    "path": str(Path(review_event_path)),
                    "sha256": _file_sha256(review_event_path),
                    "rows": int(len(review_events)),
                }
                if Path(review_event_path).exists()
                else None
            ),
            "manual_review_event_sidecar": (
                {
                    "path": str(Path(manual_review_event_path)),
                    "sha256": _file_sha256(manual_review_event_path),
                    "rows": int(len(manual_review_events)),
                }
                if Path(manual_review_event_path).exists()
                else None
            ),
            "pdf_extract_files": [
                {
                    "path": str(path),
                    "sha256": _file_sha256(path),
                }
                for path in _pdf_extract_paths()
            ],
            "review_queue": (
                {
                    "path": str(Path(review_queue_path)),
                    "sha256": _file_sha256(review_queue_path),
                    "rows": int(len(review_queue)),
                }
                if Path(review_queue_path).exists()
                else None
            ),
            "account_dependent_recovery": {
                "path": str(Path(account_dependent_path)),
                "sha256": _file_sha256(account_dependent_path),
                "rows": int(len(account_dependent_recovery)),
                "artifact_status": "REVIEW_ONLY",
            },
            "staged_recovery": {
                "path": str(Path(staged_recovery_path)),
                "sha256": _file_sha256(staged_recovery_path),
                "rows": int(len(staged_recovery)),
                "artifact_status": "REVIEW_ONLY",
            },
            "terminal_cash_date_resolutions": (
                {
                    "path": str(Path(resolution_path)),
                    "sha256": _file_sha256(resolution_path),
                    "rows": int(len(resolutions)),
                }
                if not resolutions.empty
                else None
            ),
            "terminal_cash_date_resolution_manifest": (
                {
                    "path": str(Path(resolution_manifest_path)),
                    "sha256": _file_sha256(resolution_manifest_path),
                }
                if not resolutions.empty
                else None
            ),
        },
    })
    summary = _publish_terminal_outputs(
        manifest,
        summary,
        Path(output_csv),
        Path(output_json),
    )
    print(f"[terminal-audit] wrote {output_csv}")
    print(f"[terminal-audit] wrote {output_json}")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-csv", type=Path, default=OUTPUT_CSV)
    parser.add_argument("--output-json", type=Path, default=OUTPUT_JSON)
    parser.add_argument("--stale-sessions", type=int, default=STALE_SESSIONS)
    parser.add_argument("--research-start", default=RESEARCH_START)
    parser.add_argument(
        "--through",
        default=None,
        help="explicit frozen market cutoff; default requires current coverage",
    )
    parser.add_argument(
        "--research-panel",
        type=Path,
        default=RESEARCH_PANEL_PATH,
    )
    parser.add_argument(
        "--official-identity",
        type=Path,
        default=OFFICIAL_IDENTITY_PATH,
    )
    parser.add_argument(
        "--official-identity-manifest",
        type=Path,
        default=OFFICIAL_IDENTITY_MANIFEST_PATH,
    )
    parser.add_argument(
        "--review-events",
        type=Path,
        default=REVIEW_EVENT_PATH,
    )
    parser.add_argument(
        "--review-queue",
        type=Path,
        default=REVIEW_QUEUE_PATH,
    )
    parser.add_argument(
        "--manual-review-events",
        type=Path,
        default=MANUAL_REVIEW_EVENT_PATH,
    )
    parser.add_argument(
        "--account-dependent-recovery",
        type=Path,
        default=ACCOUNT_DEPENDENT_PATH,
    )
    parser.add_argument(
        "--staged-recovery",
        type=Path,
        default=STAGED_RECOVERY_PATH,
    )
    parser.add_argument("--resolutions", type=Path, default=RESOLUTION_PATH)
    parser.add_argument(
        "--resolution-manifest",
        type=Path,
        default=RESOLUTION_MANIFEST_PATH,
    )
    parser.add_argument(
        "--exclude-verified-cash",
        action="store_true",
        help=(
            "rebuild the source audit without loading the promoted cash "
            "sidecar; required when that sidecar is stale"
        ),
    )
    args = parser.parse_args()
    run(
        output_csv=args.output_csv,
        output_json=args.output_json,
        stale_sessions=args.stale_sessions,
        research_start=args.research_start,
        through=args.through,
        research_panel_path=args.research_panel,
        official_identity_path=args.official_identity,
        official_identity_manifest_path=args.official_identity_manifest,
        review_event_path=args.review_events,
        manual_review_event_path=args.manual_review_events,
        review_queue_path=args.review_queue,
        account_dependent_path=args.account_dependent_recovery,
        staged_recovery_path=args.staged_recovery,
        resolution_path=args.resolutions,
        resolution_manifest_path=args.resolution_manifest,
        include_verified_cash=not args.exclude_verified_cash,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
