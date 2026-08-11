"""Promote fingerprint-bound human reviews into executable cash events.

The generated CSV is an immutable sidecar to the official announcement
history.  Only explicitly VERIFIED formal-exit rows that pass the independent
PDF consistency and queue-completeness checks can enter it.
"""
from __future__ import annotations

import argparse
import datetime as dt
import functools
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DATA_DIR
from src.data.audit_terminal_evidence import (
    OUTPUT_JSON as TERMINAL_MANIFEST_JSON_PATH,
    _identity_set_sha256,
    _load_official_identity,
    _pdf_extract_paths,
    _review_queue_source_integrity,
)
from src.data.audit_terminal_pdf_consistency import (
    AUDIT_COLUMNS,
    audit_pdf_consistency,
)
from src.data.build_terminal_review_queue import (
    MANIFEST_REQUIRED_COLUMNS,
    QUEUE_COLUMNS,
    REVIEW_QUEUE_PATH,
    _deduplicate_pdf_sources,
    candidate_fingerprint,
)
from src.data.corporate_actions import (
    FORMAL_EXIT_TYPES,
    VERIFIED_CASH_BASIS,
    VERIFIED_CASH_EVENT_PATH,
    VERIFIED_CASH_EVENT_PREFIX,
    VERIFIED_CASH_EVENT_STAGES,
    VERIFIED_CASH_EVIDENCE_LEVEL,
    VERIFIED_CASH_MANIFEST_PATH,
    VERIFIED_CASH_MATCH_METHOD,
    VERIFIED_CASH_SCHEMA_VERSION,
    is_official_verified_cash_pdf_url,
    load_history,
)
from src.data.extract_corporate_action_pdf import (
    PARSER_VERSION,
    PDF_CACHE_DIR,
    PDF_EXTRACT_COLUMNS,
    pdf_cache_path,
)
from src.data.fetch_corporate_action_history import (
    EVENT_COLUMNS,
    EVENT_HISTORY_PATH,
    HISTORY_COVERAGE_PATH,
    RAW_HISTORY_PATH,
)
from src.data.file_lock import exclusive_artifact_lock
from src.data.terminal_cash_date_resolutions import (
    RESOLUTION_MANIFEST_PATH,
    RESOLUTION_PATH,
    load_resolutions,
)

TERMINAL_MANIFEST_PATH = (
    DATA_DIR / "redemption" / "terminal_evidence_gap_manifest.csv"
)
_FORMAL_KINDS = frozenset({
    "FORMAL_REDEMPTION",
    "IDENTITY_FORMAL_REDEMPTION",
})
_READY_AUDIT_STATES = frozenset({
    "READY_SINGLE_DOCUMENT_MANUAL_REVIEW",
    "READY_TWO_DOCUMENT_MANUAL_REVIEW",
})
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _text(value: object) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    return "" if text.lower() in {"", "nan", "none", "<na>"} else text


def _normalise_code(value: object) -> str:
    match = re.search(r"(?<!\d)(\d{6})(?!\d)", _text(value))
    return match.group(1) if match else ""


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _format_number(value: float) -> str:
    return f"{float(value):.10f}".rstrip("0").rstrip(".")


def _effective_date(row: pd.Series) -> pd.Timestamp | None:
    payment = pd.to_datetime(row.get("payment_date", ""), errors="coerce")
    if pd.notna(payment):
        return pd.Timestamp(payment).normalize()
    return None


def _candidate_errors(row: pd.Series) -> list[str]:
    errors: list[str] = []
    current_fingerprint = candidate_fingerprint(row)
    stored_fingerprint = _text(row.get("candidate_fingerprint")).lower()
    reviewed_fingerprint = _text(
        row.get("reviewed_candidate_fingerprint")
    ).lower()
    gross_amount = pd.to_numeric(
        pd.Series([row.get("formal_cash_per_bond_gross")]),
        errors="coerce",
    ).iloc[0]
    personal_net_amount = pd.to_numeric(
        pd.Series([row.get("formal_cash_per_bond_personal_net")]),
        errors="coerce",
    ).iloc[0]
    announced = pd.to_datetime(
        row.get("announcement_date"), errors="coerce"
    )
    effective = _effective_date(row)
    reviewed = pd.to_datetime(row.get("reviewed_at"), errors="coerce")
    if not _text(row.get("event_id")):
        errors.append("MISSING_EVENT_ID")
    if not _text(row.get("announcement_id")):
        errors.append("MISSING_ANNOUNCEMENT_ID")
    if not _normalise_code(row.get("bond_code")):
        errors.append("INVALID_BOND_CODE")
    if _text(row.get("event_type")) not in FORMAL_EXIT_TYPES:
        errors.append("INVALID_EVENT_TYPE")
    if _text(row.get("event_stage")) not in VERIFIED_CASH_EVENT_STAGES:
        errors.append("INVALID_EVENT_STAGE")
    if _text(row.get("candidate_kind")) not in _FORMAL_KINDS:
        errors.append("INVALID_CANDIDATE_KIND")
    if _text(row.get("cash_basis")) != "PDF_BODY_GROSS":
        errors.append("INVALID_SOURCE_CASH_BASIS")
    if _text(row.get("parser_version")) != PARSER_VERSION:
        errors.append("STALE_PARSER_VERSION")
    if _text(row.get("parse_status")) != "PARSED_NEEDS_REVIEW":
        errors.append("INVALID_PARSE_STATUS")
    if _text(row.get("review_status")) != "VERIFIED":
        errors.append("NOT_VERIFIED")
    if not _text(row.get("reviewer")) or pd.isna(reviewed):
        errors.append("MISSING_REVIEW_AUDIT")
    if not _text(row.get("review_notes")):
        errors.append("MISSING_REVIEW_NOTES")
    if not _SHA256_RE.fullmatch(_text(row.get("pdf_sha256")).lower()):
        errors.append("INVALID_PDF_HASH")
    if not is_official_verified_cash_pdf_url(row.get("pdf_url")):
        errors.append("INVALID_PDF_URL")
    if not (
        _SHA256_RE.fullmatch(stored_fingerprint)
        and stored_fingerprint == current_fingerprint
        and reviewed_fingerprint == current_fingerprint
    ):
        errors.append("CANDIDATE_FINGERPRINT_MISMATCH")
    if not (
        pd.notna(gross_amount)
        and np.isfinite(gross_amount)
        and 80 <= float(gross_amount) <= 200
    ):
        errors.append("INVALID_GROSS_AMOUNT")
    if not (
        pd.notna(personal_net_amount)
        and np.isfinite(personal_net_amount)
        and 80 <= float(personal_net_amount) <= 200
    ):
        errors.append("MISSING_OR_INVALID_PERSONAL_NET_AMOUNT")
    elif (
        pd.notna(gross_amount)
        and np.isfinite(gross_amount)
        and float(personal_net_amount) > float(gross_amount) + 1e-9
    ):
        errors.append("PERSONAL_NET_EXCEEDS_GROSS")
    if pd.isna(announced):
        errors.append("INVALID_ANNOUNCEMENT_DATE")
    if effective is None:
        errors.append("MISSING_PAYMENT_DATE")
    return errors


def _base_metadata(
    history: pd.DataFrame,
    candidate: pd.Series,
) -> tuple[str, str]:
    if history.empty:
        return "", ""
    exact = history[
        history["announcement_id"].astype(str).eq(
            _text(candidate.get("announcement_id"))
        )
        & history["bond_code"].astype(str).str.zfill(6).eq(
            _normalise_code(candidate.get("bond_code"))
        )
    ]
    source = exact.iloc[0] if len(exact) == 1 else None
    if source is None:
        return "", ""
    return _text(source.get("bond_name")), _text(source.get("source_stock_code"))


def _build_verified_cash_events(
    review_queue: pd.DataFrame,
    consistency_audit: pd.DataFrame,
    history: pd.DataFrame | None = None,
    *,
    generated_at: str | None = None,
) -> pd.DataFrame:
    """Build one canonical executable cash row per verified bond."""
    missing_queue = set(QUEUE_COLUMNS) - set(review_queue.columns)
    if missing_queue:
        raise ValueError(
            f"terminal review queue missing columns: {sorted(missing_queue)}"
        )
    missing_audit = set(AUDIT_COLUMNS) - set(consistency_audit.columns)
    if missing_audit:
        raise ValueError(
            f"terminal consistency audit missing columns: {sorted(missing_audit)}"
        )
    queue = review_queue.reindex(columns=QUEUE_COLUMNS).fillna("").copy()
    queue["bond_code"] = queue["bond_code"].map(_normalise_code)
    verified = queue[
        queue["review_status"].eq("VERIFIED")
        & queue["candidate_kind"].isin(_FORMAL_KINDS)
    ].copy()
    if verified.empty:
        return pd.DataFrame(columns=EVENT_COLUMNS)
    for field in ("announcement_id", "pdf_sha256"):
        cross_bond = verified.groupby(field, dropna=False)["bond_code"].nunique()
        if (cross_bond > 1).any():
            raise ValueError(
                f"verified terminal evidence reuses {field} across bonds"
            )

    audit = consistency_audit.reindex(columns=AUDIT_COLUMNS).fillna("").copy()
    audit["bond_code"] = audit["bond_code"].map(_normalise_code)
    if audit["bond_code"].duplicated().any():
        raise ValueError("terminal consistency audit has duplicate bond rows")
    history_rows = (
        history.reindex(columns=EVENT_COLUMNS).fillna("").copy()
        if isinstance(history, pd.DataFrame)
        else pd.DataFrame(columns=EVENT_COLUMNS)
    )
    timestamp = generated_at or dt.datetime.now().isoformat(timespec="seconds")
    output: list[dict[str, str]] = []

    for bond_code, group in verified.groupby("bond_code", sort=True):
        invalid: list[str] = []
        for _, candidate in group.iterrows():
            errors = _candidate_errors(candidate)
            if errors:
                invalid.append(
                    f"{_text(candidate['event_id'])}:{'|'.join(errors)}"
                )
        if invalid:
            raise ValueError(
                f"verified terminal bond {bond_code} has invalid review rows: "
                + "; ".join(invalid)
            )
        consistency = audit[audit["bond_code"].eq(bond_code)]
        if len(consistency) != 1:
            raise ValueError(
                f"verified terminal bond {bond_code} has no unique consistency audit"
            )
        audit_row = consistency.iloc[0]
        if (
            _text(audit_row["audit_status"]) not in _READY_AUDIT_STATES
            or _text(audit_row["audit_reasons"])
        ):
            raise ValueError(
                f"verified terminal bond {bond_code} is blocked by consistency audit"
            )
        ranked = group.copy()
        ranked["_stage_rank"] = ranked["event_stage"].map(
            {"IMPLEMENTATION": 0, "REMINDER": 1, "RESULT": 2}
        ).fillna(9)
        ranked["_announced"] = pd.to_datetime(
            ranked["announcement_date"], errors="coerce"
        )
        ranked = ranked.sort_values(
            ["_stage_rank", "_announced", "event_id"],
            kind="stable",
        )
        chosen = ranked.iloc[0]
        effective = _effective_date(chosen)
        if effective is None:
            raise AssertionError("validated candidate lost effective date")
        announced = pd.Timestamp(chosen["_announced"]).normalize()
        if announced >= effective:
            raise ValueError(
                f"verified terminal bond {bond_code} has "
                "NONCAUSAL_EFFECTIVE_DATE"
            )
        amount = float(chosen["formal_cash_per_bond_personal_net"])
        bond_name, stock_code = _base_metadata(history_rows, chosen)
        row = {column: "" for column in EVENT_COLUMNS}
        row.update({
            "event_id": VERIFIED_CASH_EVENT_PREFIX + _text(chosen["event_id"]),
            "announcement_id": _text(chosen["announcement_id"]),
            "bond_code": bond_code,
            "bond_name": bond_name,
            "source_stock_code": stock_code,
            "event_type": _text(chosen["event_type"]),
            "event_stage": _text(chosen["event_stage"]),
            "action": "CASH_SETTLE",
            "known_at": announced.date().isoformat(),
            "effective_date": effective.date().isoformat(),
            "cash_per_bond": _format_number(amount),
            "cash_basis": VERIFIED_CASH_BASIS,
            "source_pdf_sha256": _text(chosen["pdf_sha256"]).lower(),
            "review_fingerprint": _text(
                chosen["reviewed_candidate_fingerprint"]
            ).lower(),
            "reviewer": _text(chosen["reviewer"]),
            "reviewed_at": _text(chosen["reviewed_at"]),
            "announcement_title": _text(chosen["announcement_title"]),
            "announcement_url": _text(chosen["pdf_url"]),
            "match_state": "MATCHED",
            "match_method": VERIFIED_CASH_MATCH_METHOD,
            "evidence_level": VERIFIED_CASH_EVIDENCE_LEVEL,
            "status": "ACTIVE",
            "fetched_at": timestamp,
        })
        output.append(row)

    events = pd.DataFrame(output, columns=EVENT_COLUMNS)
    if (
        events["event_id"].duplicated().any()
        or events["bond_code"].duplicated().any()
        or events["announcement_id"].duplicated().any()
        or events["source_pdf_sha256"].duplicated().any()
    ):
        raise ValueError("promoted terminal cash rows have duplicate identities")
    return events.sort_values("bond_code").reset_index(drop=True)


def _atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8-sig",
        newline="",
        suffix=".csv",
        dir=path.parent,
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
        frame.to_csv(handle, index=False)
    os.replace(temporary, path)


def _atomic_json(payload: dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        suffix=".json",
        dir=path.parent,
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    os.replace(temporary, path)


def _source(path: Path) -> dict[str, str]:
    return {"path": str(Path(path).resolve()), "sha256": _sha256(Path(path))}


def _load_terminal_audit_contract(
    manifest_path: Path,
    manifest_json_path: Path,
) -> tuple[pd.DataFrame, dict[str, object]]:
    manifest_path = Path(manifest_path)
    manifest_json_path = Path(manifest_json_path)
    if not manifest_path.exists() or not manifest_json_path.exists():
        raise FileNotFoundError(
            "terminal evidence CSV/JSON pair is incomplete; rerun terminal audit"
        )
    try:
        payload = json.loads(manifest_json_path.read_text(encoding="utf-8"))
    except (OSError, TypeError, ValueError) as exc:
        raise ValueError("terminal evidence audit JSON is invalid") from exc
    if not isinstance(payload, dict):
        raise ValueError("terminal evidence audit JSON must be an object")
    csv_hash = _sha256(manifest_path)
    if _text(payload.get("manifest_csv_sha256")).lower() != csv_hash:
        raise ValueError("terminal evidence CSV hash does not match audit JSON")
    recorded_path = _text(payload.get("manifest_csv"))
    if not recorded_path or Path(recorded_path).resolve() != manifest_path.resolve():
        raise ValueError("terminal evidence audit JSON points to another CSV")
    manifest = pd.read_csv(
        manifest_path, dtype=str, keep_default_na=False
    )
    missing = set(MANIFEST_REQUIRED_COLUMNS) - set(manifest.columns)
    if missing:
        raise ValueError(
            f"terminal evidence manifest missing columns: {sorted(missing)}"
        )
    expected_semantic = _text(payload.get("manifest_semantic_sha256")).lower()
    if not _SHA256_RE.fullmatch(expected_semantic):
        raise ValueError("terminal evidence semantic hash is invalid")
    if payload.get("official_universe_binding_status") != "BOUND":
        raise ValueError("terminal evidence audit is not bound to official identity")
    if int(payload.get("coverage_blocker_count", -1)) != 0:
        raise ValueError("terminal evidence audit has official-universe blockers")
    cutoff = pd.to_datetime(payload.get("market_cutoff"), errors="coerce")
    if pd.isna(cutoff):
        raise ValueError("terminal evidence audit has invalid market cutoff")
    inputs = payload.get("inputs")
    official = (
        inputs.get("official_listing_identity")
        if isinstance(inputs, dict)
        else None
    )
    if not isinstance(official, dict):
        raise ValueError("terminal evidence audit has no official identity contract")
    identity_path = Path(_text(official.get("path")))
    identity_manifest_path = Path(_text(official.get("manifest_path")))
    identity, identity_source = _load_official_identity(
        identity_path,
        identity_manifest_path,
        through=pd.Timestamp(cutoff).normalize(),
    )
    expected_count = int(payload.get("official_identity_count", -1))
    if expected_count != len(identity) or expected_count != int(
        official.get("row_count", -1)
    ):
        raise ValueError("terminal evidence official identity count mismatch")
    identity_hash = _identity_set_sha256(set(identity["bond_code"].astype(str)))
    if identity_hash != _text(payload.get("official_identity_set_sha256")).lower():
        raise ValueError("terminal evidence official identity set mismatch")
    if identity_hash != _text(official.get("identity_set_sha256")).lower():
        raise ValueError("terminal evidence input identity set mismatch")
    if identity_source["sha256"] != _text(official.get("sha256")).lower():
        raise ValueError("terminal evidence official identity CSV changed")
    return manifest, payload


def _official_pdf_sources(
    events: pd.DataFrame,
    pdf_cache_dir: Path,
) -> list[dict[str, str]]:
    sources: list[dict[str, str]] = []
    digests = sorted(set(events["source_pdf_sha256"].astype(str).str.lower()))
    for digest in digests:
        if not _SHA256_RE.fullmatch(digest):
            raise RuntimeError("promoted cash event has an invalid PDF hash")
        path = pdf_cache_path(digest, Path(pdf_cache_dir))
        if not path.is_file() or _sha256(path) != digest:
            raise RuntimeError(
                f"verified official PDF cache is missing or corrupt: {digest}"
            )
        sources.append(_source(path))
    return sources


def _read_pdf_sources(paths: list[Path]) -> pd.DataFrame:
    pieces = [
        pd.read_csv(path, dtype=str, keep_default_na=False)
        .reindex(columns=PDF_EXTRACT_COLUMNS)
        .fillna("")
        for path in paths
    ]
    combined = pd.concat(pieces, ignore_index=True).fillna("")
    return _deduplicate_pdf_sources(combined)


def _with_promotion_lock(function):
    @functools.wraps(function)
    def wrapped(*args, **kwargs):
        output_path = Path(
            kwargs.get("output_path", VERIFIED_CASH_EVENT_PATH)
        )
        with exclusive_artifact_lock(output_path):
            return function(*args, **kwargs)

    return wrapped


@_with_promotion_lock
def run(
    *,
    review_queue_path: Path = REVIEW_QUEUE_PATH,
    terminal_manifest_path: Path = TERMINAL_MANIFEST_PATH,
    terminal_manifest_json_path: Path = TERMINAL_MANIFEST_JSON_PATH,
    history_path: Path = EVENT_HISTORY_PATH,
    history_coverage_path: Path = HISTORY_COVERAGE_PATH,
    raw_history_path: Path = RAW_HISTORY_PATH,
    pdf_extract_paths: list[Path] | None = None,
    output_path: Path = VERIFIED_CASH_EVENT_PATH,
    output_manifest_path: Path = VERIFIED_CASH_MANIFEST_PATH,
    resolution_path: Path = RESOLUTION_PATH,
    resolution_manifest_path: Path = RESOLUTION_MANIFEST_PATH,
    pdf_cache_dir: Path = PDF_CACHE_DIR,
    generated_at: str | None = None,
) -> dict[str, object]:
    paths = [Path(path) for path in (pdf_extract_paths or _pdf_extract_paths())]
    if not paths:
        raise FileNotFoundError("no corporate-action PDF extract sidecars found")
    queue = pd.read_csv(
        review_queue_path, dtype=str, keep_default_na=False
    ).reindex(columns=QUEUE_COLUMNS).fillna("")
    manifest, terminal_audit = _load_terminal_audit_contract(
        terminal_manifest_path,
        terminal_manifest_json_path,
    )
    pdf_extracts = _read_pdf_sources(paths)
    source_integrity = _review_queue_source_integrity(
        manifest,
        pdf_extracts,
        queue,
    )
    if not source_integrity["complete"]:
        raise RuntimeError(
            "terminal review queue does not completely match current source candidates"
        )
    history = load_history(
        path=history_path,
        require_complete=True,
        coverage_path=history_coverage_path,
        raw_path=raw_history_path,
        include_verified_cash=False,
    )
    resolutions = load_resolutions(
        resolution_path,
        resolution_manifest_path,
        required=False,
    )
    consistency = audit_pdf_consistency(queue, resolutions)
    timestamp = generated_at or dt.datetime.now().isoformat(timespec="seconds")
    events = _build_verified_cash_events(
        queue,
        consistency,
        history,
        generated_at=timestamp,
    )
    official_pdf_files = _official_pdf_sources(events, Path(pdf_cache_dir))
    output_path = Path(output_path)
    output_manifest_path = Path(output_manifest_path)
    _atomic_csv(events, output_path)
    payload: dict[str, object] = {
        "schema_version": VERIFIED_CASH_SCHEMA_VERSION,
        "generated_at": timestamp,
        "event_count": int(len(events)),
        "bond_count": int(events["bond_code"].nunique()) if len(events) else 0,
        "output_path": str(output_path.resolve()),
        "output_sha256": _sha256(output_path),
        "inputs": {
            "corporate_action_history": _source(history_path),
            "corporate_action_coverage": _source(history_coverage_path),
            "raw_corporate_action_history": _source(raw_history_path),
            "review_queue": _source(review_queue_path),
            "terminal_manifest": _source(terminal_manifest_path),
            "terminal_manifest_json": _source(terminal_manifest_json_path),
            "official_listing_identity": terminal_audit["inputs"][
                "official_listing_identity"
            ],
            "pdf_extract_files": [_source(path) for path in paths],
            "official_pdf_files": official_pdf_files,
        },
        "review_queue_source_integrity": source_integrity,
        "boundary": (
            "Only fingerprint-bound VERIFIED formal-exit PDF evidence is "
            "promoted. Pending, rejected, conflicted, incomplete, default and "
            "putback rows remain non-executable."
        ),
    }
    if not resolutions.empty:
        payload["inputs"].update({
            "terminal_cash_date_resolutions": _source(resolution_path),
            "terminal_cash_date_resolution_manifest": _source(
                resolution_manifest_path
            ),
        })
    _atomic_json(payload, output_manifest_path)
    print(f"[terminal-cash-promotion] wrote {output_path}")
    print(f"[terminal-cash-promotion] wrote {output_manifest_path}")
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--review-queue", type=Path, default=REVIEW_QUEUE_PATH)
    parser.add_argument(
        "--terminal-manifest", type=Path, default=TERMINAL_MANIFEST_PATH
    )
    parser.add_argument(
        "--terminal-manifest-json",
        type=Path,
        default=TERMINAL_MANIFEST_JSON_PATH,
    )
    parser.add_argument("--history", type=Path, default=EVENT_HISTORY_PATH)
    parser.add_argument(
        "--history-coverage", type=Path, default=HISTORY_COVERAGE_PATH
    )
    parser.add_argument("--raw-history", type=Path, default=RAW_HISTORY_PATH)
    parser.add_argument("--output", type=Path, default=VERIFIED_CASH_EVENT_PATH)
    parser.add_argument(
        "--output-manifest", type=Path, default=VERIFIED_CASH_MANIFEST_PATH
    )
    parser.add_argument("--resolutions", type=Path, default=RESOLUTION_PATH)
    parser.add_argument(
        "--resolution-manifest",
        type=Path,
        default=RESOLUTION_MANIFEST_PATH,
    )
    parser.add_argument(
        "--pdf-cache-dir",
        type=Path,
        default=PDF_CACHE_DIR,
    )
    args = parser.parse_args()
    run(
        review_queue_path=args.review_queue,
        terminal_manifest_path=args.terminal_manifest,
        terminal_manifest_json_path=args.terminal_manifest_json,
        history_path=args.history,
        history_coverage_path=args.history_coverage,
        raw_history_path=args.raw_history,
        output_path=args.output,
        output_manifest_path=args.output_manifest,
        resolution_path=args.resolutions,
        resolution_manifest_path=args.resolution_manifest,
        pdf_cache_dir=args.pdf_cache_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
