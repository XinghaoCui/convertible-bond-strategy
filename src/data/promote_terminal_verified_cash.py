"""Promote fingerprint-bound human reviews into executable cash events.

The generated CSV is an immutable sidecar to the official announcement
history.  Only explicitly VERIFIED formal-exit rows that pass the independent
PDF consistency and queue-completeness checks can enter it.
"""
from __future__ import annotations

import argparse
import datetime as dt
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
    VERIFIED_CASH_EVIDENCE_LEVEL,
    VERIFIED_CASH_MANIFEST_PATH,
    VERIFIED_CASH_SCHEMA_VERSION,
    load_history,
)
from src.data.extract_corporate_action_pdf import (
    PDF_EXTRACT_COLUMNS,
    SUPPORTED_PARSER_VERSIONS,
)
from src.data.fetch_corporate_action_history import (
    EVENT_COLUMNS,
    EVENT_HISTORY_PATH,
    HISTORY_COVERAGE_PATH,
    RAW_HISTORY_PATH,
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
    for column in ("payment_date", "delist_date"):
        value = pd.to_datetime(row.get(column, ""), errors="coerce")
        if pd.notna(value):
            return pd.Timestamp(value).normalize()
    return None


def _candidate_errors(row: pd.Series) -> list[str]:
    errors: list[str] = []
    current_fingerprint = candidate_fingerprint(row)
    stored_fingerprint = _text(row.get("candidate_fingerprint")).lower()
    reviewed_fingerprint = _text(
        row.get("reviewed_candidate_fingerprint")
    ).lower()
    amount = pd.to_numeric(
        pd.Series([row.get("formal_cash_per_bond_gross")]),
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
    if _text(row.get("event_stage")) not in {"IMPLEMENTATION", "RESULT"}:
        errors.append("INVALID_EVENT_STAGE")
    if _text(row.get("candidate_kind")) not in _FORMAL_KINDS:
        errors.append("INVALID_CANDIDATE_KIND")
    if _text(row.get("cash_basis")) != "PDF_BODY_GROSS":
        errors.append("INVALID_SOURCE_CASH_BASIS")
    if _text(row.get("parser_version")) not in SUPPORTED_PARSER_VERSIONS:
        errors.append("UNSUPPORTED_PARSER_VERSION")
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
    if not _text(row.get("pdf_url")).lower().startswith(("http://", "https://")):
        errors.append("INVALID_PDF_URL")
    if not (
        _SHA256_RE.fullmatch(stored_fingerprint)
        and stored_fingerprint == current_fingerprint
        and reviewed_fingerprint == current_fingerprint
    ):
        errors.append("CANDIDATE_FINGERPRINT_MISMATCH")
    if not (
        pd.notna(amount)
        and np.isfinite(amount)
        and 80 <= float(amount) <= 200
    ):
        errors.append("INVALID_GROSS_AMOUNT")
    if pd.isna(announced):
        errors.append("INVALID_ANNOUNCEMENT_DATE")
    if effective is None:
        errors.append("MISSING_EFFECTIVE_DATE")
    return errors


def _base_metadata(
    history: pd.DataFrame,
    candidate: pd.Series,
) -> tuple[str, str]:
    if history.empty:
        return "", ""
    code = _normalise_code(candidate.get("bond_code"))
    matches = history[
        history["bond_code"].astype(str).str.zfill(6).eq(code)
    ].copy()
    exact = matches[
        matches["announcement_id"].astype(str).eq(
            _text(candidate.get("announcement_id"))
        )
    ]
    source = exact.iloc[0] if not exact.empty else (
        matches.iloc[-1] if not matches.empty else None
    )
    if source is None:
        return "", ""
    return _text(source.get("bond_name")), _text(source.get("source_stock_code"))


def build_verified_cash_events(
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
            {"IMPLEMENTATION": 0, "RESULT": 1}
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
        if announced > effective:
            raise ValueError(
                f"verified terminal bond {bond_code} has "
                "NONCAUSAL_EFFECTIVE_DATE"
            )
        amount = float(chosen["formal_cash_per_bond_gross"])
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
            "match_method": "HUMAN_VERIFIED_PDF_FINGERPRINT",
            "evidence_level": VERIFIED_CASH_EVIDENCE_LEVEL,
            "status": "ACTIVE",
            "fetched_at": timestamp,
        })
        output.append(row)

    events = pd.DataFrame(output, columns=EVENT_COLUMNS)
    if events["event_id"].duplicated().any() or events["bond_code"].duplicated().any():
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


def _read_pdf_sources(paths: list[Path]) -> pd.DataFrame:
    pieces = [
        pd.read_csv(path, dtype=str, keep_default_na=False)
        .reindex(columns=PDF_EXTRACT_COLUMNS)
        .fillna("")
        for path in paths
    ]
    combined = pd.concat(pieces, ignore_index=True).fillna("")
    return _deduplicate_pdf_sources(combined)


def run(
    *,
    review_queue_path: Path = REVIEW_QUEUE_PATH,
    terminal_manifest_path: Path = TERMINAL_MANIFEST_PATH,
    history_path: Path = EVENT_HISTORY_PATH,
    history_coverage_path: Path = HISTORY_COVERAGE_PATH,
    raw_history_path: Path = RAW_HISTORY_PATH,
    pdf_extract_paths: list[Path] | None = None,
    output_path: Path = VERIFIED_CASH_EVENT_PATH,
    output_manifest_path: Path = VERIFIED_CASH_MANIFEST_PATH,
    generated_at: str | None = None,
) -> dict[str, object]:
    paths = [Path(path) for path in (pdf_extract_paths or _pdf_extract_paths())]
    if not paths:
        raise FileNotFoundError("no corporate-action PDF extract sidecars found")
    queue = pd.read_csv(
        review_queue_path, dtype=str, keep_default_na=False
    ).reindex(columns=QUEUE_COLUMNS).fillna("")
    manifest = pd.read_csv(
        terminal_manifest_path, dtype=str, keep_default_na=False
    )
    missing_manifest = set(MANIFEST_REQUIRED_COLUMNS) - set(manifest.columns)
    if missing_manifest:
        raise ValueError(
            f"terminal evidence manifest missing columns: {sorted(missing_manifest)}"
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
    consistency = audit_pdf_consistency(queue)
    timestamp = generated_at or dt.datetime.now().isoformat(timespec="seconds")
    events = build_verified_cash_events(
        queue,
        consistency,
        history,
        generated_at=timestamp,
    )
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
            "pdf_extract_files": [_source(path) for path in paths],
        },
        "review_queue_source_integrity": source_integrity,
        "boundary": (
            "Only fingerprint-bound VERIFIED formal-exit PDF evidence is "
            "promoted. Pending, rejected, conflicted, incomplete, default and "
            "putback rows remain non-executable."
        ),
    }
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
    parser.add_argument("--history", type=Path, default=EVENT_HISTORY_PATH)
    parser.add_argument(
        "--history-coverage", type=Path, default=HISTORY_COVERAGE_PATH
    )
    parser.add_argument("--raw-history", type=Path, default=RAW_HISTORY_PATH)
    parser.add_argument("--output", type=Path, default=VERIFIED_CASH_EVENT_PATH)
    parser.add_argument(
        "--output-manifest", type=Path, default=VERIFIED_CASH_MANIFEST_PATH
    )
    args = parser.parse_args()
    run(
        review_queue_path=args.review_queue,
        terminal_manifest_path=args.terminal_manifest,
        history_path=args.history,
        history_coverage_path=args.history_coverage,
        raw_history_path=args.raw_history,
        output_path=args.output,
        output_manifest_path=args.output_manifest,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
