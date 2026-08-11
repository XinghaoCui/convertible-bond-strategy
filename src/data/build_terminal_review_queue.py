"""Build a review-only queue for terminal corporate-action PDF evidence.

This module never promotes evidence, mutates corporate-action history, or
creates an executable exit price.  It only preserves source candidates and
human review metadata in a separate CSV.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import tempfile
from decimal import Decimal, InvalidOperation
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DATA_DIR
from src.data.corporate_actions import FORMAL_EXIT_TYPES
from src.data.extract_corporate_action_pdf import (
    PARSER_VERSION,
    PDF_EXTRACT_COLUMNS,
    SUPPORTED_PARSER_VERSIONS,
)
from src.data.file_lock import exclusive_artifact_lock

MANIFEST_PATH = (
    DATA_DIR / "redemption" / "terminal_evidence_gap_manifest.csv"
)
REVIEW_QUEUE_PATH = DATA_DIR / "redemption" / "terminal_review_queue.csv"

MANIFEST_REQUIRED_COLUMNS = ["bond_code", "gap_class", "priority"]
PDF_REQUIRED_COLUMNS = list(PDF_EXTRACT_COLUMNS)

QUEUE_COLUMNS = [
    "event_id",
    "pdf_sha256",
    "bond_code",
    "gap_class",
    "priority",
    "candidate_kind",
    "announcement_id",
    "announcement_date",
    "event_type",
    "event_stage",
    "announcement_title",
    "pdf_url",
    "payment_date",
    "delist_date",
    "default_recovery_per_bond",
    "put_price_per_bond",
    "formal_cash_per_bond_gross",
    "formal_cash_per_bond_personal_net",
    "cash_basis",
    "parser_version",
    "candidate_fingerprint",
    "parse_status",
    "parse_notes",
    "parsed_at",
    "review_status",
    "reviewer",
    "reviewed_at",
    "review_notes",
    "reviewed_candidate_fingerprint",
    "review_reset_at",
    "review_reset_reason",
    "queued_at",
    "last_seen_at",
    "retired_at",
    "retirement_reason",
    "retired_from_status",
]

MANUAL_COLUMNS = [
    "reviewer",
    "reviewed_at",
    "review_notes",
    "reviewed_candidate_fingerprint",
]
REVIEW_STATUSES = frozenset({
    "PENDING",
    "VERIFIED",
    "REJECTED",
    "NEEDS_MORE_EVIDENCE",
    "RETIRED_SOURCE",
})

_GAP_RULES = {
    "DEFAULT_RECOVERY_MANUAL": (
        frozenset({"OFFICIAL_DEFAULT"}),
        "default_recovery_per_bond",
        "DEFAULT_RECOVERY",
        frozenset({"PDF_BODY_DEFAULT_RECOVERY"}),
    ),
    "PUTBACK_POLICY_AND_BODY_REQUIRED": (
        frozenset({"OFFICIAL_PUT"}),
        "put_price_per_bond",
        "PUTBACK",
        frozenset({"PDF_BODY_PUT_PRICE"}),
    ),
    "FORMAL_EXIT_BODY_CASH_REQUIRED": (
        frozenset(FORMAL_EXIT_TYPES),
        "cash_per_bond_gross",
        "FORMAL_REDEMPTION",
        frozenset({"PDF_BODY_GROSS"}),
    ),
    # A formal redemption result can resolve a title-only termination gap.
    "TERMINATION_CAUSE_UNRESOLVED": (
        frozenset(FORMAL_EXIT_TYPES),
        "cash_per_bond_gross",
        "FORMAL_REDEMPTION",
        frozenset({"PDF_BODY_GROSS"}),
    ),
    "IDENTITY_REVIEW_REQUIRED": (
        frozenset(FORMAL_EXIT_TYPES),
        "cash_per_bond_gross",
        "IDENTITY_FORMAL_REDEMPTION",
        frozenset({"PDF_BODY_GROSS"}),
    ),
}

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_REVIEWED_STATUSES = frozenset({
    "VERIFIED",
    "REJECTED",
    "NEEDS_MORE_EVIDENCE",
})
_NUMERIC_PDF_COLUMNS = frozenset({
    "cash_per_bond_gross",
    "cash_per_bond_personal_net",
    "put_price_per_bond",
    "default_recovery_per_bond",
})
_DUPLICATE_CONSISTENCY_COLUMNS = tuple(
    column
    for column in PDF_REQUIRED_COLUMNS
    if column not in {
        "event_id",
        "parser_version",
        "parse_status",
        "parse_notes",
        "parsed_at",
    }
)
_FINGERPRINT_COLUMNS = (
    "event_id",
    "announcement_id",
    "announcement_date",
    "event_stage",
    "announcement_title",
    "pdf_url",
    "bond_code",
    "event_type",
    "candidate_kind",
    "pdf_sha256",
    "parser_version",
    "cash_basis",
    "parse_status",
    "parse_notes",
    "default_recovery_per_bond",
    "put_price_per_bond",
    "formal_cash_per_bond_gross",
    "formal_cash_per_bond_personal_net",
    "payment_date",
    "delist_date",
)


def _text(value: object) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    return "" if text.lower() in {"", "nan", "none", "<na>"} else text


def _bond_code(value: object) -> str:
    match = re.search(r"(?<!\d)(\d{6})(?!\d)", _text(value))
    return match.group(1) if match else ""


def _normalise_sha256(value: object) -> str:
    return _text(value).lower()


def _has_amount(value: object) -> bool:
    amount = pd.to_numeric(pd.Series([value]), errors="coerce").iloc[0]
    return bool(pd.notna(amount) and np.isfinite(amount) and amount >= 0)


def _has_date(row: pd.Series) -> bool:
    values = pd.Series([
        _text(row.get("payment_date", "")),
        _text(row.get("delist_date", "")),
    ])
    return bool(pd.to_datetime(values, errors="coerce").notna().any())


def candidate_fingerprint(row: pd.Series | dict[str, object]) -> str:
    payload = {
        column: _text(row.get(column, ""))
        for column in _FINGERPRINT_COLUMNS
    }
    serialised = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(serialised).hexdigest()


def _require_columns(
    frame: pd.DataFrame,
    required: list[str],
    label: str,
) -> None:
    missing = [column for column in required if column not in frame.columns]
    if missing:
        raise ValueError(f"{label} missing required columns: {missing}")


def _empty_queue() -> pd.DataFrame:
    return pd.DataFrame(columns=QUEUE_COLUMNS)


def _normalise_existing(existing: pd.DataFrame | None) -> pd.DataFrame:
    if existing is None or existing.empty:
        return _empty_queue()
    out = existing.copy()
    for column in QUEUE_COLUMNS:
        if column not in out.columns:
            out[column] = ""
    out = out.reindex(columns=QUEUE_COLUMNS).fillna("")
    out["event_id"] = out["event_id"].map(_text)
    out["pdf_sha256"] = out["pdf_sha256"].map(_normalise_sha256)
    out["bond_code"] = out["bond_code"].map(_bond_code)
    statuses = out["review_status"].map(_text)
    invalid = sorted(set(statuses) - REVIEW_STATUSES - {""})
    if invalid:
        raise ValueError(f"review queue has invalid review_status: {invalid}")
    out["review_status"] = statuses.where(statuses.ne(""), "PENDING")
    valid_identity = out["event_id"].ne("") & out["pdf_sha256"].map(
        lambda value: bool(_SHA256_RE.fullmatch(value))
    )
    duplicate_identity = out.loc[valid_identity].duplicated(
        ["event_id", "pdf_sha256"],
        keep=False,
    )
    if duplicate_identity.any():
        duplicate_keys = sorted({
            (row["event_id"], row["pdf_sha256"])
            for _, row in out.loc[valid_identity].loc[duplicate_identity].iterrows()
        })
        raise ValueError(
            "existing review queue has duplicate (event_id, pdf_sha256) "
            f"identities: {duplicate_keys}"
        )
    return out


def _manifest_lookup(manifest: pd.DataFrame) -> dict[str, dict[str, str]]:
    _require_columns(
        manifest,
        MANIFEST_REQUIRED_COLUMNS,
        "terminal evidence manifest",
    )
    rows = manifest.copy().fillna("")
    rows["bond_code"] = rows["bond_code"].map(_bond_code)
    rows = rows[rows["bond_code"].ne("")]
    duplicates = rows["bond_code"].duplicated(keep=False)
    if duplicates.any():
        codes = sorted(rows.loc[duplicates, "bond_code"].unique())
        raise ValueError(f"manifest has duplicate bond_code rows: {codes}")
    return {
        row["bond_code"]: {
            "gap_class": (
                _text(row.get("source_gap_class"))
                or _text(row["gap_class"])
            ),
            "priority": (
                _text(row.get("source_priority"))
                or _text(row["priority"])
            ),
        }
        for _, row in rows.iterrows()
    }


def _candidate_rows(
    manifest: pd.DataFrame,
    pdf_reviews: pd.DataFrame,
    *,
    now: str,
) -> pd.DataFrame:
    _require_columns(pdf_reviews, PDF_REQUIRED_COLUMNS, "PDF review sidecar")
    manifest_by_bond = _manifest_lookup(manifest)
    candidates: list[dict[str, str]] = []

    for _, source in pdf_reviews.fillna("").iterrows():
        if _text(source.get("parse_status")) != "PARSED_NEEDS_REVIEW":
            continue
        if (
            _text(source.get("parser_version"))
            not in SUPPORTED_PARSER_VERSIONS
        ):
            continue
        event_id = _text(source.get("event_id"))
        bond_code = _bond_code(source.get("bond_code"))
        pdf_sha256 = _normalise_sha256(source.get("pdf_sha256"))
        manifest_row = manifest_by_bond.get(bond_code)
        if not event_id or manifest_row is None:
            continue
        if not _SHA256_RE.fullmatch(pdf_sha256):
            continue

        gap_class = manifest_row["gap_class"]
        rule = _GAP_RULES.get(gap_class)
        if rule is None:
            continue
        allowed_types, amount_column, candidate_kind, allowed_cash_bases = rule
        event_type = _text(source.get("event_type"))
        cash_basis = _text(source.get("cash_basis"))
        # A later formal redemption supersedes an earlier put-only gap. The
        # candidate still requires a fingerprint-bound human review below.
        if (
            gap_class == "PUTBACK_POLICY_AND_BODY_REQUIRED"
            and event_type in FORMAL_EXIT_TYPES
            and cash_basis == "PDF_BODY_GROSS"
        ):
            allowed_types = frozenset(FORMAL_EXIT_TYPES)
            amount_column = "cash_per_bond_gross"
            candidate_kind = "FORMAL_REDEMPTION"
            allowed_cash_bases = frozenset({"PDF_BODY_GROSS"})
        if event_type not in allowed_types:
            continue
        if cash_basis not in allowed_cash_bases:
            continue
        if not _has_amount(source.get(amount_column)) or not _has_date(source):
            continue

        row = {column: "" for column in QUEUE_COLUMNS}
        row.update({
            "event_id": event_id,
            "pdf_sha256": pdf_sha256,
            "bond_code": bond_code,
            "gap_class": gap_class,
            "priority": manifest_row["priority"],
            "candidate_kind": candidate_kind,
            "announcement_id": _text(source.get("announcement_id")),
            "announcement_date": _text(source.get("announcement_date")),
            "event_type": event_type,
            "event_stage": _text(source.get("event_stage")),
            "announcement_title": _text(source.get("announcement_title")),
            "pdf_url": _text(source.get("pdf_url")),
            "payment_date": _text(source.get("payment_date")),
            "delist_date": _text(source.get("delist_date")),
            "cash_basis": _text(source.get("cash_basis")),
            "parser_version": _text(source.get("parser_version")),
            "parse_status": _text(source.get("parse_status")),
            "parse_notes": _text(source.get("parse_notes")),
            "parsed_at": _text(source.get("parsed_at")),
            "review_status": "PENDING",
            "queued_at": now,
            "last_seen_at": now,
        })
        if candidate_kind == "DEFAULT_RECOVERY":
            row["default_recovery_per_bond"] = _text(
                source.get("default_recovery_per_bond")
            )
        elif candidate_kind == "PUTBACK":
            row["put_price_per_bond"] = _text(
                source.get("put_price_per_bond")
            )
        else:
            row["formal_cash_per_bond_gross"] = _text(
                source.get("cash_per_bond_gross")
            )
            row["formal_cash_per_bond_personal_net"] = _text(
                source.get("cash_per_bond_personal_net")
            )
        row["candidate_fingerprint"] = candidate_fingerprint(row)
        candidates.append(row)

    if not candidates:
        return _empty_queue()
    out = pd.DataFrame(candidates, columns=QUEUE_COLUMNS)
    out = out.sort_values(
        ["parsed_at", "event_id", "pdf_sha256"],
        kind="stable",
    ).drop_duplicates(["event_id", "pdf_sha256"], keep="last")
    return out.reset_index(drop=True)


def _queue_key(row: pd.Series) -> tuple[str, str]:
    return (_text(row["event_id"]), _normalise_sha256(row["pdf_sha256"]))


def build_review_queue(
    manifest: pd.DataFrame,
    pdf_reviews: pd.DataFrame,
    existing: pd.DataFrame | None = None,
    *,
    now: str | None = None,
) -> pd.DataFrame:
    """Return review candidates without promoting any row to VERIFIED."""
    timestamp = now or dt.datetime.now().isoformat(timespec="seconds")
    current = _candidate_rows(manifest, pdf_reviews, now=timestamp)
    old = _normalise_existing(existing)

    old_by_key = {
        _queue_key(row): row
        for _, row in old.iterrows()
        if _text(row["event_id"]) and _SHA256_RE.fullmatch(
            _normalise_sha256(row["pdf_sha256"])
        )
    }
    current_keys: set[tuple[str, str]] = set()
    merged: list[dict[str, str]] = []

    for _, candidate in current.iterrows():
        key = _queue_key(candidate)
        current_keys.add(key)
        row = candidate.to_dict()
        prior = old_by_key.get(key)
        if prior is not None:
            for column in MANUAL_COLUMNS:
                row[column] = _text(prior.get(column, ""))
            prior_status = _text(prior.get("review_status")) or "PENDING"
            prior_fingerprint = _text(
                prior.get("reviewed_candidate_fingerprint")
            )
            fingerprint_matches = (
                prior_fingerprint
                and prior_fingerprint == row["candidate_fingerprint"]
            )
            if prior_status in _REVIEWED_STATUSES and fingerprint_matches:
                row["review_status"] = prior_status
                row["review_reset_at"] = ""
                row["review_reset_reason"] = ""
            elif prior_status == "PENDING":
                row["review_status"] = "PENDING"
                row["review_reset_at"] = _text(
                    prior.get("review_reset_at")
                )
                row["review_reset_reason"] = _text(
                    prior.get("review_reset_reason")
                )
            else:
                row["review_status"] = "PENDING"
                row["reviewer"] = ""
                row["reviewed_at"] = ""
                row["reviewed_candidate_fingerprint"] = ""
                row["review_reset_at"] = timestamp
                row["review_reset_reason"] = (
                    "CANDIDATE_FIELDS_CHANGED"
                    if prior_status in _REVIEWED_STATUSES
                    else "RETIRED_SOURCE_RETURNED"
                )
            row["queued_at"] = _text(prior.get("queued_at")) or timestamp
            row["retired_at"] = ""
            row["retirement_reason"] = ""
            row["retired_from_status"] = ""
        merged.append(row)

    current_event_ids = set(current["event_id"].astype(str))
    sidecar_event_ids = {
        _text(value)
        for value in pdf_reviews.get("event_id", pd.Series(dtype=str))
        if _text(value)
    }
    for _, prior in old.iterrows():
        key = _queue_key(prior)
        if key in current_keys:
            continue
        row = prior.to_dict()
        if _text(row.get("review_status")) != "RETIRED_SOURCE":
            row["retired_from_status"] = (
                _text(row.get("review_status")) or "PENDING"
            )
            row["review_status"] = "RETIRED_SOURCE"
            row["retired_at"] = timestamp
        if not _text(row.get("retirement_reason")):
            if _text(row.get("event_id")) in current_event_ids:
                row["retirement_reason"] = "PDF_HASH_CHANGED"
            elif _text(row.get("event_id")) in sidecar_event_ids:
                row["retirement_reason"] = "SOURCE_NO_LONGER_ELIGIBLE"
            else:
                row["retirement_reason"] = "SOURCE_REMOVED"
        merged.append(row)

    if not merged:
        return _empty_queue()
    out = pd.DataFrame(merged, columns=QUEUE_COLUMNS).fillna("")
    out["_retired"] = out["review_status"].eq("RETIRED_SOURCE")
    out["_priority"] = pd.to_numeric(out["priority"], errors="coerce").fillna(
        np.inf
    )
    out = out.sort_values(
        ["_retired", "_priority", "bond_code", "event_id", "pdf_sha256"],
        kind="stable",
    ).drop(columns=["_retired", "_priority"])
    return out.reindex(columns=QUEUE_COLUMNS).reset_index(drop=True)


def record_review(
    queue: pd.DataFrame,
    *,
    event_id: str,
    pdf_sha256: str,
    status: str,
    reviewer: str,
    notes: str,
    reviewed_at: str | None = None,
) -> pd.DataFrame:
    """Bind a human decision to the exact candidate fields reviewed."""
    out = _normalise_existing(queue)
    normalised_status = _text(status).upper()
    if normalised_status not in _REVIEWED_STATUSES:
        raise ValueError(
            f"review status must be one of {sorted(_REVIEWED_STATUSES)}"
        )
    reviewer_text = _text(reviewer)
    notes_text = _text(notes)
    if not reviewer_text or not notes_text:
        raise ValueError("reviewer and notes are required")
    key = (_text(event_id), _normalise_sha256(pdf_sha256))
    matches = out.apply(_queue_key, axis=1).map(lambda value: value == key)
    if int(matches.sum()) != 1:
        raise ValueError("review target must match exactly one queue row")
    index = out.index[matches][0]
    if out.at[index, "review_status"] == "RETIRED_SOURCE":
        raise ValueError("cannot review a retired source")
    stored_fingerprint = _text(out.at[index, "candidate_fingerprint"])
    current_fingerprint = candidate_fingerprint(out.loc[index])
    if not _SHA256_RE.fullmatch(stored_fingerprint):
        raise ValueError("candidate fingerprint is missing or invalid")
    if stored_fingerprint != current_fingerprint:
        raise ValueError(
            "candidate fingerprint does not match current candidate fields"
        )
    timestamp = reviewed_at or dt.datetime.now().isoformat(timespec="seconds")
    if pd.isna(pd.to_datetime(timestamp, errors="coerce")):
        raise ValueError("reviewed_at is invalid")
    out.at[index, "review_status"] = normalised_status
    out.at[index, "reviewer"] = reviewer_text
    out.at[index, "reviewed_at"] = timestamp
    out.at[index, "review_notes"] = notes_text
    out.at[index, "reviewed_candidate_fingerprint"] = current_fingerprint
    out.at[index, "review_reset_at"] = ""
    out.at[index, "review_reset_reason"] = ""
    return out


def _read_csv(path: Path, *, required: list[str], label: str) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{label} not found: {path}")
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    _require_columns(frame, required, label)
    return frame


def _equivalent_pdf_value(column: str, left: object, right: object) -> bool:
    left_text = _text(left)
    right_text = _text(right)
    if not left_text or not right_text:
        return True
    if column not in _NUMERIC_PDF_COLUMNS:
        return left_text == right_text
    try:
        return Decimal(left_text) == Decimal(right_text)
    except InvalidOperation:
        return left_text == right_text


def _pdf_row_quality(row: pd.Series) -> tuple:
    version = _text(row.get("parser_version", ""))
    sha256 = _text(row.get("pdf_sha256", "")).lower()
    parsed_at = pd.to_datetime(row.get("parsed_at", ""), errors="coerce")
    parsed_order = parsed_at.value if not pd.isna(parsed_at) else -1
    return (
        version == PARSER_VERSION,
        version in SUPPORTED_PARSER_VERSIONS,
        bool(_SHA256_RE.fullmatch(sha256)),
        _text(row.get("parse_status", "")) == "PARSED_NEEDS_REVIEW",
        sum(bool(_text(row.get(column, ""))) for column in PDF_REQUIRED_COLUMNS),
        parsed_order,
    )


def _deduplicate_pdf_sources(frame: pd.DataFrame) -> pd.DataFrame:
    """Prefer a complete current-parser row without merging legacy evidence."""
    selected = []
    inconsistent = []
    for event_id, group in frame.groupby("event_id", sort=False, dropna=False):
        if len(group) == 1:
            selected.append(group.iloc[0])
            continue
        current = group[
            group["parser_version"].eq(PARSER_VERSION)
            & group["parse_status"].eq("PARSED_NEEDS_REVIEW")
            & group["pdf_sha256"].str.lower().str.fullmatch(r"[0-9a-f]{64}")
        ]
        if len(current) == 1:
            canonical = current.iloc[0]
            source_columns = (
                "announcement_id",
                "bond_code",
                "event_type",
                "pdf_url",
                "pdf_sha256",
            )
            source_compatible = all(
                not _text(value)
                or _text(value).lower() == _text(canonical[column]).lower()
                for column in source_columns
                for value in group[column]
            )
            if source_compatible:
                # A reviewed parser upgrade may deliberately correct fields
                # extracted from the exact same PDF bytes. The new row is the
                # only authority; the review fingerprint will still reset.
                selected.append(canonical)
                continue
        conflict = any(
            not _equivalent_pdf_value(column, left, right)
            for column in _DUPLICATE_CONSISTENCY_COLUMNS
            for left_index, left in enumerate(group[column].tolist())
            for right in group[column].tolist()[left_index + 1:]
        )
        if conflict:
            inconsistent.append(_text(event_id))
            continue
        best_index = max(group.index, key=lambda index: _pdf_row_quality(group.loc[index]))
        selected.append(group.loc[best_index])
    if inconsistent:
        raise ValueError(
            "PDF review sidecars contain conflicting event identities: "
            f"{sorted(inconsistent)[:10]}"
        )
    if not selected:
        return frame.iloc[0:0].copy()
    return pd.DataFrame(selected).reindex(columns=PDF_REQUIRED_COLUMNS).fillna("")


def _read_pdf_sources(path: Path | None) -> pd.DataFrame:
    paths = (
        [Path(path)]
        if path is not None
        else sorted(
            item
            for item in (DATA_DIR / "redemption").glob(
                "corporate_action*_extracts.csv"
            )
            if item.is_file()
        )
    )
    if not paths:
        raise FileNotFoundError("no corporate-action PDF review sidecars found")
    pieces = []
    for item in paths:
        frame = pd.read_csv(item, dtype=str, keep_default_na=False)
        _require_columns(
            frame,
            ["event_id"],
            f"PDF review sidecar {item.name}",
        )
        # Older review-only sidecars predate several parser columns. Missing
        # fields remain blank and therefore cannot become eligible candidates.
        pieces.append(
            frame.reindex(columns=PDF_REQUIRED_COLUMNS).fillna("")
        )
    combined = pd.concat(pieces, ignore_index=True).fillna("")
    return _deduplicate_pdf_sources(combined)


def _read_existing(path: Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        return _empty_queue()
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    return _normalise_existing(frame)


def _atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    os.close(fd)
    tmp = Path(tmp_name)
    try:
        frame.to_csv(tmp, index=False, encoding="utf-8-sig")
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def record_review_file(
    path: Path = REVIEW_QUEUE_PATH,
    **review: str,
) -> pd.DataFrame:
    """Record a fingerprint-bound human decision without a lost-update race."""
    path = Path(path)
    with exclusive_artifact_lock(path):
        queue = _read_existing(path)
        reviewed = record_review(queue, **review)
        _atomic_csv(reviewed, path)
    return reviewed


def run(
    *,
    manifest_path: Path = MANIFEST_PATH,
    pdf_review_path: Path | None = None,
    output_path: Path = REVIEW_QUEUE_PATH,
    now: str | None = None,
) -> pd.DataFrame:
    with exclusive_artifact_lock(Path(output_path)):
        manifest = _read_csv(
            manifest_path,
            required=MANIFEST_REQUIRED_COLUMNS,
            label="terminal evidence manifest",
        )
        pdf_reviews = _read_pdf_sources(pdf_review_path)
        queue = build_review_queue(
            manifest,
            pdf_reviews,
            _read_existing(output_path),
            now=now,
        )
        _atomic_csv(queue, output_path)
    pending = int(queue["review_status"].eq("PENDING").sum())
    retired = int(queue["review_status"].eq("RETIRED_SOURCE").sum())
    print(
        f"[terminal-review-queue] wrote {output_path} "
        f"(pending={pending}, retired_source={retired})"
    )
    return queue


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument(
        "--pdf-review",
        type=Path,
        default=None,
        help="single PDF sidecar; omitted means all corporate_action*_extracts.csv",
    )
    parser.add_argument("--output", type=Path, default=REVIEW_QUEUE_PATH)
    args = parser.parse_args()
    run(
        manifest_path=args.manifest,
        pdf_review_path=args.pdf_review,
        output_path=args.output,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
