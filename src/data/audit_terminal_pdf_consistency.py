"""Audit cross-document consistency of terminal cash evidence.

The PDF extractor is intentionally review-only.  This module adds a second
machine check before human verification: implementation and result notices
for the same bond should agree on redemption amount and payment date, and
obviously implausible parser outputs must remain blocked.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import io
import json
import os
import re
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import DATA_DIR
from src.data.build_terminal_review_queue import (
    QUEUE_COLUMNS,
    REVIEW_QUEUE_PATH,
    candidate_fingerprint,
)
from src.data.extract_corporate_action_pdf import SUPPORTED_PARSER_VERSIONS
from src.data.file_lock import exclusive_artifact_lock
from src.data.terminal_cash_date_resolutions import (
    RESOLUTION_COLUMNS,
    RESOLUTION_MANIFEST_PATH,
    RESOLUTION_PATH,
    load_resolutions,
)

AUDIT_PATH = DATA_DIR / "redemption" / "terminal_pdf_consistency_audit.csv"
AUDIT_JSON_PATH = (
    DATA_DIR / "redemption" / "terminal_pdf_consistency_audit.json"
)

AUDIT_COLUMNS = [
    "bond_code",
    "event_type",
    "document_count",
    "event_ids",
    "event_stages",
    "announcement_dates",
    "gross_amounts",
    "gross_amount_min",
    "gross_amount_max",
    "gross_amount_spread",
    "payment_dates",
    "payment_date_resolution_id",
    "resolved_payment_date",
    "delist_dates",
    "personal_net_values",
    "personal_net_consistent",
    "amount_consistent",
    "payment_date_consistent",
    "delist_date_consistent",
    "cash_effective_date_policy",
    "event_type_consistent",
    "personal_net_plausible",
    "has_implementation",
    "has_result",
    "complete_document_count",
    "complete_implementation_count",
    "complete_result_count",
    "audit_status",
    "audit_reasons",
]

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_FORMAL_KINDS = frozenset({
    "FORMAL_REDEMPTION",
    "IDENTITY_FORMAL_REDEMPTION",
})
_REVIEWABLE_STATUSES = frozenset({"PENDING", "VERIFIED"})
_COMPLETE_STAGES = frozenset({"IMPLEMENTATION", "REMINDER", "RESULT"})
_AMOUNT_TOLERANCE = 0.005


def _text(value: object) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    return "" if text.lower() in {"", "nan", "none", "<na>"} else text


def _bond_code(value: object) -> str:
    match = re.search(r"(?<!\d)(\d{6})(?!\d)", _text(value))
    return match.group(1) if match else ""


def _unique_text(values: pd.Series) -> list[str]:
    return sorted({_text(value) for value in values if _text(value)})


def _numbers(values: pd.Series) -> list[float]:
    numeric = pd.to_numeric(values, errors="coerce")
    return sorted(
        float(value)
        for value in numeric
        if pd.notna(value) and np.isfinite(value)
    )


def _dates(values: pd.Series) -> list[str]:
    parsed = pd.to_datetime(values, errors="coerce")
    return sorted({
        value.date().isoformat()
        for value in parsed
        if pd.notna(value)
    })


def _format_numbers(values: list[float]) -> str:
    return "|".join(f"{value:.6f}".rstrip("0").rstrip(".") for value in values)


def _require_columns(frame: pd.DataFrame) -> None:
    missing = [column for column in QUEUE_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"terminal review queue missing columns: {missing}")


def _stage_date_valid(row: pd.Series) -> bool:
    stage = _text(row.get("event_stage"))
    if stage not in _COMPLETE_STAGES:
        return False
    announcement = pd.to_datetime(
        row.get("announcement_date"), errors="coerce"
    )
    if pd.isna(announcement):
        return False
    effective_dates = pd.to_datetime(
        pd.Series([
            row.get("payment_date", ""),
            row.get("delist_date", ""),
        ]),
        errors="coerce",
    ).dropna()
    if effective_dates.empty:
        return False
    day_offsets = (effective_dates - announcement).dt.days
    if stage == "IMPLEMENTATION":
        # Date-only metadata cannot establish that a same-day notice was
        # available before cash settlement or account valuation.
        return bool(day_offsets.between(1, 366).all())
    if stage == "REMINDER":
        # A reminder can carry the complete implementation terms, but with
        # date-only metadata it must be published strictly before payment.
        return bool(day_offsets.between(1, 366).all())
    # Result notices can precede the formal delisting by several days.
    return bool(day_offsets.between(-31, 31).all())


def _valid_complete_rows(rows: pd.DataFrame) -> pd.Series:
    amounts = pd.to_numeric(
        rows["formal_cash_per_bond_gross"], errors="coerce"
    )
    has_date = pd.to_datetime(
        rows["payment_date"], errors="coerce"
    ).notna()
    valid_hash = rows["pdf_sha256"].map(
        lambda value: bool(_SHA256_RE.fullmatch(_text(value).lower()))
    )
    return (
        amounts.notna()
        & np.isfinite(amounts)
        & amounts.gt(0)
        & amounts.between(80, 200)
        & has_date
        & valid_hash
        & rows["parser_version"].isin(SUPPORTED_PARSER_VERSIONS)
        & rows["cash_basis"].eq("PDF_BODY_GROSS")
        & rows["parse_status"].eq("PARSED_NEEDS_REVIEW")
        & rows["review_status"].isin(_REVIEWABLE_STATUSES)
        & rows.apply(_stage_date_valid, axis=1)
    )


def _payment_date_resolution(
    group: pd.DataFrame,
    resolutions: pd.DataFrame,
) -> tuple[str, str, str, str]:
    """Return (resolution id, resolved date, excluded event id, error)."""
    if resolutions.empty:
        return "", "", "", ""
    bond_code = _bond_code(group.iloc[0].get("bond_code"))
    matches = resolutions[resolutions["bond_code"].eq(bond_code)]
    if matches.empty:
        return "", "", "", ""
    if len(matches) != 1:
        return "", "", "", "DUPLICATE_PAYMENT_DATE_RESOLUTION"
    resolution = matches.iloc[0]
    accepted = group[group["event_id"].eq(resolution["accepted_event_id"])]
    conflicting = group[
        group["event_id"].eq(resolution["conflicting_event_id"])
    ]
    if len(accepted) != 1 or len(conflicting) != 1:
        return "", "", "", "RESOLUTION_EVENT_ID_MISMATCH"
    accepted_row = accepted.iloc[0]
    conflicting_row = conflicting.iloc[0]
    exact_checks = (
        _text(accepted_row["pdf_url"]) == resolution["accepted_pdf_url"],
        _text(accepted_row["pdf_sha256"]).lower()
        == resolution["accepted_pdf_sha256"],
        _text(accepted_row["payment_date"])
        == resolution["accepted_observed_value"],
        _text(conflicting_row["pdf_url"])
        == resolution["conflicting_pdf_url"],
        _text(conflicting_row["pdf_sha256"]).lower()
        == resolution["conflicting_pdf_sha256"],
        _text(conflicting_row["payment_date"])
        == resolution["conflicting_observed_value"],
        resolution["resolved_value"]
        == resolution["accepted_observed_value"],
    )
    if not all(exact_checks):
        return "", "", "", "RESOLUTION_SOURCE_MISMATCH"
    observed = set(_dates(group["payment_date"]))
    expected = {
        resolution["accepted_observed_value"],
        resolution["conflicting_observed_value"],
    }
    if observed != expected:
        return "", "", "", "RESOLUTION_DATE_SET_MISMATCH"
    accepted_announcement = pd.to_datetime(
        accepted_row["announcement_date"], errors="coerce"
    )
    resolved = pd.to_datetime(resolution["resolved_value"], errors="coerce")
    if (
        _text(accepted_row["event_stage"]) not in {"IMPLEMENTATION", "REMINDER"}
        or pd.isna(accepted_announcement)
        or pd.isna(resolved)
        or accepted_announcement >= resolved
    ):
        return "", "", "", "RESOLUTION_CAUSALITY_MISMATCH"
    return (
        resolution["resolution_id"],
        resolution["resolved_value"],
        resolution["conflicting_event_id"],
        "",
    )


def audit_pdf_consistency(
    queue: pd.DataFrame,
    resolutions: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Return one review-only consistency row per formal-exit bond."""
    _require_columns(queue)
    resolution_rows = (
        resolutions.reindex(columns=RESOLUTION_COLUMNS).fillna("").copy()
        if isinstance(resolutions, pd.DataFrame)
        else pd.DataFrame(columns=RESOLUTION_COLUMNS)
    )
    rows = queue.copy().fillna("")
    rows["bond_code"] = rows["bond_code"].map(_bond_code)
    rows = rows[
        rows["bond_code"].ne("")
        & rows["candidate_kind"].isin(_FORMAL_KINDS)
        & rows["review_status"].ne("RETIRED_SOURCE")
    ].copy()
    if rows.empty:
        return pd.DataFrame(columns=AUDIT_COLUMNS)

    output: list[dict[str, object]] = []
    for bond_code, group in rows.groupby("bond_code", sort=True):
        event_types = _unique_text(group["event_type"])
        stages = _unique_text(group["event_stage"])
        gross = _numbers(group["formal_cash_per_bond_gross"])
        payment_dates = _dates(group["payment_date"])
        delist_dates = _dates(group["delist_date"])
        personal_net = _numbers(
            group["formal_cash_per_bond_personal_net"]
        )
        gross_min = min(gross) if gross else np.nan
        gross_max = max(gross) if gross else np.nan
        spread = gross_max - gross_min if gross else np.nan

        amount_consistent = bool(
            gross and spread <= _AMOUNT_TOLERANCE
        )
        payment_consistent = len(payment_dates) <= 1
        resolution_id = ""
        resolved_payment_date = ""
        excluded_resolution_event_id = ""
        resolution_error = ""
        if not payment_consistent:
            (
                resolution_id,
                resolved_payment_date,
                excluded_resolution_event_id,
                resolution_error,
            ) = _payment_date_resolution(group, resolution_rows)
            if resolution_id and not resolution_error:
                payment_consistent = True
        delist_consistent = len(delist_dates) <= 1
        event_type_consistent = len(event_types) == 1
        personal_net_consistent = bool(
            not personal_net
            or max(personal_net) - min(personal_net) <= _AMOUNT_TOLERANCE
        )
        personal_net_plausible = True
        if personal_net and gross:
            reference_gross = float(np.median(gross))
            personal_net_plausible = all(
                0.8 * reference_gross <= value <= 1.01 * reference_gross
                for value in personal_net
            )

        complete = _valid_complete_rows(group)
        if excluded_resolution_event_id:
            # This document proves the frozen typo pattern, but its raw date
            # cannot count as a complete cash-settlement record.
            complete &= ~group["event_id"].eq(excluded_resolution_event_id)
        complete_count = int(complete.sum())
        complete_implementation_count = int(
            (complete & group["event_stage"].eq("IMPLEMENTATION")).sum()
        )
        complete_result_count = int(
            (complete & group["event_stage"].eq("RESULT")).sum()
        )
        reasons: list[str] = []
        fresh_fingerprints = group.apply(candidate_fingerprint, axis=1)
        stored_fingerprints_match = group[
            "candidate_fingerprint"
        ].eq(fresh_fingerprints)
        reviewed = group["review_status"].isin({
            "VERIFIED",
            "REJECTED",
            "NEEDS_MORE_EVIDENCE",
        })
        reviewed_fingerprints_match = (
            ~reviewed
            | group["reviewed_candidate_fingerprint"].eq(
                fresh_fingerprints
            )
        )
        if not (
            stored_fingerprints_match
            & reviewed_fingerprints_match
        ).all():
            reasons.append("CANDIDATE_FINGERPRINT_MISMATCH")
        if group["review_status"].eq("REJECTED").any():
            reasons.append("HUMAN_REJECTED")
        if group["review_status"].eq("NEEDS_MORE_EVIDENCE").any():
            reasons.append("HUMAN_NEEDS_MORE_EVIDENCE")
        if not group["review_status"].isin(_REVIEWABLE_STATUSES).all():
            invalid_statuses = group[
                ~group["review_status"].isin(
                    _REVIEWABLE_STATUSES
                    | {"REJECTED", "NEEDS_MORE_EVIDENCE"}
                )
            ]
            if not invalid_statuses.empty:
                reasons.append("INVALID_REVIEW_STATUS")
        if not group["parse_status"].eq("PARSED_NEEDS_REVIEW").all():
            reasons.append("INVALID_PARSE_STATUS")
        has_effective_date = (
            pd.to_datetime(
                group["payment_date"], errors="coerce"
            ).notna()
            | pd.to_datetime(
                group["delist_date"], errors="coerce"
            ).notna()
        )
        if (
            has_effective_date.any()
            and not group.loc[has_effective_date].apply(
                _stage_date_valid,
                axis=1,
            ).all()
        ):
            reasons.append("STAGE_DATE_INCONSISTENT")
        if not event_type_consistent:
            reasons.append("EVENT_TYPE_CONFLICT")
        if not gross:
            reasons.append("MISSING_GROSS_AMOUNT")
        elif not amount_consistent:
            reasons.append("GROSS_AMOUNT_CONFLICT")
        elif any(value < 80 or value > 200 for value in gross):
            reasons.append("GROSS_AMOUNT_IMPLAUSIBLE")
        if not payment_consistent:
            reasons.append("PAYMENT_DATE_CONFLICT")
        if resolution_error:
            reasons.append(resolution_error)
        if not delist_consistent:
            reasons.append("DELIST_DATE_CONFLICT")
        if not personal_net_consistent:
            reasons.append("PERSONAL_NET_AMOUNT_CONFLICT")
        if not personal_net_plausible:
            reasons.append("PERSONAL_NET_PARSER_ANOMALY")
        if complete_count == 0:
            reasons.append("NO_COMPLETE_DOCUMENT")

        has_implementation = "IMPLEMENTATION" in stages
        has_result = "RESULT" in stages
        if reasons:
            status = "BLOCKED_CONFLICT_OR_PARSER"
        elif (
            complete_implementation_count >= 1
            and complete_result_count >= 1
        ):
            status = "READY_TWO_DOCUMENT_MANUAL_REVIEW"
        else:
            status = "READY_SINGLE_DOCUMENT_MANUAL_REVIEW"

        output.append({
            "bond_code": bond_code,
            "event_type": "|".join(event_types),
            "document_count": len(group),
            "event_ids": "|".join(_unique_text(group["event_id"])),
            "event_stages": "|".join(stages),
            "announcement_dates": "|".join(
                _dates(group["announcement_date"])
            ),
            "gross_amounts": _format_numbers(gross),
            "gross_amount_min": gross_min,
            "gross_amount_max": gross_max,
            "gross_amount_spread": spread,
            "payment_dates": "|".join(payment_dates),
            "payment_date_resolution_id": resolution_id,
            "resolved_payment_date": resolved_payment_date,
            "delist_dates": "|".join(delist_dates),
            "personal_net_values": _format_numbers(personal_net),
            "personal_net_consistent": personal_net_consistent,
            "amount_consistent": amount_consistent,
            "payment_date_consistent": payment_consistent,
            "delist_date_consistent": delist_consistent,
            "cash_effective_date_policy": "PAYMENT_DATE_REQUIRED",
            "event_type_consistent": event_type_consistent,
            "personal_net_plausible": personal_net_plausible,
            "has_implementation": has_implementation,
            "has_result": has_result,
            "complete_document_count": complete_count,
            "complete_implementation_count": complete_implementation_count,
            "complete_result_count": complete_result_count,
            "audit_status": status,
            "audit_reasons": "|".join(reasons),
        })

    return pd.DataFrame(output, columns=AUDIT_COLUMNS)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_csv_temporary(frame: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8-sig",
        newline="",
        suffix=".csv",
        dir=path.parent,
        delete=False,
    ) as handle:
        temp_path = Path(handle.name)
        frame.to_csv(handle, index=False)
    return temp_path


def _write_json_temporary(
    payload: dict[str, object],
    path: Path,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        encoding="utf-8",
        suffix=".json",
        dir=path.parent,
        delete=False,
    ) as handle:
        temp_path = Path(handle.name)
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    return temp_path


def _semantic_sha256(frame: pd.DataFrame) -> str:
    records = frame.fillna("").to_dict(orient="records")
    encoded = json.dumps(
        records,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _snapshot_id(
    *,
    queue_sha256: str,
    resolution_semantic_sha256: str,
    audit_csv_sha256: str,
    audit_semantic_sha256: str,
) -> str:
    encoded = json.dumps(
        {
            "audit_csv_sha256": audit_csv_sha256,
            "audit_semantic_sha256": audit_semantic_sha256,
            "queue_sha256": queue_sha256,
            "resolution_semantic_sha256": resolution_semantic_sha256,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("ascii")
    return hashlib.sha256(encoded).hexdigest()


def run(
    *,
    queue_path: Path = REVIEW_QUEUE_PATH,
    output_path: Path = AUDIT_PATH,
    json_path: Path = AUDIT_JSON_PATH,
    resolution_path: Path = RESOLUTION_PATH,
    resolution_manifest_path: Path = RESOLUTION_MANIFEST_PATH,
) -> dict[str, object]:
    queue_path = Path(queue_path)
    output_path = Path(output_path)
    json_path = Path(json_path)
    if output_path.resolve() == json_path.resolve():
        raise ValueError("audit CSV and JSON outputs must be different files")
    if queue_path.resolve() in {output_path.resolve(), json_path.resolve()}:
        raise ValueError("review queue must be distinct from audit outputs")

    csv_tmp: Path | None = None
    json_tmp: Path | None = None
    with exclusive_artifact_lock(output_path):
        with exclusive_artifact_lock(queue_path):
            queue_bytes = queue_path.read_bytes()
            queue_sha256 = hashlib.sha256(queue_bytes).hexdigest()
            queue = pd.read_csv(
                io.BytesIO(queue_bytes),
                dtype=str,
                keep_default_na=False,
            )
            resolutions = load_resolutions(
                resolution_path,
                resolution_manifest_path,
                required=False,
            )
            audit = audit_pdf_consistency(queue, resolutions)

            counts = {
                str(key): int(value)
                for key, value in audit[
                    "audit_status"
                ].value_counts().items()
            }
            blocked = audit[
                audit["audit_status"].str.startswith("BLOCKED")
            ]
            resolution_sha256 = (
                _sha256(Path(resolution_path))
                if not resolutions.empty
                else ""
            )
            resolution_semantic_sha256 = (
                _semantic_sha256(
                    resolutions.reindex(columns=RESOLUTION_COLUMNS)
                )
                if not resolutions.empty
                else ""
            )
            try:
                csv_tmp = _write_csv_temporary(audit, output_path)
                audit_csv_sha256 = _sha256(csv_tmp)
                audit_semantic_sha256 = _semantic_sha256(audit)
                payload: dict[str, object] = {
                    "generated_at": dt.datetime.now().isoformat(
                        timespec="seconds"
                    ),
                    "queue_path": str(queue_path.resolve()),
                    "queue_sha256": queue_sha256,
                    "bond_count": int(len(audit)),
                    "status_counts": counts,
                    "blocked_bond_count": int(len(blocked)),
                    "blocked_bonds": blocked[
                        ["bond_code", "audit_reasons"]
                    ].to_dict(orient="records"),
                    "boundary": (
                        "READY means parser outputs agree enough for human "
                        "review only. It never promotes cash or creates an "
                        "executable terminal value."
                    ),
                    "audit_csv": str(output_path.resolve()),
                    "audit_csv_sha256": audit_csv_sha256,
                    "audit_semantic_sha256": audit_semantic_sha256,
                    "terminal_date_resolution_path": (
                        str(Path(resolution_path).resolve())
                        if not resolutions.empty
                        else ""
                    ),
                    "terminal_date_resolution_sha256": resolution_sha256,
                    "terminal_date_resolution_semantic_sha256": (
                        resolution_semantic_sha256
                    ),
                }
                payload["snapshot_id"] = _snapshot_id(
                    queue_sha256=queue_sha256,
                    resolution_semantic_sha256=(
                        resolution_semantic_sha256
                    ),
                    audit_csv_sha256=audit_csv_sha256,
                    audit_semantic_sha256=audit_semantic_sha256,
                )
                json_tmp = _write_json_temporary(payload, json_path)
                os.replace(csv_tmp, output_path)
                csv_tmp = None
                os.replace(json_tmp, json_path)
                json_tmp = None
                return payload
            finally:
                if csv_tmp is not None:
                    csv_tmp.unlink(missing_ok=True)
                if json_tmp is not None:
                    json_tmp.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--queue", type=Path, default=REVIEW_QUEUE_PATH)
    parser.add_argument("--output", type=Path, default=AUDIT_PATH)
    parser.add_argument("--json", type=Path, default=AUDIT_JSON_PATH)
    parser.add_argument("--resolutions", type=Path, default=RESOLUTION_PATH)
    parser.add_argument(
        "--resolution-manifest",
        type=Path,
        default=RESOLUTION_MANIFEST_PATH,
    )
    args = parser.parse_args()
    payload = run(
        queue_path=args.queue,
        output_path=args.output,
        json_path=args.json,
        resolution_path=args.resolutions,
        resolution_manifest_path=args.resolution_manifest,
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
