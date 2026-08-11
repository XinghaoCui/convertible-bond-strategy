"""Fail-closed data audit for the primary CB issuance-supply hypothesis.

This module deliberately does *not* calculate returns, IC, factor values, or
backtests.  It only decides whether the official listing identity file can be
joined to unambiguous, point-in-time initial issuance amounts.  The current
listing identity evidence is an identity/listing-date source, not an issuance
amount source, so callers must provide a separately parsed official evidence
table before the data gate can pass.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import DATA_DIR


AUDIT_VERSION = "primary_issuance_supply_data_audit_v1"
OFFICIAL_IDENTITY_PATH = (
    DATA_DIR / "reference" / "official_cb_listing_identity_history.csv"
)
OFFICIAL_IDENTITY_MANIFEST_PATH = (
    DATA_DIR / "reference" / "official_cb_listing_identity_history.json"
)
PHASES = (
    ("development_2018_2022", pd.Timestamp("2018-01-01"), pd.Timestamp("2022-12-31")),
    ("historical_validation_2023_2024", pd.Timestamp("2023-01-01"), pd.Timestamp("2024-12-31")),
    ("historical_holdout_2025_plus", pd.Timestamp("2025-01-01"), None),
)
MIN_STAGE_ISSUE_SIZE_COVERAGE = 0.90
MIN_PLAUSIBLE_ISSUE_AMOUNT_CNY = 1_000_000.0
MAX_PLAUSIBLE_ISSUE_AMOUNT_CNY = 100_000_000_000.0

IDENTITY_COLUMNS = frozenset({
    "exchange", "bond_code", "bond_name", "announcement_id",
    "announcement_date", "official_url", "pdf_sha256", "parsed_list_date",
    "verification_state",
})
ISSUANCE_COLUMNS = frozenset({
    "bond_code", "announcement_id", "official_url", "pdf_sha256",
    "reported_amount", "reported_unit", "known_at",
})
GAP_COLUMNS = (
    "bond_code", "bond_name", "exchange", "listing_date",
    "identity_announcement_id", "identity_pdf_sha256", "gap_reason",
    "detail",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _code(value: object) -> str:
    digits = "".join(character for character in str(value) if character.isdigit())
    return digits.zfill(6) if len(digits) <= 6 else ""


def _identity_set_sha256(codes: pd.Series) -> str:
    normalised = sorted({_code(code) for code in codes})
    if not normalised or any(not code for code in normalised):
        raise ValueError("official identity contains invalid bond code")
    return hashlib.sha256("\n".join(normalised).encode("ascii")).hexdigest()


def _as_date(values: pd.Series, field: str) -> pd.Series:
    parsed = pd.to_datetime(values, errors="coerce").dt.normalize()
    if parsed.isna().any():
        raise ValueError(f"{field} contains invalid dates")
    return parsed


def _load_identity(
    identity_path: Path,
    manifest_path: Path,
    *,
    through: pd.Timestamp,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    if not identity_path.is_file() or not manifest_path.is_file():
        raise FileNotFoundError("official listing identity CSV/manifest is missing")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError("official listing identity manifest is invalid") from exc
    if not isinstance(manifest, dict):
        raise ValueError("official listing identity manifest must be an object")
    if manifest.get("status") != "PASSED":
        raise ValueError("official listing identity manifest is not PASSED")
    if manifest.get("source_family") != "SSE_SZSE_OFFICIAL":
        raise ValueError("official listing identity source family is not official")
    if not str(manifest.get("parser_version", "")).startswith(
        "official_cb_listing_identity_v"
    ):
        raise ValueError("official listing identity parser version is invalid")
    if manifest.get("exclusive_run_lock") is not True:
        raise ValueError("official listing identity was not built under a lock")
    if manifest.get("strict_pagination_and_count_checks") is not True:
        raise ValueError("official listing identity did not use strict pagination")
    complete_through = pd.to_datetime(manifest.get("complete_through"), errors="coerce")
    if pd.isna(complete_through) or complete_through.normalize() < through:
        raise ValueError("official listing identity is stale for requested cutoff")
    for field in (
        "failed_window_count", "malformed_announcement_count",
        "parse_failure_count", "listing_date_conflict_count",
    ):
        if manifest.get(field) != 0:
            raise ValueError(f"official listing identity has unresolved {field}")
    for field in (
        "missing_official_codes", "official_codes_missing_target",
        "unresolved_duplicate_identity_codes", "unresolved_listing_date_resolution_codes",
    ):
        if not isinstance(manifest.get(field), list) or manifest[field]:
            raise ValueError(f"official listing identity has unresolved {field}")
    actual_hash = _sha256(identity_path)
    if manifest.get("csv_sha256") != actual_hash:
        raise ValueError("official listing identity CSV hash mismatch")

    rows = pd.read_csv(identity_path, dtype=str, keep_default_na=False)
    missing = IDENTITY_COLUMNS - set(rows.columns)
    if missing:
        raise ValueError(f"official listing identity missing columns: {sorted(missing)}")
    rows = rows.copy()
    rows["bond_code"] = rows["bond_code"].map(_code)
    if rows["bond_code"].eq("").any() or rows["bond_code"].duplicated().any():
        raise ValueError("official listing identity has invalid or duplicate bond codes")
    if not rows["exchange"].isin({"SSE", "SZSE"}).all():
        raise ValueError("official listing identity has unsupported exchange")
    if not rows["verification_state"].str.startswith("VERIFIED_").all():
        raise ValueError("official listing identity contains unverified rows")
    if rows[["announcement_id", "official_url", "pdf_sha256"]].eq("").any().any():
        raise ValueError("official listing identity has incomplete source identity")
    if not rows["pdf_sha256"].str.fullmatch(r"[0-9a-f]{64}").all():
        raise ValueError("official listing identity has invalid PDF hash")
    rows["announcement_date"] = _as_date(rows["announcement_date"], "announcement_date")
    rows["listing_date"] = _as_date(rows["parsed_list_date"], "parsed_list_date")
    # A later official factbook can establish historical listing identity, but
    # it cannot establish what was knowable on the listing date.  Point-in-time
    # causality is therefore enforced on the separately supplied issuance row
    # below, rather than incorrectly rejecting the independent universe.
    identity_hash = _identity_set_sha256(rows["bond_code"])
    count = len(rows)
    for field in ("verified_row_count", "target_identity_count", "official_identity_count"):
        if manifest.get(field) != count:
            raise ValueError(f"official listing identity count mismatch: {field}")
    if manifest.get("identity_set_sha256") != identity_hash:
        raise ValueError("official listing identity set hash mismatch")
    return rows.sort_values("bond_code").reset_index(drop=True), {
        "csv_sha256": actual_hash,
        "manifest_sha256": _sha256(manifest_path),
        "identity_set_sha256": identity_hash,
        "row_count": int(count),
        "complete_through": complete_through.date().isoformat(),
    }


def _normalise_amount(amount: object, unit: object) -> float:
    try:
        numeric = float(str(amount).replace(",", "").strip())
    except (TypeError, ValueError):
        raise ValueError("reported amount is invalid") from None
    if not math.isfinite(numeric) or numeric <= 0:
        raise ValueError("reported amount must be finite and positive")
    multipliers = {
        "CNY": 1.0,
        "YUAN": 1.0,
        "TEN_THOUSAND_CNY": 10_000.0,
        "HUNDRED_MILLION_CNY": 100_000_000.0,
    }
    multiplier = multipliers.get(str(unit).strip())
    if multiplier is None:
        raise ValueError("reported amount unit is unsupported")
    result = numeric * multiplier
    if (
        not math.isfinite(result)
        or result < MIN_PLAUSIBLE_ISSUE_AMOUNT_CNY
        or result > MAX_PLAUSIBLE_ISSUE_AMOUNT_CNY
    ):
        raise ValueError("normalised issue amount is outside plausible bounds")
    return result


def _gap(identity: pd.Series, reason: str, detail: str) -> dict[str, str]:
    return {
        "bond_code": str(identity["bond_code"]),
        "bond_name": str(identity["bond_name"]),
        "exchange": str(identity["exchange"]),
        "listing_date": pd.Timestamp(identity["listing_date"]).date().isoformat(),
        "identity_announcement_id": str(identity["announcement_id"]),
        "identity_pdf_sha256": str(identity["pdf_sha256"]),
        "gap_reason": reason,
        "detail": detail,
    }


def _validate_issuance_evidence(
    identity: pd.DataFrame,
    issuance_evidence: pd.DataFrame | None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return accepted size evidence and every per-bond blocking gap.

    A supply amount must be tied to the exact official listing-document version.
    This is stricter than merely finding a number in a different announcement;
    a future version-chain table can relax the relation only with explicit,
    testable supersession links.
    """
    if issuance_evidence is None:
        gaps = [_gap(row, "MISSING_OFFICIAL_ISSUE_SIZE_SOURCE", "No dedicated official issuance-size evidence table was supplied.") for _, row in identity.iterrows()]
        return pd.DataFrame(columns=["bond_code", "initial_issue_amount_cny", "known_at"]), pd.DataFrame(gaps, columns=GAP_COLUMNS)
    missing = ISSUANCE_COLUMNS - set(issuance_evidence.columns)
    if missing:
        raise ValueError(f"issuance evidence missing columns: {sorted(missing)}")
    evidence = issuance_evidence.copy().fillna("")
    evidence["bond_code"] = evidence["bond_code"].map(_code)
    evidence["known_at"] = pd.to_datetime(evidence["known_at"], errors="coerce").dt.normalize()
    if evidence["bond_code"].eq("").any() or evidence["known_at"].isna().any():
        raise ValueError("issuance evidence has invalid bond code or known_at")
    if evidence[["announcement_id", "official_url", "pdf_sha256"]].eq("").any().any():
        raise ValueError("issuance evidence has incomplete official identity")
    if not evidence["pdf_sha256"].str.fullmatch(r"[0-9a-f]{64}").all():
        raise ValueError("issuance evidence has invalid PDF hash")

    identity_codes = set(identity["bond_code"].astype(str))
    extra_codes = sorted(set(evidence["bond_code"].astype(str)) - identity_codes)
    if extra_codes:
        raise ValueError(
            "issuance evidence contains bonds outside official identity: "
            f"{extra_codes[:10]}"
        )

    accepted: list[dict[str, object]] = []
    gaps: list[dict[str, str]] = []
    by_code = {code: group.copy() for code, group in evidence.groupby("bond_code", sort=False)}
    for _, item in identity.iterrows():
        rows = by_code.get(str(item["bond_code"]))
        if rows is None:
            gaps.append(_gap(item, "MISSING_OFFICIAL_ISSUE_SIZE_SOURCE", "No official issuance-size row for this bond."))
            continue
        exact = rows.loc[
            rows["announcement_id"].eq(item["announcement_id"])
            & rows["official_url"].eq(item["official_url"])
            & rows["pdf_sha256"].eq(item["pdf_sha256"])
        ].copy()
        if len(exact) != len(rows):
            gaps.append(_gap(
                item,
                "ISSUE_SIZE_SOURCE_IDENTITY_CONFLICT",
                "At least one row for this bond is not bound to the exact "
                "listing announcement id, URL, and PDF hash.",
            ))
            continue
        if exact.empty:
            gaps.append(_gap(item, "ISSUE_SIZE_NOT_BOUND_TO_LISTING_EVIDENCE", "No issuance-size row matches the listing announcement id, URL, and PDF hash."))
            continue
        parsed: list[tuple[float, pd.Timestamp]] = []
        invalid_reason = ""
        for _, row in exact.iterrows():
            if row["known_at"] > item["listing_date"]:
                invalid_reason = "ISSUE_SIZE_KNOWN_AFTER_LISTING"
                continue
            try:
                parsed.append((_normalise_amount(row["reported_amount"], row["reported_unit"]), row["known_at"]))
            except ValueError as exc:
                invalid_reason = f"INVALID_ISSUE_SIZE_{str(exc).upper().replace(' ', '_')}"
        unique = {(round(amount, 8), known_at) for amount, known_at in parsed}
        if invalid_reason or not unique:
            gaps.append(_gap(item, invalid_reason or "INVALID_ISSUE_SIZE_EVIDENCE", "Official issue amount or unit cannot be normalised safely."))
            continue
        if len(unique) != 1:
            gaps.append(_gap(item, "CONFLICTING_ISSUANCE_EVIDENCE", "Exact official source identity has conflicting amount or known_at values."))
            continue
        amount, known_at = next(iter(unique))
        accepted.append({
            "bond_code": item["bond_code"],
            "initial_issue_amount_cny": float(amount),
            "known_at": known_at.date().isoformat(),
            "listing_date": item["listing_date"].date().isoformat(),
            "source_announcement_id": item["announcement_id"],
            "source_pdf_sha256": item["pdf_sha256"],
        })
    return pd.DataFrame(accepted), pd.DataFrame(gaps, columns=GAP_COLUMNS)


def _phase_coverage(identity: pd.DataFrame, accepted: pd.DataFrame) -> dict[str, dict[str, object]]:
    accepted_codes = set(accepted.get("bond_code", pd.Series(dtype=str)).astype(str))
    result: dict[str, dict[str, object]] = {}
    for name, start, end in PHASES:
        mask = identity["listing_date"].ge(start)
        if end is not None:
            mask &= identity["listing_date"].le(end)
        stage = identity.loc[mask]
        total = int(len(stage))
        covered = int(stage["bond_code"].isin(accepted_codes).sum())
        coverage = covered / total if total else 0.0
        result[name] = {
            "identity_bonds": total,
            "issue_size_bonds": covered,
            "issue_size_coverage": coverage,
            "minimum_required_coverage": MIN_STAGE_ISSUE_SIZE_COVERAGE,
            "gate_pass": bool(total > 0 and coverage >= MIN_STAGE_ISSUE_SIZE_COVERAGE),
        }
    return result


def audit_primary_issuance_supply(
    *,
    identity_path: Path = OFFICIAL_IDENTITY_PATH,
    identity_manifest_path: Path = OFFICIAL_IDENTITY_MANIFEST_PATH,
    issuance_evidence: pd.DataFrame | None = None,
    through: str | pd.Timestamp | None = None,
) -> dict[str, object]:
    """Audit only input availability for the frozen five-trading-day idea.

    The function has no file writes and never accesses market returns.  Its
    returned frames are deliberately diagnostic-only and may be persisted by a
    future, separately reviewed production publisher.
    """
    manifest = json.loads(Path(identity_manifest_path).read_text(encoding="utf-8"))
    cutoff = pd.Timestamp(through or manifest.get("complete_through")).normalize()
    identity, fingerprint = _load_identity(
        Path(identity_path), Path(identity_manifest_path), through=cutoff
    )
    accepted, gaps = _validate_issuance_evidence(identity, issuance_evidence)
    phases = _phase_coverage(identity, accepted)
    semantic_checks = {
        "official_identity_contract": True,
        "issuance_evidence_complete": bool(gaps.empty),
        "all_stages_above_minimum_coverage": all(
            stage["gate_pass"] for stage in phases.values()
        ),
        # The frozen denominator needs a complete point-in-time live/dead
        # chain. Listing identity alone cannot prove that a bond remained live.
        "live_universe_membership_complete": False,
        "returns_not_read": True,
        "ic_not_run": True,
        "backtest_not_run": True,
    }
    data_gate_pass = bool(all(semantic_checks.values()))
    return {
        "audit_version": AUDIT_VERSION,
        "data_status": "DATA_READY_PENDING_IC" if data_gate_pass else "BLOCKED_DATA_GATE",
        "data_gate_pass": data_gate_pass,
        "research_status": "RETURN_NOT_READ / IC_NOT_RUN / ACCOUNT_NOT_RUN",
        "formula": "announced_supply_5d / live_initial_size",
        "cutoff": cutoff.date().isoformat(),
        "identity_fingerprint": fingerprint,
        "phase_coverage": phases,
        "issue_size_evidence_count": int(len(accepted)),
        "gap_count": int(len(gaps)),
        "lifecycle_gap_reason": "MISSING_OFFICIAL_POINT_IN_TIME_LIFECYCLE",
        "gap_reason_counts": {
            str(reason): int(count)
            for reason, count in gaps["gap_reason"].value_counts().items()
        } if not gaps.empty else {},
        "checks": semantic_checks,
        "accepted_issuance_evidence": accepted,
        "gaps": gaps,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit CB primary issuance supply inputs only")
    parser.add_argument("--identity", type=Path, default=OFFICIAL_IDENTITY_PATH)
    parser.add_argument("--identity-manifest", type=Path, default=OFFICIAL_IDENTITY_MANIFEST_PATH)
    parser.add_argument("--through", default=None)
    args = parser.parse_args()
    result = audit_primary_issuance_supply(
        identity_path=args.identity,
        identity_manifest_path=args.identity_manifest,
        through=args.through,
    )
    printable = {key: value for key, value in result.items() if key not in {"accepted_issuance_evidence", "gaps"}}
    print(json.dumps(printable, ensure_ascii=False, indent=2, default=str))
    if not result["data_gate_pass"]:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
