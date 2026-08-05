"""Build review-only evidence for staged, holding-dependent recoveries."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import re
import tempfile
from pathlib import Path
from urllib.parse import urlparse

import numpy as np
import pandas as pd

from src.config import DATA_DIR, REPO_ROOT


SOURCE_PATH = (
    REPO_ROOT
    / "docs"
    / "factor_library"
    / "terminal_staged_recovery_sources_2026-08-02.csv"
)
OUTPUT_PATH = DATA_DIR / "redemption" / "terminal_staged_recovery.csv"
OUTPUT_JSON_PATH = OUTPUT_PATH.with_suffix(".json")
SOURCE_COLUMNS = [
    "bond_code",
    "bond_name",
    "stage_number",
    "arrangement_announcement_id",
    "arrangement_known_at",
    "arrangement_title",
    "arrangement_url",
    "arrangement_pdf_sha256",
    "completion_announcement_id",
    "completion_known_at",
    "completion_title",
    "completion_url",
    "completion_pdf_sha256",
    "payment_date",
    "allocation_basis_bonds",
    "repay_one_per_bonds",
    "minimum_repaid_bonds",
    "nominal_per_bond_cny",
    "stage_funding_cny_including_fees",
    "remaining_principal_status",
    "account_dependency",
    "rights_restriction_terms",
    "evidence_status",
    "reviewer",
    "reviewed_at",
    "review_notes",
]
OUTPUT_COLUMNS = [
    "evidence_id",
    *SOURCE_COLUMNS,
    "artifact_status",
    "policy_status",
    "terminal_complete",
    "executable_cash_per_bond",
]
EVIDENCE_STATUS = "EVIDENCE_VERIFIED_NON_EXECUTABLE"
ARTIFACT_STATUS = "REVIEW_ONLY"
POLICY_STATUS = "STAGED_PARTIAL_RECOVERY_REQUIRES_POSITION_LEDGER"
REMAINING_STATUS = "OUTSTANDING_AFTER_PARTIAL_PAYMENT"
ACCOUNT_DEPENDENCY = "ACTUAL_HOLDINGS_AND_SECURITY_ACCOUNT_STATE"
ALLOWED_HOSTS = frozenset({"static.cninfo.com.cn", "static.sse.com.cn"})
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


def _text(value: object) -> str:
    if value is None:
        return ""
    value = str(value).strip()
    return "" if value.lower() in {"", "nan", "none", "<na>"} else value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _valid_official_pdf(value: object) -> bool:
    parsed = urlparse(_text(value))
    return (
        parsed.scheme == "https"
        and parsed.hostname in ALLOWED_HOSTS
        and parsed.path.lower().endswith(".pdf")
    )


def validate_sources(sources: pd.DataFrame) -> pd.DataFrame:
    missing = set(SOURCE_COLUMNS) - set(sources.columns)
    if missing:
        raise ValueError(
            f"staged recovery source register missing columns: {sorted(missing)}"
        )
    rows = sources.reindex(columns=SOURCE_COLUMNS).fillna("").copy()
    if rows.empty:
        raise ValueError("staged recovery source register is empty")
    rows["bond_code"] = rows["bond_code"].astype(str).str.zfill(6)
    if not rows["bond_code"].str.fullmatch(r"\d{6}").all():
        raise ValueError("staged recovery source has invalid bond code")

    stage = pd.to_numeric(rows["stage_number"], errors="coerce")
    if not (stage.notna() & np.isfinite(stage) & stage.ge(1) & stage.mod(1).eq(0)).all():
        raise ValueError("staged recovery source has invalid stage number")
    rows["stage_number"] = stage.astype(int).astype(str)
    if rows.duplicated(["bond_code", "stage_number"]).any():
        raise ValueError("staged recovery source has duplicate bond stage")
    for _, group in rows.groupby("bond_code", sort=True):
        actual = sorted(group["stage_number"].astype(int).tolist())
        if actual != list(range(1, max(actual) + 1)):
            raise ValueError("staged recovery source stages are not contiguous")

    for prefix in ("arrangement", "completion"):
        if rows[f"{prefix}_announcement_id"].astype(str).str.strip().eq("").any():
            raise ValueError(f"staged recovery source lacks {prefix} announcement ID")
        if not rows[f"{prefix}_url"].map(_valid_official_pdf).all():
            raise ValueError(f"staged recovery source has non-official {prefix} PDF")
        hashes = rows[f"{prefix}_pdf_sha256"].astype(str).str.lower()
        if not hashes.map(lambda value: bool(_SHA256_RE.fullmatch(value))).all():
            raise ValueError(f"staged recovery source has invalid {prefix} PDF hash")
        rows[f"{prefix}_pdf_sha256"] = hashes

    arrangement = pd.to_datetime(rows["arrangement_known_at"], errors="coerce")
    completion = pd.to_datetime(rows["completion_known_at"], errors="coerce")
    payment = pd.to_datetime(rows["payment_date"], errors="coerce")
    reviewed = pd.to_datetime(
        rows["reviewed_at"], errors="coerce", format="mixed", utc=True
    )
    if arrangement.isna().any() or completion.isna().any() or payment.isna().any():
        raise ValueError("staged recovery source has invalid event date")
    if reviewed.isna().any():
        raise ValueError("staged recovery source has invalid review date")
    if not (arrangement.le(payment) & payment.le(completion)).all():
        raise ValueError("staged recovery source has noncausal stage chronology")

    numeric = {}
    for column in (
        "allocation_basis_bonds",
        "repay_one_per_bonds",
        "minimum_repaid_bonds",
        "nominal_per_bond_cny",
        "stage_funding_cny_including_fees",
    ):
        numeric[column] = pd.to_numeric(rows[column], errors="coerce")
        if not (
            numeric[column].notna()
            & np.isfinite(numeric[column])
            & numeric[column].gt(0)
        ).all():
            raise ValueError(f"staged recovery source has invalid {column}")
    for _, group in rows.assign(
        _basis=numeric["allocation_basis_bonds"]
    ).groupby("bond_code", sort=True):
        ordered = group.sort_values("stage_number", key=lambda x: x.astype(int))
        if not ordered["_basis"].diff().dropna().lt(0).all():
            raise ValueError("staged recovery allocation basis does not decrease")

    required_text = [
        "bond_name",
        "arrangement_title",
        "completion_title",
        "rights_restriction_terms",
        "reviewer",
        "review_notes",
    ]
    if any(rows[column].astype(str).str.strip().eq("").any() for column in required_text):
        raise ValueError("staged recovery source lacks required terms")
    if not rows["remaining_principal_status"].eq(REMAINING_STATUS).all():
        raise ValueError("staged recovery source has invalid remaining status")
    if not rows["account_dependency"].eq(ACCOUNT_DEPENDENCY).all():
        raise ValueError("staged recovery source has invalid account dependency")
    if not rows["evidence_status"].eq(EVIDENCE_STATUS).all():
        raise ValueError("staged recovery source has invalid evidence status")
    return rows


def build_staged_recovery(sources: pd.DataFrame) -> pd.DataFrame:
    rows = validate_sources(sources)
    output = rows.copy()
    output.insert(
        0,
        "evidence_id",
        [
            f"staged_recovery_{row.bond_code}_{row.stage_number}_{row.arrangement_pdf_sha256[:12]}"
            for row in rows.itertuples(index=False)
        ],
    )
    output["artifact_status"] = ARTIFACT_STATUS
    output["policy_status"] = POLICY_STATUS
    output["terminal_complete"] = False
    output["executable_cash_per_bond"] = ""
    return output.reindex(columns=OUTPUT_COLUMNS)


def validate_output(frame: pd.DataFrame) -> pd.DataFrame:
    missing = set(OUTPUT_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(f"staged recovery sidecar missing columns: {sorted(missing)}")
    rows = frame.reindex(columns=OUTPUT_COLUMNS).fillna("").copy()
    validate_sources(rows.reindex(columns=SOURCE_COLUMNS))
    if rows["evidence_id"].eq("").any() or rows["evidence_id"].duplicated().any():
        raise ValueError("staged recovery sidecar has invalid evidence IDs")
    if not rows["artifact_status"].eq(ARTIFACT_STATUS).all():
        raise ValueError("staged recovery sidecar is not review-only")
    if not rows["policy_status"].eq(POLICY_STATUS).all():
        raise ValueError("staged recovery sidecar has invalid policy status")
    terminal = rows["terminal_complete"].astype(str).str.lower()
    if not terminal.isin({"false", "0"}).all():
        raise ValueError("staged recovery sidecar incorrectly marks terminal completion")
    if rows["executable_cash_per_bond"].astype(str).str.strip().ne("").any():
        raise ValueError("staged recovery sidecar contains executable cash")
    return rows


def _atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    temporary = Path(name)
    try:
        frame.to_csv(temporary, index=False, encoding="utf-8-sig")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_json(payload: dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    os.close(fd)
    temporary = Path(name)
    try:
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def run(
    *,
    source_path: Path = SOURCE_PATH,
    output_path: Path = OUTPUT_PATH,
    json_path: Path = OUTPUT_JSON_PATH,
) -> dict[str, object]:
    source_path = Path(source_path)
    sources = pd.read_csv(source_path, dtype=str, keep_default_na=False)
    output = build_staged_recovery(sources)
    _atomic_csv(output, Path(output_path))
    payload: dict[str, object] = {
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "artifact_status": ARTIFACT_STATUS,
        "policy_status": POLICY_STATUS,
        "source_path": str(source_path.resolve()),
        "source_sha256": _sha256(source_path),
        "record_count": int(len(output)),
        "bond_count": int(output["bond_code"].nunique()),
        "bond_codes": sorted(set(output["bond_code"].astype(str))),
        "output_path": str(Path(output_path).resolve()),
        "output_sha256": _sha256(Path(output_path)),
        "boundary": (
            "Verified staged-payment evidence only. Actual recovery depends on "
            "position and account state, outstanding principal remains, and this "
            "artifact cannot create a universal terminal price or cash event."
        ),
    }
    _atomic_json(payload, Path(json_path))
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=SOURCE_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    parser.add_argument("--json", type=Path, default=OUTPUT_JSON_PATH)
    args = parser.parse_args()
    print(json.dumps(run(
        source_path=args.source,
        output_path=args.output,
        json_path=args.json,
    ), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
