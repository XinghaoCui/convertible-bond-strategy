"""Build non-executable evidence for account-dependent restructuring recoveries."""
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
    / "terminal_account_dependent_recovery_sources_2026-08-02.csv"
)
OUTPUT_PATH = (
    DATA_DIR
    / "redemption"
    / "terminal_account_dependent_recovery.csv"
)
OUTPUT_JSON_PATH = OUTPUT_PATH.with_suffix(".json")
SOURCE_COLUMNS = [
    "bond_code",
    "bond_name",
    "announcement_id",
    "known_at",
    "announcement_title",
    "announcement_url",
    "pdf_sha256",
    "aggregation_scope",
    "cash_threshold_cny",
    "small_claim_cash_per_bond",
    "small_claim_rule",
    "excess_recovery_rule",
    "stock_terms",
    "trust_terms",
    "cash_payment_date",
    "security_exit_date",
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
    "executable_cash_per_bond",
]
EVIDENCE_STATUS = "EVIDENCE_VERIFIED_NON_EXECUTABLE"
ARTIFACT_STATUS = "REVIEW_ONLY"
POLICY_STATUS = "ACCOUNT_STATE_AND_NONCASH_VALUATION_REQUIRED"
SCHEMA_VERSION = "terminal_account_dependent_recovery_v2"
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
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _valid_official_url(value: object) -> bool:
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
            "account-dependent recovery source register missing columns: "
            f"{sorted(missing)}"
        )
    rows = sources.reindex(columns=SOURCE_COLUMNS).fillna("").copy()
    rows["bond_code"] = rows["bond_code"].astype(str).str.zfill(6)
    if rows.empty:
        raise ValueError("account-dependent recovery source register is empty")
    if not rows["bond_code"].str.fullmatch(r"\d{6}").all():
        raise ValueError("account-dependent recovery source has invalid bond code")
    if rows["bond_code"].duplicated().any():
        raise ValueError("account-dependent recovery source has duplicate bond")
    if rows["announcement_id"].eq("").any():
        raise ValueError("account-dependent recovery source lacks announcement ID")
    if rows["announcement_id"].duplicated().any():
        raise ValueError("account-dependent recovery source has duplicate announcement")
    if not rows["announcement_url"].map(_valid_official_url).all():
        raise ValueError("account-dependent recovery source has non-official PDF URL")
    hashes = rows["pdf_sha256"].astype(str).str.lower()
    if not hashes.map(lambda value: bool(_SHA256_RE.fullmatch(value))).all():
        raise ValueError("account-dependent recovery source has invalid PDF hash")
    rows["pdf_sha256"] = hashes

    known = pd.to_datetime(rows["known_at"], errors="coerce")
    reviewed = pd.to_datetime(rows["reviewed_at"], errors="coerce", utc=True)
    if known.isna().any() or reviewed.isna().any():
        raise ValueError("account-dependent recovery source has invalid review date")
    for column in ("cash_payment_date", "security_exit_date"):
        values = rows[column].astype(str).str.strip()
        valid = values.eq("") | pd.to_datetime(values, errors="coerce").notna()
        if not valid.all():
            raise ValueError(
                f"account-dependent recovery source has invalid {column}"
            )

    threshold = pd.to_numeric(rows["cash_threshold_cny"], errors="coerce")
    if not (threshold.notna() & np.isfinite(threshold) & threshold.gt(0)).all():
        raise ValueError("account-dependent recovery source has invalid threshold")
    scoped_cash = pd.to_numeric(
        rows["small_claim_cash_per_bond"].replace("", np.nan),
        errors="coerce",
    )
    if not (
        scoped_cash.notna() & np.isfinite(scoped_cash) & scoped_cash.gt(0)
    ).all():
        raise ValueError(
            "account-dependent recovery source lacks verified small-tier cash"
        )

    required_text = [
        "bond_name",
        "announcement_title",
        "aggregation_scope",
        "small_claim_rule",
        "excess_recovery_rule",
        "reviewer",
        "review_notes",
    ]
    if any(rows[column].astype(str).str.strip().eq("").any() for column in required_text):
        raise ValueError("account-dependent recovery source lacks required terms")
    if not rows["aggregation_scope"].str.startswith("PER_CREDITOR").all():
        raise ValueError("account-dependent recovery must be scoped per creditor")
    if not rows["evidence_status"].eq(EVIDENCE_STATUS).all():
        raise ValueError("account-dependent recovery source has invalid evidence status")
    return rows


def build_account_dependent_recovery(sources: pd.DataFrame) -> pd.DataFrame:
    rows = validate_sources(sources)
    output = rows.copy()
    output.insert(
        0,
        "evidence_id",
        [
            f"account_recovery_{row.bond_code}_{row.announcement_id}_{row.pdf_sha256[:12]}"
            for row in rows.itertuples(index=False)
        ],
    )
    output["artifact_status"] = ARTIFACT_STATUS
    output["policy_status"] = POLICY_STATUS
    output["executable_cash_per_bond"] = ""
    return output.reindex(columns=OUTPUT_COLUMNS)


def validate_output(frame: pd.DataFrame) -> pd.DataFrame:
    missing = set(OUTPUT_COLUMNS) - set(frame.columns)
    if missing:
        raise ValueError(
            "account-dependent recovery sidecar missing columns: "
            f"{sorted(missing)}"
        )
    rows = frame.reindex(columns=OUTPUT_COLUMNS).fillna("").copy()
    validate_sources(rows.reindex(columns=SOURCE_COLUMNS))
    if rows["evidence_id"].eq("").any() or rows["evidence_id"].duplicated().any():
        raise ValueError("account-dependent recovery sidecar has invalid evidence IDs")
    if not rows["artifact_status"].eq(ARTIFACT_STATUS).all():
        raise ValueError("account-dependent recovery sidecar is not review-only")
    if not rows["policy_status"].eq(POLICY_STATUS).all():
        raise ValueError("account-dependent recovery sidecar has invalid policy status")
    if rows["executable_cash_per_bond"].astype(str).str.strip().ne("").any():
        raise ValueError("account-dependent recovery sidecar contains executable cash")
    return rows


def _atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    os.close(fd)
    temporary = Path(name)
    try:
        frame.to_csv(temporary, index=False, encoding="utf-8-sig")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_json(payload: dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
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
    output = build_account_dependent_recovery(sources)
    _atomic_csv(output, Path(output_path))
    payload: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "artifact_status": ARTIFACT_STATUS,
        "policy_status": POLICY_STATUS,
        "source_path": str(source_path.resolve()),
        "source_sha256": _sha256(source_path),
        "record_count": int(len(output)),
        "bond_codes": sorted(output["bond_code"].astype(str).tolist()),
        "output_path": str(Path(output_path).resolve()),
        "output_sha256": _sha256(Path(output_path)),
        "boundary": (
            "Verified restructuring terms only. This artifact cannot create a "
            "universal terminal price. An account-aware engine may use the "
            "small-claim cash amount only after proving that the simulated "
            "creditor's complete claim does not exceed the official threshold; "
            "otherwise execution must fail closed."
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
    payload = run(
        source_path=args.source,
        output_path=args.output,
        json_path=args.json,
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
