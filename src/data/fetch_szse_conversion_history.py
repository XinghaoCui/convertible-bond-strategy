"""Fetch and normalize SZSE's official daily convertible-bond conversion table.

The exchange report exposes daily and cumulative converted face value.  The
historical report does not expose its original publication timestamp, so the
normalized data deliberately uses a conservative next-trading-day availability
rule.  Raw XLSX bytes, their SHA-256 digest, and fetch metadata are retained for
audit and reproducibility.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import io
import json
from pathlib import Path

import pandas as pd

from src.config import DATA_DIR, ensure_dirs

BALANCE_DIR = DATA_DIR / "balance_history"
RAW_DIR = BALANCE_DIR / "raw"
NORMALIZED_PATH = BALANCE_DIR / "szse_conversion_daily.csv"
METADATA_PATH = BALANCE_DIR / "szse_conversion_daily_metadata.json"

SZSE_REPORT_URL = "https://www.szse.cn/api/report/ShowReport"
SZSE_CATALOG_ID = "convertible_bond_conversion"
SOURCE_VERSION = "szse_conversion_xlsx_v1"
AVAILABILITY_RULE = "NEXT_TRADING_DAY_FROM_CONVERSION_DATE"

SOURCE_COLUMNS = {
    "证券代码": "bond_code",
    "证券简称": "bond_name",
    "转股日期": "conversion_date",
    "转股价格(元)": "conversion_price",
    "当日转股债券面额(百元)": "daily_converted_face_hundred_yuan",
    "累计转股债券面额(百元)": "cumulative_converted_face_hundred_yuan",
    "累计转股比例(%)": "cumulative_conversion_ratio_pct",
}

OUTPUT_COLUMNS = [
    "source",
    "bond_code",
    "bond_name",
    "conversion_date",
    "conversion_price",
    "daily_converted_face_yuan",
    "cumulative_converted_face_yuan",
    "cumulative_conversion_ratio",
    "availability_rule",
    "source_file_sha256",
    "fetched_at",
    "source_version",
]


def _numeric_text(series: pd.Series) -> pd.Series:
    return (
        series.astype("string")
        .str.replace(",", "", regex=False)
        .str.replace("，", "", regex=False)
        .str.strip()
    )


def normalize_szse_conversion_xlsx(
    payload: bytes,
    *,
    source_file_sha256: str,
    fetched_at: str,
) -> pd.DataFrame:
    """Normalize one official XLSX and fail closed on structural anomalies."""
    if not payload.startswith(b"PK"):
        raise ValueError("SZSE conversion response is not an XLSX file")
    frame = pd.read_excel(
        io.BytesIO(payload),
        dtype={"证券代码": "string"},
    )
    missing = sorted(set(SOURCE_COLUMNS).difference(frame.columns))
    if missing:
        raise ValueError(f"SZSE conversion XLSX missing columns: {missing}")

    out = frame[list(SOURCE_COLUMNS)].rename(columns=SOURCE_COLUMNS).copy()
    out["bond_code"] = (
        out["bond_code"].astype("string").str.strip().str.zfill(6)
    )
    out["bond_name"] = out["bond_name"].astype("string").str.strip()
    out["conversion_date"] = pd.to_datetime(
        out["conversion_date"],
        errors="coerce",
    )
    out["conversion_price"] = pd.to_numeric(
        _numeric_text(out["conversion_price"]),
        errors="coerce",
    )
    for column in (
        "daily_converted_face_hundred_yuan",
        "cumulative_converted_face_hundred_yuan",
        "cumulative_conversion_ratio_pct",
    ):
        out[column] = pd.to_numeric(_numeric_text(out[column]), errors="coerce")

    invalid_code = ~out["bond_code"].str.fullmatch(r"\d{6}", na=False)
    required_missing = out[
        [
            "conversion_date",
            "daily_converted_face_hundred_yuan",
            "cumulative_converted_face_hundred_yuan",
            "cumulative_conversion_ratio_pct",
        ]
    ].isna().any(axis=1)
    if invalid_code.any() or required_missing.any():
        raise ValueError(
            "SZSE conversion XLSX contains invalid identity/date/amount rows: "
            f"invalid_code={int(invalid_code.sum())}, "
            f"required_missing={int(required_missing.sum())}"
        )
    if out.duplicated(["bond_code", "conversion_date"]).any():
        count = int(out.duplicated(["bond_code", "conversion_date"]).sum())
        raise ValueError(f"SZSE conversion XLSX has {count} code-date duplicates")

    nonnegative = (
        out["daily_converted_face_hundred_yuan"].ge(0)
        & out["cumulative_converted_face_hundred_yuan"].ge(0)
        & out["cumulative_conversion_ratio_pct"].between(0, 100.01)
    )
    if not nonnegative.all():
        raise ValueError(
            "SZSE conversion XLSX contains negative amounts or invalid ratios"
        )

    out = out.sort_values(["bond_code", "conversion_date"]).reset_index(
        drop=True
    )
    cumulative_diff = out.groupby(
        "bond_code",
        sort=False,
    )["cumulative_converted_face_hundred_yuan"].diff()
    if cumulative_diff.lt(0).any():
        raise ValueError("SZSE cumulative converted face value is non-monotonic")
    comparable = cumulative_diff.notna()
    mismatch = comparable & cumulative_diff.ne(
        out["daily_converted_face_hundred_yuan"]
    )
    if mismatch.any():
        raise ValueError(
            "SZSE daily converted face value does not reconcile to cumulative "
            f"value in {int(mismatch.sum())} rows"
        )

    normalized = pd.DataFrame({
        "source": "SZSE",
        "bond_code": out["bond_code"],
        "bond_name": out["bond_name"],
        "conversion_date": out["conversion_date"].dt.date.astype(str),
        "conversion_price": out["conversion_price"],
        "daily_converted_face_yuan": (
            out["daily_converted_face_hundred_yuan"] * 100.0
        ),
        "cumulative_converted_face_yuan": (
            out["cumulative_converted_face_hundred_yuan"] * 100.0
        ),
        "cumulative_conversion_ratio": (
            out["cumulative_conversion_ratio_pct"] / 100.0
        ),
        "availability_rule": AVAILABILITY_RULE,
        "source_file_sha256": source_file_sha256,
        "fetched_at": fetched_at,
        "source_version": SOURCE_VERSION,
    })
    return normalized[OUTPUT_COLUMNS]


def _atomic_bytes(payload: bytes, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        tmp.write_bytes(payload)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        frame.to_csv(tmp, index=False, encoding="utf-8-sig")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _atomic_json(value: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        tmp.write_text(
            json.dumps(value, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def download_szse_conversion_xlsx(*, session=None) -> bytes:
    """Download the full official workbook in one auditable request."""
    if session is None:
        import requests

        session = requests.Session()
    response = session.get(
        SZSE_REPORT_URL,
        params={
            "SHOWTYPE": "XLSX",
            "CATALOGID": SZSE_CATALOG_ID,
            "TABKEY": "tab1",
        },
        headers={
            "Referer": (
                "https://www.szse.cn/market/bond/convertible/index.html"
            ),
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 Chrome/124 Safari/537.36"
            ),
        },
        timeout=90,
    )
    response.raise_for_status()
    payload = response.content
    if not payload.startswith(b"PK"):
        raise RuntimeError("SZSE conversion endpoint did not return an XLSX")
    return payload


def fetch_and_store(
    *,
    output_path: Path = NORMALIZED_PATH,
    metadata_path: Path = METADATA_PATH,
    raw_dir: Path = RAW_DIR,
    session=None,
) -> tuple[pd.DataFrame, dict]:
    """Fetch, validate, retain raw bytes, and write the normalized dataset."""
    ensure_dirs()
    fetched_at = dt.datetime.now(
        dt.timezone(dt.timedelta(hours=8))
    ).isoformat(timespec="seconds")
    payload = download_szse_conversion_xlsx(session=session)
    digest = hashlib.sha256(payload).hexdigest()
    fetch_day = fetched_at[:10]
    raw_path = Path(raw_dir) / (
        f"szse_conversion_{fetch_day}_{digest[:12]}.xlsx"
    )
    _atomic_bytes(payload, raw_path)

    normalized = normalize_szse_conversion_xlsx(
        payload,
        source_file_sha256=digest,
        fetched_at=fetched_at,
    )
    _atomic_csv(normalized, Path(output_path))

    dates = pd.to_datetime(normalized["conversion_date"], errors="coerce")
    metadata = {
        "source": "SZSE",
        "source_version": SOURCE_VERSION,
        "catalog_id": SZSE_CATALOG_ID,
        "source_url": SZSE_REPORT_URL,
        "availability_rule": AVAILABILITY_RULE,
        "fetched_at": fetched_at,
        "raw_path": str(raw_path),
        "source_file_sha256": digest,
        "row_count": int(len(normalized)),
        "unique_bond_count": int(normalized["bond_code"].nunique()),
        "min_conversion_date": dates.min().date().isoformat(),
        "max_conversion_date": dates.max().date().isoformat(),
        "duplicate_code_date_count": int(
            normalized.duplicated(["bond_code", "conversion_date"]).sum()
        ),
    }
    _atomic_json(metadata, Path(metadata_path))
    return normalized, metadata


def main() -> None:
    parser = argparse.ArgumentParser(
        description="抓取并核验深交所可转债逐日转股统计"
    )
    parser.parse_args()
    _, metadata = fetch_and_store()
    print(json.dumps(metadata, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
