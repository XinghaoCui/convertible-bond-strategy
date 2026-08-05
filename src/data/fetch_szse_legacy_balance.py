"""Archive and normalize the SZSE legacy daily convertible-bond directory."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Mapping

import pandas as pd

from src.config import DATA_DIR, ensure_dirs
from src.data.fetch_balance_history import _atomic_csv, _atomic_json
from src.data.file_lock import exclusive_artifact_lock

BALANCE_DIR = DATA_DIR / "balance_history"
RAW_DIR = BALANCE_DIR / "szse_legacy_raw"
MANIFEST_PATH = BALANCE_DIR / "szse_legacy_manifest.csv"
NORMALIZED_PATH = BALANCE_DIR / "szse_legacy_balance_daily.csv"
EXCLUSIONS_PATH = BALANCE_DIR / "szse_legacy_balance_exclusions.csv"
AUDIT_PATH = BALANCE_DIR / "szse_legacy_balance_audit.json"
BENCHMARK_PATH = DATA_DIR / "benchmark_cbond_index.csv"

SOURCE_URL = "https://www.szse.cn/api/report/ShowReport/data"
SOURCE_CATALOG = "1277_detail"
SOURCE_VERSION = "szse_legacy_1277_detail_v1"
AUDIT_VERSION = "szse_legacy_balance_audit_v2"
AVAILABILITY_RULE = "NEXT_TRADING_DAY_AFTER_QUERY_DATE"
DEFAULT_START_DATE = "2018-01-02"
DEFAULT_END_DATE = "2022-12-30"

MANIFEST_COLUMNS = [
    "query_date", "fetched_at", "row_count", "sha256", "raw_path",
    "status", "error",
]
NORMALIZED_COLUMNS = [
    "source", "source_version", "query_date", "balance_effective_through",
    "available_date", "availability_rule", "bond_code", "bond_name",
    "stock_code", "list_date", "issue_face_100",
    "outstanding_face_100", "issue_size_yuan",
    "outstanding_balance_yuan", "outstanding_ratio_pct",
    "conversion_start_date", "conversion_end_date", "conversion_price",
    "price_effective_date", "source_file_sha256",
]


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def trading_dates(
    *,
    start: str,
    end: str,
    benchmark_path: Path = BENCHMARK_PATH,
) -> list[str]:
    """Use the local benchmark as a stable exchange-trading calendar."""
    frame = pd.read_csv(benchmark_path, usecols=["date"])
    dates = pd.to_datetime(frame["date"], errors="coerce").dropna()
    dates = dates.loc[
        dates.ge(pd.Timestamp(start)) & dates.le(pd.Timestamp(end))
    ]
    return dates.drop_duplicates().sort_values().dt.strftime(
        "%Y-%m-%d"
    ).tolist()


def _require_calendar_bounds(
    *,
    start: str,
    end: str,
    benchmark_path: Path,
) -> None:
    frame = pd.read_csv(benchmark_path, usecols=["date"])
    dates = pd.to_datetime(frame["date"], errors="coerce").dropna()
    if dates.empty:
        raise RuntimeError("benchmark trading calendar has no valid dates")
    start_stamp = pd.Timestamp(start)
    end_stamp = pd.Timestamp(end)
    if dates.min() > start_stamp or dates.max() < end_stamp:
        raise RuntimeError(
            "benchmark trading calendar does not cover the full requested "
            f"range {start} to {end}"
        )


def _canonical_payload(payload: object) -> bytes:
    return json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def _payload_rows(payload: object) -> list[dict]:
    if not isinstance(payload, list):
        raise ValueError("SZSE legacy payload is not a list")
    if not payload:
        raise ValueError("SZSE legacy payload is empty")
    first = payload[0]
    if not isinstance(first, dict):
        raise ValueError("SZSE legacy payload item is not an object")
    if "data" not in first:
        raise ValueError("SZSE legacy payload has no data field")
    rows = first.get("data")
    if not isinstance(rows, list) or any(
        not isinstance(row, dict) for row in rows
    ):
        raise ValueError("SZSE legacy payload data is not a row list")
    if not rows:
        raise ValueError("SZSE legacy payload data is empty")
    metadata = first.get("metadata", {})
    if isinstance(metadata, dict):
        catalog = str(metadata.get("catalogid", "") or "")
        if catalog and catalog != SOURCE_CATALOG:
            raise ValueError(f"unexpected SZSE catalog: {catalog}")
        record_count = metadata.get("recordcount")
        if record_count not in ("", None):
            if int(record_count) != len(rows):
                raise ValueError(
                    "SZSE metadata recordcount does not match data rows"
                )
    return rows


def _read_manifest(path: Path) -> pd.DataFrame:
    if Path(path).exists():
        manifest = pd.read_csv(path, dtype=str).fillna("")
    else:
        manifest = pd.DataFrame(columns=MANIFEST_COLUMNS)
    for column in MANIFEST_COLUMNS:
        if column not in manifest.columns:
            manifest[column] = ""
    manifest = manifest[MANIFEST_COLUMNS]
    if manifest.empty:
        return manifest
    return (
        manifest.drop_duplicates("query_date", keep="last")
        .sort_values("query_date")
        .reset_index(drop=True)
    )


def _verified_snapshot(
    record: Mapping[str, object],
) -> tuple[object, str, int]:
    """Load an archived response and re-prove every manifest assertion."""
    query_date = str(record.get("query_date", "") or "").strip()
    raw_path = str(record.get("raw_path", "") or "").strip()
    if not raw_path:
        raise ValueError("manifest raw_path is missing")
    path = Path(raw_path)
    if not path.is_file():
        raise FileNotFoundError(f"archived snapshot does not exist: {path}")
    try:
        envelope = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"archived snapshot is not valid JSON: {exc}") from exc
    if not isinstance(envelope, dict):
        raise ValueError("archived snapshot envelope is not an object")
    archived_date = str(envelope.get("query_date", "") or "").strip()
    if not archived_date or archived_date != query_date:
        raise ValueError(
            "archived snapshot query_date does not match manifest"
        )
    if "response" not in envelope:
        raise ValueError("archived snapshot has no response field")
    payload = envelope["response"]
    rows = _payload_rows(payload)
    digest = hashlib.sha256(_canonical_payload(payload)).hexdigest()
    expected_digest = str(record.get("sha256", "") or "").strip()
    if not expected_digest:
        raise ValueError("manifest sha256 is missing")
    if digest != expected_digest:
        raise ValueError("archived snapshot content hash mismatch")
    row_count_text = str(record.get("row_count", "") or "").strip()
    if not row_count_text:
        raise ValueError("manifest row_count is missing")
    try:
        row_count = int(row_count_text)
    except ValueError as exc:
        raise ValueError("manifest row_count is not an integer") from exc
    if row_count <= 0 or row_count != len(rows):
        raise ValueError("manifest row_count does not match archived rows")
    return payload, digest, row_count


def _number(value: object) -> float | None:
    text = str(value or "").replace(",", "").strip()
    if text in {"", "-", "--"}:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _date(value: object) -> str:
    stamp = pd.to_datetime(value, errors="coerce")
    return "" if pd.isna(stamp) else stamp.date().isoformat()


def normalize_payload(
    payload: object,
    *,
    query_date: str,
    previous_trading_date: str,
    next_trading_date: str,
    source_sha256: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Normalize one daily cross-section and isolate ambiguous duplicates."""
    rows: list[dict] = []
    for raw in _payload_rows(payload):
        issue_face = _number(raw.get("fxl"))
        outstanding_face = _number(raw.get("kzsl"))
        rows.append({
            "source": "SZSE",
            "source_version": SOURCE_VERSION,
            "query_date": query_date,
            "balance_effective_through": previous_trading_date,
            "available_date": next_trading_date,
            "availability_rule": AVAILABILITY_RULE,
            "bond_code": str(raw.get("kzdm", "") or "").strip().zfill(6),
            "bond_name": str(raw.get("kzjc", "") or "").strip(),
            "stock_code": str(raw.get("kzzqdm", "") or "").strip().zfill(6),
            "list_date": _date(raw.get("ssrq")),
            "issue_face_100": issue_face,
            "outstanding_face_100": outstanding_face,
            "issue_size_yuan": (
                issue_face * 100.0 if issue_face is not None else pd.NA
            ),
            "outstanding_balance_yuan": (
                outstanding_face * 100.0
                if outstanding_face is not None else pd.NA
            ),
            "outstanding_ratio_pct": _number(raw.get("kzbl")),
            "conversion_start_date": _date(raw.get("kzqsrq")),
            "conversion_end_date": _date(raw.get("kzzzrq")),
            "conversion_price": _number(raw.get("kzjg")),
            "price_effective_date": _date(raw.get("jgsxrq")),
            "source_file_sha256": source_sha256,
        })
    frame = pd.DataFrame(rows, columns=NORMALIZED_COLUMNS)
    if frame.empty:
        return frame, pd.DataFrame(
            columns=NORMALIZED_COLUMNS + ["exclusion_reason"]
        )

    frame["_valid_bond"] = frame["bond_code"].str.fullmatch(
        r"(?:123|124|127|128)\d{3}",
        na=False,
    )
    frame["_valid_stock"] = frame["stock_code"].str.fullmatch(
        r"(?:000|001|002|003|300|301)\d{3}",
        na=False,
    ) & frame["stock_code"].ne("000000")
    exclusions: list[pd.DataFrame] = []

    invalid = ~frame["_valid_bond"]
    if invalid.any():
        rejected = frame.loc[invalid, NORMALIZED_COLUMNS].copy()
        rejected["exclusion_reason"] = "INVALID_BOND_CODE"
        exclusions.append(rejected)
    frame = frame.loc[~invalid].copy()

    keep_indices: list[int] = []
    for _, group in frame.groupby("bond_code", sort=False):
        if len(group) == 1:
            keep_indices.append(int(group.index[0]))
            continue
        valid_stock = group.loc[group["_valid_stock"]]
        if len(valid_stock) == 1:
            keep_indices.append(int(valid_stock.index[0]))
            rejected = group.drop(valid_stock.index)[NORMALIZED_COLUMNS].copy()
            rejected["exclusion_reason"] = "DUPLICATE_NON_STOCK_RECORD"
            exclusions.append(rejected)
            continue
        comparison = [
            "stock_code", "issue_face_100", "outstanding_face_100",
            "conversion_start_date", "conversion_end_date",
        ]
        if len(group[comparison].drop_duplicates()) == 1:
            keep_indices.append(int(group.index[-1]))
            rejected = group.iloc[:-1][NORMALIZED_COLUMNS].copy()
            rejected["exclusion_reason"] = "DUPLICATE_SAME_VALUE"
            exclusions.append(rejected)
            continue
        rejected = group[NORMALIZED_COLUMNS].copy()
        rejected["exclusion_reason"] = "UNRESOLVED_DUPLICATE"
        exclusions.append(rejected)

    clean = frame.loc[keep_indices, NORMALIZED_COLUMNS].copy()
    bad_amount = (
        clean["issue_face_100"].isna()
        | clean["outstanding_face_100"].isna()
        | clean["issue_face_100"].le(0)
        | clean["outstanding_face_100"].lt(0)
        | clean["outstanding_face_100"].gt(
            clean["issue_face_100"] + 1.0
        )
    )
    if bad_amount.any():
        rejected = clean.loc[bad_amount].copy()
        rejected["exclusion_reason"] = "INVALID_BALANCE_AMOUNT"
        exclusions.append(rejected)
        clean = clean.loc[~bad_amount].copy()

    excluded = (
        pd.concat(exclusions, ignore_index=True)
        if exclusions
        else pd.DataFrame(
            columns=NORMALIZED_COLUMNS + ["exclusion_reason"]
        )
    )
    return (
        clean.sort_values("bond_code").reset_index(drop=True),
        excluded.reset_index(drop=True),
    )


def _request_date(query_date: str, *, sleep_sec: float) -> object:
    import requests

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 Chrome/124 Safari/537.36"
        ),
        "Referer": "https://www.szse.cn/",
    }
    params = {
        "SHOWTYPE": "JSON",
        "CATALOGID": SOURCE_CATALOG,
        "TABKEY": "tab1",
        "date": query_date,
    }
    last_error: Exception | None = None
    for attempt in range(4):
        try:
            response = requests.get(
                SOURCE_URL,
                params=params,
                headers=headers,
                timeout=30,
            )
            response.raise_for_status()
            payload = response.json()
            _payload_rows(payload)
            if sleep_sec:
                time.sleep(sleep_sec)
            return payload
        except Exception as exc:  # noqa: BLE001 - bounded network retry
            last_error = exc
            time.sleep(1.0 + 2.0 * attempt)
    assert last_error is not None
    raise last_error


def fetch_history(
    *,
    start: str = DEFAULT_START_DATE,
    end: str = DEFAULT_END_DATE,
    workers: int = 4,
    sleep_sec: float = 0.15,
    raw_dir: Path = RAW_DIR,
    manifest_path: Path = MANIFEST_PATH,
    benchmark_path: Path = BENCHMARK_PATH,
) -> pd.DataFrame:
    """Fetch every official trading-date snapshot with checkpointed raw files."""
    if workers <= 0:
        raise ValueError("workers must be positive")
    _require_calendar_bounds(
        start=start,
        end=end,
        benchmark_path=benchmark_path,
    )
    calendar = trading_dates(
        start=start,
        end=end,
        benchmark_path=benchmark_path,
    )
    if not calendar:
        raise RuntimeError(
            f"no trading dates found for requested range {start} to {end}"
        )
    raw_dir = Path(raw_dir)
    raw_dir.mkdir(parents=True, exist_ok=True)
    manifest = _read_manifest(Path(manifest_path))
    complete: set[str] = set()
    invalid_cache: dict[str, str] = {}
    expected_dates = set(calendar)
    for idx, row in manifest.iterrows():
        query_date = str(row["query_date"])
        if query_date not in expected_dates or str(row["status"]) != "OK":
            continue
        try:
            _verified_snapshot(row.to_dict())
        except Exception as exc:  # noqa: BLE001 - persisted for audit
            reason = f"{type(exc).__name__}: {exc}"
            invalid_cache[query_date] = reason
            manifest.at[idx, "status"] = "INVALID_CACHE"
            manifest.at[idx, "error"] = reason
        else:
            complete.add(query_date)
    if invalid_cache:
        _atomic_csv(manifest[MANIFEST_COLUMNS], Path(manifest_path))
    pending = [date for date in calendar if date not in complete]

    def run_one(query_date: str) -> dict:
        fetched_at = dt.datetime.now(
            dt.timezone(dt.timedelta(hours=8))
        ).isoformat(timespec="seconds")
        try:
            payload = _request_date(query_date, sleep_sec=sleep_sec)
            rows = _payload_rows(payload)
            canonical = _canonical_payload(payload)
            digest = hashlib.sha256(canonical).hexdigest()
            path = raw_dir / f"{query_date}_{digest[:12]}.json"
            recovery_index = 0
            while path.exists():
                candidate_record = {
                    "query_date": query_date,
                    "row_count": str(len(rows)),
                    "sha256": digest,
                    "raw_path": str(path),
                }
                try:
                    _verified_snapshot(candidate_record)
                except Exception:  # noqa: BLE001 - preserve corrupt archive
                    recovery_index += 1
                    path = raw_dir / (
                        f"{query_date}_{digest[:12]}"
                        f"_recovered{recovery_index}.json"
                    )
                else:
                    break
            if not path.exists():
                _atomic_json(
                    {
                        "source": "SZSE",
                        "source_version": SOURCE_VERSION,
                        "query_date": query_date,
                        "fetched_at": fetched_at,
                        "response": payload,
                    },
                    path,
                )
            _verified_snapshot({
                "query_date": query_date,
                "row_count": str(len(rows)),
                "sha256": digest,
                "raw_path": str(path),
            })
            return {
                "query_date": query_date,
                "fetched_at": fetched_at,
                "row_count": len(rows),
                "sha256": digest,
                "raw_path": str(path),
                "status": "OK",
                "error": (
                    "RECOVERED_INVALID_CACHE: "
                    + invalid_cache[query_date]
                    if query_date in invalid_cache
                    else ""
                ),
            }
        except Exception as exc:  # noqa: BLE001 - retained in manifest
            invalid_reason = invalid_cache.get(query_date)
            error = f"{type(exc).__name__}: {exc}"
            if invalid_reason:
                error = (
                    f"INVALID_CACHE: {invalid_reason}; "
                    f"REFETCH_FAILED: {error}"
                )
            return {
                "query_date": query_date,
                "fetched_at": fetched_at,
                "row_count": "",
                "sha256": "",
                "raw_path": "",
                "status": "FAILED",
                "error": error,
            }

    updates: list[dict] = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(run_one, date): date for date in pending}
        for future in as_completed(futures):
            updates.append(future.result())
            if len(updates) % 20 == 0:
                combined = pd.concat(
                    [manifest, pd.DataFrame(updates)],
                    ignore_index=True,
                )
                combined = combined.drop_duplicates(
                    "query_date",
                    keep="last",
                ).sort_values("query_date")
                _atomic_csv(combined[MANIFEST_COLUMNS], Path(manifest_path))
    if updates:
        manifest = pd.concat(
            [manifest, pd.DataFrame(updates)],
            ignore_index=True,
        )
        manifest = manifest.drop_duplicates(
            "query_date",
            keep="last",
        ).sort_values("query_date")
        _atomic_csv(manifest[MANIFEST_COLUMNS], Path(manifest_path))
    recorded_dates = set(manifest["query_date"].astype(str))
    missing_manifest_dates = [
        date for date in calendar if date not in recorded_dates
    ]
    if missing_manifest_dates:
        raise RuntimeError(
            "fetch completed without auditable manifest rows for: "
            + ", ".join(missing_manifest_dates)
        )
    return manifest[MANIFEST_COLUMNS].reset_index(drop=True)


def build_normalized(
    *,
    manifest_path: Path = MANIFEST_PATH,
    normalized_path: Path = NORMALIZED_PATH,
    exclusions_path: Path = EXCLUSIONS_PATH,
    audit_path: Path = AUDIT_PATH,
    benchmark_path: Path = BENCHMARK_PATH,
    expected_start: str = DEFAULT_START_DATE,
    expected_end: str = DEFAULT_END_DATE,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Normalize archived snapshots and run structural/chronology checks."""
    manifest = _read_manifest(Path(manifest_path))
    if manifest.empty:
        raise RuntimeError("no completed SZSE legacy snapshots")
    _require_calendar_bounds(
        start=expected_start,
        end=expected_end,
        benchmark_path=benchmark_path,
    )
    expected_calendar = trading_dates(
        start=expected_start,
        end=expected_end,
        benchmark_path=benchmark_path,
    )
    if not expected_calendar:
        raise RuntimeError(
            "expected trading calendar is empty; coverage ratio is undefined"
        )
    start_buffer = (
        pd.Timestamp(expected_calendar[0]) - pd.Timedelta(days=10)
    ).date().isoformat()
    end_buffer = (
        pd.Timestamp(expected_calendar[-1]) + pd.Timedelta(days=10)
    ).date().isoformat()
    calendar = trading_dates(
        start=start_buffer,
        end=end_buffer,
        benchmark_path=benchmark_path,
    )
    position = {date: idx for idx, date in enumerate(calendar)}
    records = {
        str(row["query_date"]): row.to_dict()
        for _, row in manifest.iterrows()
    }
    frames: list[pd.DataFrame] = []
    excluded_frames: list[pd.DataFrame] = []
    covered_dates: set[str] = set()
    snapshot_failures: list[dict[str, str]] = []
    for query_date in expected_calendar:
        record = records.get(query_date)
        if record is None:
            snapshot_failures.append({
                "query_date": query_date,
                "reason": "MISSING_MANIFEST_ENTRY",
            })
            continue
        status = str(record.get("status", "") or "").strip()
        if status != "OK":
            detail = str(record.get("error", "") or "").strip()
            snapshot_failures.append({
                "query_date": query_date,
                "reason": (
                    f"MANIFEST_STATUS_{status or 'MISSING'}"
                    + (f": {detail}" if detail else "")
                ),
            })
            continue
        try:
            payload, digest, _ = _verified_snapshot(record)
        except Exception as exc:  # noqa: BLE001 - recorded in audit
            snapshot_failures.append({
                "query_date": query_date,
                "reason": f"CACHE_VALIDATION_FAILED: {type(exc).__name__}: {exc}",
            })
            continue
        idx = position.get(query_date)
        if idx is None or idx == 0 or idx + 1 >= len(calendar):
            snapshot_failures.append({
                "query_date": query_date,
                "reason": "MISSING_PREVIOUS_OR_NEXT_TRADING_DAY_CONTEXT",
            })
            continue
        try:
            clean, excluded = normalize_payload(
                payload,
                query_date=query_date,
                previous_trading_date=calendar[idx - 1],
                next_trading_date=calendar[idx + 1],
                source_sha256=digest,
            )
        except Exception as exc:  # noqa: BLE001 - recorded in audit
            snapshot_failures.append({
                "query_date": query_date,
                "reason": f"NORMALIZATION_FAILED: {type(exc).__name__}: {exc}",
            })
            continue
        if not excluded.empty:
            excluded_frames.append(excluded)
        if clean.empty:
            snapshot_failures.append({
                "query_date": query_date,
                "reason": "NO_USABLE_NORMALIZED_ROWS",
            })
            continue
        frames.append(clean)
        covered_dates.add(query_date)
    normalized = (
        pd.concat(frames, ignore_index=True)
        if frames
        else pd.DataFrame(columns=NORMALIZED_COLUMNS)
    )
    exclusions = (
        pd.concat(excluded_frames, ignore_index=True)
        if excluded_frames
        else pd.DataFrame(
            columns=NORMALIZED_COLUMNS + ["exclusion_reason"]
        )
    )
    normalized = normalized.sort_values(
        ["query_date", "bond_code"]
    ).reset_index(drop=True)
    ratio_expected = (
        normalized["outstanding_face_100"]
        / normalized["issue_face_100"]
        * 100.0
    )
    ratio_error = (
        ratio_expected - normalized["outstanding_ratio_pct"]
    ).abs()
    missing_ratio = normalized["outstanding_ratio_pct"].isna()
    ordered = normalized.sort_values(["bond_code", "query_date"]).copy()
    ordered["previous_balance"] = ordered.groupby(
        "bond_code",
        sort=False,
    )["outstanding_balance_yuan"].shift()
    ordered["balance_increase"] = (
        ordered["outstanding_balance_yuan"]
        - ordered["previous_balance"]
    )
    material_increase = (
        ordered["balance_increase"].gt(100.0)
        & ordered["balance_increase"].gt(
            ordered["previous_balance"].abs() * 0.001
        )
    )
    duplicate_code_date = normalized.duplicated(
        ["query_date", "bond_code"],
        keep=False,
    )
    missing_dates = [
        date for date in expected_calendar if date not in covered_dates
    ]
    coverage_ratio = len(covered_dates) / len(expected_calendar)
    audit = {
        "generated_at": pd.Timestamp.now(tz="Asia/Shanghai").isoformat(),
        "audit_version": AUDIT_VERSION,
        "source_version": SOURCE_VERSION,
        "expected_start_date": expected_start,
        "expected_end_date": expected_end,
        "snapshot_count": int(len(covered_dates)),
        "expected_snapshot_count": int(len(expected_calendar)),
        "snapshot_coverage_ratio": float(coverage_ratio),
        "missing_snapshot_count": int(len(missing_dates)),
        "missing_snapshot_dates": missing_dates,
        "snapshot_failure_count": int(len(snapshot_failures)),
        "snapshot_failures": snapshot_failures,
        "row_count": int(len(normalized)),
        "unique_bonds": int(normalized["bond_code"].nunique()),
        "start_date": (
            str(normalized["query_date"].min())
            if not normalized.empty else ""
        ),
        "end_date": (
            str(normalized["query_date"].max())
            if not normalized.empty else ""
        ),
        "excluded_rows": int(len(exclusions)),
        "duplicate_code_date_rows": int(duplicate_code_date.sum()),
        "missing_outstanding_ratio_rows": int(missing_ratio.sum()),
        "ratio_error_over_0_02pp_rows": int(ratio_error.gt(0.02).sum()),
        "material_balance_increase_rows": int(material_increase.sum()),
        "checks": {
            "snapshot_coverage_ratio_available": bool(
                pd.notna(coverage_ratio)
            ),
            "complete_snapshot_coverage": (
                len(missing_dates) == 0
                and len(covered_dates) == len(expected_calendar)
            ),
            "all_expected_snapshots_usable": len(snapshot_failures) == 0,
            "no_duplicate_code_date": int(duplicate_code_date.sum()) == 0,
            "no_missing_outstanding_ratio": int(
                missing_ratio.sum()
            ) == 0,
            "no_ratio_error_over_0_02pp": int(
                ratio_error.gt(0.02).sum()
            ) == 0,
            "no_material_balance_increase": int(
                material_increase.sum()
            ) == 0,
        },
        "material_balance_increase_samples": ordered.loc[
            material_increase,
            [
                "bond_code", "query_date", "previous_balance",
                "outstanding_balance_yuan", "balance_increase",
            ],
        ].head(30).to_dict("records"),
        "input_fingerprint": {
            "manifest_sha256": _sha256_file(Path(manifest_path)),
            "benchmark_sha256": _sha256_file(Path(benchmark_path)),
        },
    }
    audit["gate_pass"] = all(audit["checks"].values())
    audit["outputs_published"] = bool(audit["gate_pass"])
    if audit["outputs_published"]:
        _atomic_csv(normalized, Path(normalized_path))
        _atomic_csv(exclusions, Path(exclusions_path))
        audit["output_fingerprint"] = {
            "normalized_sha256": _sha256_file(Path(normalized_path)),
            "exclusions_sha256": _sha256_file(Path(exclusions_path)),
        }
    else:
        audit["output_fingerprint"] = {}
    _atomic_json(audit, Path(audit_path))
    return normalized, exclusions, audit


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Archive SZSE legacy daily convertible-bond balances"
    )
    parser.add_argument(
        "--stage",
        choices=("fetch", "build", "all"),
        default="all",
    )
    parser.add_argument("--start", default="2018-01-02")
    parser.add_argument("--end", default="2022-12-30")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--sleep-sec", type=float, default=0.15)
    args = parser.parse_args()
    ensure_dirs()
    with exclusive_artifact_lock(
        BALANCE_DIR / "szse_legacy_balance_pipeline"
    ):
        if args.stage in {"fetch", "all"}:
            fetch_history(
                start=args.start,
                end=args.end,
                workers=args.workers,
                sleep_sec=args.sleep_sec,
            )
        result: dict = {}
        if args.stage in {"build", "all"}:
            _, _, result = build_normalized(
                expected_start=args.start,
                expected_end=args.end,
            )
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
