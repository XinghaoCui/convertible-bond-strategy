"""Fetch official-exchange evidence for unresolved terminal-data gaps.

This pipeline is deliberately review-only.  It writes an independent CSV and
JSON checkpoint, never updates corporate-action history, and never derives a
cash settlement amount or an executable exit instruction.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import functools
import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

import pandas as pd

from src.config import CB_UNIVERSE_DIR, DATA_DIR
from src.data.exchange_announcements import (
    MAX_DATE_SPAN_DAYS,
    SSE_QUERY_VERSION,
    SZSE_QUERY_VERSION,
    fetch_sse_announcements,
    fetch_szse_announcements,
)
from src.data.fetch_redemption_announcements import (
    ANNOUNCEMENT_COLUMNS,
    _normalise_code,
    _normalise_market_official,
)
from src.data.file_lock import exclusive_artifact_lock


REDEMPTION_DIR = DATA_DIR / "redemption"
MANIFEST_PATH = REDEMPTION_DIR / "terminal_evidence_gap_manifest.csv"
UNIVERSE_PATH = CB_UNIVERSE_DIR / "cb_universe_latest.csv"
OUTPUT_CSV = REDEMPTION_DIR / "terminal_gap_official_review.csv"
OUTPUT_JSON = REDEMPTION_DIR / "terminal_gap_official_review.json"

QUERY_VERSION = "terminal_gap_official_review_v1"
INTEGRITY_VERSION = 1
REQUIRED_SOURCES = ("SSE", "SZSE")
SOURCE_QUERY_VERSIONS = {
    "SSE": SSE_QUERY_VERSION,
    "SZSE": SZSE_QUERY_VERSION,
}
DEFAULT_GAP_CLASSES = (
    "NO_OFFICIAL_EVENT_MATCH",
    "IDENTITY_REVIEW_REQUIRED",
)
TARGET_HASH_COLUMNS = [
    "bond_code",
    "bond_name",
    "stock_code",
    "stock_name",
    "gap_class",
    "last_price_date",
    "target_market",
]
DEFAULT_LOOKBACK_DAYS = 366
DEFAULT_FETCH_WORKERS = 6
TERMINAL_CANDIDATE_STATUSES = {
    "OFFICIAL_REDEEM",
    "OFFICIAL_MATURITY_REDEMPTION",
    "OFFICIAL_PUT",
    "OFFICIAL_DEFAULT",
}

TITLE_COLUMNS = ("公告标题", "announcement_title", "title")
DATE_COLUMNS = ("公告时间", "announcement_date", "announcementTime")
URL_COLUMNS = ("公告链接", "announcement_url", "adjunctUrl")
CODE_COLUMNS = ("代码", "证券代码", "公司代码", "stock_code", "secCode")

OUTPUT_COLUMNS = [
    "target_bond_code",
    "target_bond_name",
    "target_stock_code",
    "target_stock_name",
    "target_gap_class",
    "target_last_price_date",
    "target_priority",
    *ANNOUNCEMENT_COLUMNS,
    "review_relevance",
    "review_status",
    "source_coverage_start",
    "source_coverage_end",
    "source_request_count",
    "source_raw_row_count",
    "source_normalised_row_count",
    "source_response_sha256",
    "input_manifest_sha256",
    "record_sha256",
]

FORBIDDEN_OUTPUT_COLUMNS = {
    "cash_per_bond",
    "cash_basis",
    "effective_date",
    "action",
    "execution_price",
    "exit_price",
}

SourceFetcher = Callable[[dt.date, dt.date, pd.DataFrame], pd.DataFrame]


def _text(value: object) -> str:
    if value is None:
        return ""
    try:
        if pd.isna(value):
            return ""
    except (TypeError, ValueError):
        pass
    return str(value).strip()


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _frame_sha256(frame: pd.DataFrame) -> str:
    canonical = frame.copy()
    canonical = canonical.reindex(columns=sorted(map(str, canonical.columns)))
    for column in canonical.columns:
        canonical[column] = canonical[column].map(_text)
    if not canonical.empty:
        canonical = canonical.sort_values(
            list(canonical.columns),
            kind="stable",
        ).reset_index(drop=True)
    payload = canonical.to_csv(index=False, lineterminator="\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _record_sha256(row: Mapping[str, object]) -> str:
    payload = {
        column: _text(row.get(column, ""))
        for column in OUTPUT_COLUMNS
        if column != "record_sha256"
    }
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        frame.to_csv(temporary, index=False, encoding="utf-8-sig")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_json(payload: Mapping[str, object], path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _normalise_date(value: dt.date | str | None, label: str) -> dt.date | None:
    if value is None:
        return None
    parsed = pd.to_datetime(value, errors="coerce")
    if pd.isna(parsed):
        raise ValueError(f"{label} is not a valid date: {value!r}")
    return parsed.date()


def _read_manifest(path: Path, gap_classes: Sequence[str]) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"terminal gap manifest does not exist: {path}")
    try:
        manifest = pd.read_csv(path, dtype=str, keep_default_na=False)
    except (OSError, pd.errors.ParserError) as exc:
        raise RuntimeError(f"cannot read terminal gap manifest: {path}") from exc

    required = {"bond_code", "gap_class", "last_price_date"}
    missing = required - set(manifest.columns)
    if missing:
        raise ValueError(f"terminal gap manifest missing columns: {sorted(missing)}")
    if manifest.columns.duplicated().any():
        raise ValueError("terminal gap manifest contains duplicate column names")

    selected_classes = tuple(dict.fromkeys(_text(item) for item in gap_classes))
    if not selected_classes or any(not item for item in selected_classes):
        raise ValueError("at least one non-empty gap class is required")
    selected = manifest[manifest["gap_class"].isin(selected_classes)].copy()
    if selected.empty:
        raise RuntimeError(
            "terminal gap manifest contains no rows for the selected gap classes"
        )

    selected["bond_code"] = selected["bond_code"].map(_normalise_code)
    invalid_codes = selected["bond_code"].eq("")
    if invalid_codes.any():
        raise ValueError("selected terminal gap rows contain invalid bond codes")
    parsed_dates = pd.to_datetime(selected["last_price_date"], errors="coerce")
    if parsed_dates.isna().any():
        bad = selected.loc[parsed_dates.isna(), "bond_code"].tolist()
        raise ValueError(f"selected terminal gap rows contain invalid dates: {bad}")
    selected["last_price_date"] = parsed_dates.dt.date.map(dt.date.isoformat)

    duplicate_codes = selected["bond_code"].duplicated(keep=False)
    if duplicate_codes.any():
        inconsistent = []
        for bond_code, group in selected.loc[duplicate_codes].groupby(
            "bond_code",
            sort=True,
        ):
            if len(group.drop_duplicates()) > 1:
                inconsistent.append(bond_code)
        if inconsistent:
            raise ValueError(
                "selected terminal gap rows contain non-identical duplicates: "
                f"{inconsistent}"
            )
        selected = selected.drop_duplicates()
    return selected.reset_index(drop=True)


def _select_bond_codes(
    manifest: pd.DataFrame,
    bond_codes: Sequence[str] | None,
) -> pd.DataFrame:
    if bond_codes is None:
        return manifest.copy()
    requested = tuple(dict.fromkeys(_normalise_code(value) for value in bond_codes))
    if not requested or any(not value for value in requested):
        raise ValueError("bond_codes must contain at least one valid six-digit code")
    available = set(manifest["bond_code"].astype(str))
    missing = sorted(set(requested) - available)
    if missing:
        raise RuntimeError(
            f"requested bonds are absent from the selected terminal gaps: {missing}"
        )
    return (
        manifest[manifest["bond_code"].isin(requested)]
        .sort_values("bond_code", kind="stable")
        .reset_index(drop=True)
    )


def _market_from_stock_code(stock_code: str) -> str:
    if stock_code.startswith(("6", "9")):
        return "SSE"
    if stock_code.startswith(("0", "2", "3")):
        return "SZSE"
    return ""


def _target_universe(manifest: pd.DataFrame, universe_path: Path) -> pd.DataFrame:
    universe_path = Path(universe_path)
    if not universe_path.exists():
        raise FileNotFoundError(f"convertible-bond universe does not exist: {universe_path}")
    try:
        universe = pd.read_csv(
            universe_path,
            dtype={"bond_code": str, "stock_code": str},
            keep_default_na=False,
        )
    except (OSError, pd.errors.ParserError) as exc:
        raise RuntimeError(f"cannot read convertible-bond universe: {universe_path}") from exc

    required = {"bond_code", "bond_name", "stock_code", "stock_name"}
    missing = required - set(universe.columns)
    if missing:
        raise ValueError(f"convertible-bond universe missing columns: {sorted(missing)}")
    if universe.columns.duplicated().any():
        raise ValueError("convertible-bond universe contains duplicate column names")

    market = universe.copy()
    market["bond_code"] = market["bond_code"].map(_normalise_code)
    market["stock_code"] = market["stock_code"].map(_normalise_code)
    market = market[market["bond_code"].ne("")].copy()

    identity_columns = ["bond_code", "bond_name", "stock_code", "stock_name"]
    identity = market[identity_columns].drop_duplicates()
    conflicting = identity.groupby("bond_code").size()
    if conflicting.gt(1).any():
        target_conflicts = sorted(
            set(conflicting[conflicting.gt(1)].index) & set(manifest["bond_code"])
        )
        if target_conflicts:
            raise ValueError(
                "target bonds have conflicting issuer identities: "
                f"{target_conflicts}"
            )
    market = market.drop_duplicates("bond_code", keep="last")

    target = manifest.merge(
        market,
        on="bond_code",
        how="left",
        validate="one_to_one",
        suffixes=("_manifest", ""),
        indicator=True,
    )
    missing_bonds = target.loc[target["_merge"].ne("both"), "bond_code"].tolist()
    if missing_bonds:
        raise RuntimeError(
            "target bonds are absent from the issuer universe: "
            f"{sorted(missing_bonds)}"
        )
    target = target.drop(columns="_merge")
    invalid_issuers = target["stock_code"].eq("")
    if invalid_issuers.any():
        raise RuntimeError(
            "target bonds lack a valid issuer stock code: "
            f"{target.loc[invalid_issuers, 'bond_code'].tolist()}"
        )
    target["target_market"] = target["stock_code"].map(_market_from_stock_code)
    unsupported = target["target_market"].eq("")
    if unsupported.any():
        pairs = target.loc[unsupported, ["bond_code", "stock_code"]].to_dict("records")
        raise RuntimeError(f"cannot map target issuers to SSE or SZSE: {pairs}")
    return target.reset_index(drop=True)


def _resolve_window(
    targets: pd.DataFrame,
    start_date: dt.date | str | None,
    end_date: dt.date | str | None,
) -> tuple[dt.date, dt.date]:
    last_dates = pd.to_datetime(targets["last_price_date"], errors="raise")
    start = _normalise_date(start_date, "start_date")
    end = _normalise_date(end_date, "end_date")
    if start is None:
        start = last_dates.min().date() - dt.timedelta(days=DEFAULT_LOOKBACK_DAYS)
    if end is None:
        # Distressed bonds can remain in restructuring or recovery for years
        # after their final exchange price.  A fixed post-price window would
        # silently omit later payment, court, or default notices.
        end = dt.date.today()
    if start > end:
        raise ValueError("start_date must not be later than end_date")
    return start, end


def _szse_query_universe(targets: pd.DataFrame) -> pd.DataFrame:
    """Adapt legacy SZSE bond prefixes for the existing issuer-scoped API."""
    query = targets.copy()
    query["target_bond_code"] = query["bond_code"]
    modern = query["bond_code"].astype(str).str.startswith(("123", "127", "128"))
    query.loc[~modern, "bond_code"] = (
        "123" + query.loc[~modern, "bond_code"].astype(str).str[-3:]
    )
    return query


def _default_source_fetchers() -> dict[str, SourceFetcher]:
    def fetch_sse(
        start_date: dt.date,
        end_date: dt.date,
        targets: pd.DataFrame,
    ) -> pd.DataFrame:
        return _fetch_in_parallel(
            fetch_sse_announcements,
            start_date,
            end_date,
            targets,
        )

    def fetch_szse(
        start_date: dt.date,
        end_date: dt.date,
        targets: pd.DataFrame,
    ) -> pd.DataFrame:
        return _fetch_in_parallel(
            fetch_szse_announcements,
            start_date,
            end_date,
            _szse_query_universe(targets),
        )

    return {"SSE": fetch_sse, "SZSE": fetch_szse}


def _fetch_in_parallel(
    fetcher: SourceFetcher,
    start_date: dt.date,
    end_date: dt.date,
    targets: pd.DataFrame,
    *,
    max_workers: int = DEFAULT_FETCH_WORKERS,
) -> pd.DataFrame:
    """Fetch independent official date chunks with bounded concurrency."""
    if start_date > end_date:
        raise ValueError("start_date must not be later than end_date")
    if max_workers <= 0:
        raise ValueError("max_workers must be positive")

    chunks: list[tuple[dt.date, dt.date]] = []
    cursor = start_date
    while cursor <= end_date:
        chunk_end = min(
            cursor + dt.timedelta(days=MAX_DATE_SPAN_DAYS),
            end_date,
        )
        chunks.append((cursor, chunk_end))
        cursor = chunk_end + dt.timedelta(days=1)

    def fetch_one(
        index: int,
        chunk_start: dt.date,
        chunk_end: dt.date,
    ) -> tuple[int, pd.DataFrame, int]:
        try:
            frame = fetcher(
                chunk_start,
                chunk_end,
                targets.copy(),
            )
        except Exception as exc:
            raise RuntimeError(
                "official announcement chunk failed: "
                f"{chunk_start.isoformat()}..{chunk_end.isoformat()}"
            ) from exc
        if not isinstance(frame, pd.DataFrame):
            raise TypeError("official announcement chunk did not return a DataFrame")
        try:
            request_count = int(frame.attrs.get("request_count", 0))
        except (TypeError, ValueError) as exc:
            raise RuntimeError(
                "official announcement chunk has invalid request_count"
            ) from exc
        if request_count <= 0:
            raise RuntimeError(
                "official announcement chunk did not prove an HTTP request"
            )
        return index, frame, request_count

    completed: list[tuple[int, pd.DataFrame, int]] = []
    worker_count = min(max_workers, len(chunks))
    with concurrent.futures.ThreadPoolExecutor(
        max_workers=worker_count,
    ) as executor:
        futures = [
            executor.submit(fetch_one, index, chunk_start, chunk_end)
            for index, (chunk_start, chunk_end) in enumerate(chunks)
        ]
        for future in concurrent.futures.as_completed(futures):
            completed.append(future.result())

    completed.sort(key=lambda item: item[0])
    pieces = [item[1] for item in completed]
    combined = pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame()
    combined.attrs["request_count"] = sum(item[2] for item in completed)
    return combined


def _first_non_empty(row: pd.Series, columns: Sequence[str]) -> str:
    for column in columns:
        if column in row.index:
            value = _text(row.get(column))
            if value:
                return value
    return ""


def _validate_raw_response(raw: object, source: str) -> tuple[pd.DataFrame, int, str]:
    if not isinstance(raw, pd.DataFrame):
        raise TypeError(f"{source} fetcher did not return a DataFrame")
    if raw.columns.duplicated().any():
        raise RuntimeError(f"{source} response contains duplicate column names")
    if raw.empty:
        raise RuntimeError(f"{source} returned an empty response; coverage is unproven")
    for label, alternatives in (
        ("title", TITLE_COLUMNS),
        ("date", DATE_COLUMNS),
        ("security code", CODE_COLUMNS),
    ):
        if not any(column in raw.columns for column in alternatives):
            raise RuntimeError(f"{source} response is missing the {label} field")

    malformed: list[int] = []
    for index, row in raw.iterrows():
        title = _first_non_empty(row, TITLE_COLUMNS)
        date_text = _first_non_empty(row, DATE_COLUMNS)
        code = _normalise_code(_first_non_empty(row, CODE_COLUMNS))
        url = _first_non_empty(row, URL_COLUMNS)
        source_id = _text(row.get("source_announcement_id", ""))
        row_source = _text(row.get("source", "")).upper()
        if (
            not title
            or pd.isna(pd.to_datetime(date_text, errors="coerce"))
            or not code
            or (not url and not source_id)
            or (row_source and row_source != source)
        ):
            malformed.append(int(index) if isinstance(index, int) else len(malformed))
    if malformed:
        raise RuntimeError(
            f"{source} response contains structurally invalid rows: {malformed[:10]}"
        )

    request_value = raw.attrs.get("request_count")
    if request_value is None:
        request_count = 1
        request_basis = "FETCHER_CALL_FALLBACK"
    else:
        try:
            request_count = int(request_value)
        except (TypeError, ValueError) as exc:
            raise RuntimeError(f"{source} request_count is invalid") from exc
        if request_count <= 0:
            raise RuntimeError(f"{source} request_count must be positive")
        request_basis = "HTTP_REPORTED"
    return raw.copy(), request_count, request_basis


def _review_rows(
    normalised: pd.DataFrame,
    targets: pd.DataFrame,
    *,
    source: str,
    start_date: dt.date,
    end_date: dt.date,
    request_count: int,
    raw_row_count: int,
    normalised_row_count: int,
    response_sha256: str,
    manifest_sha256: str,
) -> pd.DataFrame:
    if set(ANNOUNCEMENT_COLUMNS) - set(normalised.columns):
        raise RuntimeError(f"{source} normalised response has an invalid schema")

    target_by_code = targets.set_index("bond_code", drop=False)
    issuer_targets = (
        targets.groupby("stock_code", sort=False)["bond_code"]
        .apply(lambda values: sorted(set(values)))
        .to_dict()
    )
    target_codes = set(target_by_code.index)
    records: list[dict[str, object]] = []
    for _, official in normalised.iterrows():
        normalised_code = _normalise_code(official.get("bond_code", ""))
        official_code = _normalise_code(official.get("stock_code", ""))
        if normalised_code in target_codes:
            candidates = [normalised_code]
        else:
            candidates = issuer_targets.get(official_code, [])
        for target_code in candidates:
            target = target_by_code.loc[target_code]
            record: dict[str, object] = {
                "target_bond_code": target_code,
                "target_bond_name": target.get("bond_name", ""),
                "target_stock_code": target.get("stock_code", ""),
                "target_stock_name": target.get("stock_name", ""),
                "target_gap_class": target.get("gap_class", ""),
                "target_last_price_date": target.get("last_price_date", ""),
                "target_priority": target.get("priority", ""),
            }
            record.update({
                column: official.get(column, "")
                for column in ANNOUNCEMENT_COLUMNS
            })
            record["source"] = source
            record.update({
                "review_relevance": (
                    "TERMINAL_CANDIDATE"
                    if official.get("official_status") in TERMINAL_CANDIDATE_STATUSES
                    else "CONTEXT_ONLY"
                ),
                "review_status": "REVIEW_ONLY_NOT_EXECUTABLE",
                "source_coverage_start": start_date.isoformat(),
                "source_coverage_end": end_date.isoformat(),
                "source_request_count": request_count,
                "source_raw_row_count": raw_row_count,
                "source_normalised_row_count": normalised_row_count,
                "source_response_sha256": response_sha256,
                "input_manifest_sha256": manifest_sha256,
            })
            record["record_sha256"] = _record_sha256(record)
            records.append(record)

    frame = pd.DataFrame(records, columns=OUTPUT_COLUMNS)
    if frame.empty:
        return frame
    for column in OUTPUT_COLUMNS:
        frame[column] = frame[column].map(_text)
    identity = frame["source_announcement_id"].where(
        frame["source_announcement_id"].ne(""),
        frame["announcement_date"]
        + "|"
        + frame["announcement_title"]
        + "|"
        + frame["announcement_url"],
    )
    frame["_identity"] = identity
    frame = (
        frame.drop_duplicates(
            ["target_bond_code", "source", "_identity"],
            keep="last",
        )
        .drop(columns="_identity")
        .sort_values(
            ["target_bond_code", "announcement_date", "source", "source_announcement_id"],
            kind="stable",
        )
        .reset_index(drop=True)
    )
    frame["record_sha256"] = frame.apply(
        lambda row: _record_sha256(row.to_dict()),
        axis=1,
    )
    return frame.reindex(columns=OUTPUT_COLUMNS)


def _empty_output() -> pd.DataFrame:
    return pd.DataFrame(columns=OUTPUT_COLUMNS)


def _read_checkpoint(path: Path) -> dict[str, object]:
    try:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"cannot read review checkpoint: {path}") from exc
    if not isinstance(payload, dict):
        raise RuntimeError("review checkpoint is not a JSON object")
    return payload


def _read_output(path: Path) -> pd.DataFrame:
    try:
        frame = pd.read_csv(
            path,
            dtype=str,
            keep_default_na=False,
            encoding="utf-8-sig",
        )
    except (OSError, pd.errors.ParserError, UnicodeDecodeError) as exc:
        raise RuntimeError(f"cannot read review CSV: {path}") from exc
    if list(frame.columns) != OUTPUT_COLUMNS:
        raise RuntimeError("review CSV schema does not match the checkpoint version")
    return frame


def _artifact_compatible_target_hash(
    output_csv: Path,
    current_targets: pd.DataFrame,
) -> str:
    """Reconstruct the target hash when only audited gap classes changed."""
    review = _read_output(output_csv)
    historical_gap: dict[str, str] = {}
    if not review.empty:
        for bond_code, group in review.groupby(
            "target_bond_code",
            sort=True,
        ):
            values = sorted(set(group["target_gap_class"]) - {""})
            if len(values) > 1:
                raise RuntimeError(
                    f"review rows disagree on historical gap class for {bond_code}"
                )
            if values:
                historical_gap[str(bond_code)] = values[0]
    reconstructed = current_targets.copy()
    mapped = reconstructed["bond_code"].map(historical_gap)
    reconstructed["gap_class"] = mapped.where(
        mapped.notna(),
        reconstructed["gap_class"],
    )
    return _frame_sha256(
        reconstructed.reindex(columns=TARGET_HASH_COLUMNS)
    )


def _checkpoint_fingerprint(
    *,
    manifest_path: Path,
    manifest_sha256: str,
    universe_path: Path,
    universe_sha256: str,
    target_universe_sha256: str,
    gap_classes: Sequence[str],
    target_count: int,
    start_date: dt.date,
    end_date: dt.date,
    output_csv: Path,
    output_json: Path,
    source_target_counts: Mapping[str, int],
    source_issuer_counts: Mapping[str, int],
    target_bond_codes: Sequence[str],
) -> dict[str, object]:
    return {
        "integrity_version": INTEGRITY_VERSION,
        "query_version": QUERY_VERSION,
        "artifact_status": "REVIEW_ONLY",
        "manifest_path": str(manifest_path.resolve()),
        "manifest_sha256": manifest_sha256,
        "universe_path": str(universe_path.resolve()),
        "universe_sha256": universe_sha256,
        "target_universe_sha256": target_universe_sha256,
        "selected_gap_classes": list(gap_classes),
        "target_bond_count": int(target_count),
        "target_bond_codes": list(target_bond_codes),
        "coverage_start": start_date.isoformat(),
        "coverage_end": end_date.isoformat(),
        "required_sources": list(REQUIRED_SOURCES),
        "source_target_counts": {
            source: int(source_target_counts[source])
            for source in REQUIRED_SOURCES
        },
        "source_issuer_counts": {
            source: int(source_issuer_counts[source])
            for source in REQUIRED_SOURCES
        },
        "output_csv": str(output_csv.resolve()),
        "output_json": str(output_json.resolve()),
    }


def _new_checkpoint(
    fingerprint: Mapping[str, object],
    targets: pd.DataFrame,
    checked_at: str,
) -> dict[str, object]:
    coverage: dict[str, dict[str, object]] = {}
    for source in REQUIRED_SOURCES:
        source_targets = targets[targets["target_market"].eq(source)]
        target_count = int(len(source_targets))
        issuer_count = int(source_targets["stock_code"].nunique())
        coverage[source] = {
            "status": "PENDING" if target_count else "NOT_APPLICABLE",
            "query_version": SOURCE_QUERY_VERSIONS[source],
            "target_bond_count": target_count,
            "target_issuer_count": issuer_count,
            "coverage_start": fingerprint["coverage_start"] if target_count else "",
            "coverage_end": fingerprint["coverage_end"] if target_count else "",
            "checked_at": checked_at if not target_count else "",
            "request_count": 0,
            "request_count_basis": "NOT_APPLICABLE" if not target_count else "",
            "raw_row_count": 0,
            "normalised_row_count": 0,
            "review_row_count": 0,
            "response_sha256": "",
            "review_rows_sha256": "",
        }
    checkpoint = dict(fingerprint)
    checkpoint.update({
        "complete": False,
        "source_coverage": coverage,
        "request_count": 0,
        "raw_row_count": 0,
        "normalised_row_count": 0,
        "row_count": 0,
        "output_csv_sha256": "",
        "updated_at": checked_at,
        "boundary": (
            "Review-only official-announcement evidence. It must not be merged "
            "into corporate_action_history or used to create cash, an exit "
            "price, a strategy signal, a paper-account action, or a dashboard."
        ),
    })
    return checkpoint


def _refresh_totals(
    checkpoint: dict[str, object],
    frame: pd.DataFrame,
    csv_sha256: str,
    checked_at: str,
) -> None:
    coverage = checkpoint["source_coverage"]
    if not isinstance(coverage, dict):
        raise RuntimeError("checkpoint source coverage is invalid")
    states = [coverage[source] for source in REQUIRED_SOURCES]
    checkpoint["request_count"] = int(
        sum(int(state["request_count"]) for state in states)
    )
    checkpoint["raw_row_count"] = int(
        sum(int(state["raw_row_count"]) for state in states)
    )
    checkpoint["normalised_row_count"] = int(
        sum(int(state["normalised_row_count"]) for state in states)
    )
    checkpoint["row_count"] = int(len(frame))
    checkpoint["output_csv_sha256"] = csv_sha256
    checkpoint["complete"] = all(
        state["status"] in {"COMPLETE", "NOT_APPLICABLE"}
        for state in states
    )
    checkpoint["updated_at"] = checked_at


def _validate_checkpoint(
    checkpoint: Mapping[str, object],
    fingerprint: Mapping[str, object],
    output_csv: Path,
) -> pd.DataFrame:
    for key, expected in fingerprint.items():
        # The projected target-universe hash below already covers every field
        # that affects the fetch.  Full source files may gain unrelated audit
        # columns or out-of-scope rows without invalidating a completed fetch.
        if key in {"manifest_sha256", "universe_sha256"}:
            continue
        if checkpoint.get(key) != expected:
            raise RuntimeError(
                f"review checkpoint fingerprint mismatch for {key}; "
                "use force=True only after reviewing the existing artifact"
            )

    coverage = checkpoint.get("source_coverage")
    if not isinstance(coverage, dict) or set(coverage) != set(REQUIRED_SOURCES):
        raise RuntimeError("review checkpoint source coverage is incomplete")
    allowed_statuses = {"PENDING", "COMPLETE", "NOT_APPLICABLE"}
    for source in REQUIRED_SOURCES:
        state = coverage[source]
        if not isinstance(state, dict):
            raise RuntimeError(f"{source} checkpoint state is invalid")
        if state.get("status") not in allowed_statuses:
            raise RuntimeError(f"{source} checkpoint status is invalid")
        if state.get("query_version") != SOURCE_QUERY_VERSIONS[source]:
            raise RuntimeError(f"{source} checkpoint query version changed")
        expected_targets = int(fingerprint["source_target_counts"][source])
        expected_issuers = int(fingerprint["source_issuer_counts"][source])
        for count_name in (
            "target_bond_count",
            "target_issuer_count",
            "request_count",
            "raw_row_count",
            "normalised_row_count",
            "review_row_count",
        ):
            try:
                value = int(state.get(count_name, -1))
            except (TypeError, ValueError) as exc:
                raise RuntimeError(
                    f"{source} checkpoint {count_name} is invalid"
                ) from exc
            if value < 0:
                raise RuntimeError(f"{source} checkpoint {count_name} is negative")
        if int(state["target_bond_count"]) != expected_targets:
            raise RuntimeError(f"{source} target bond count changed")
        if int(state["target_issuer_count"]) != expected_issuers:
            raise RuntimeError(f"{source} target issuer count changed")
        if state["status"] == "COMPLETE":
            if int(state["request_count"]) <= 0:
                raise RuntimeError(f"{source} completed without a request")
            if state.get("request_count_basis") not in {
                "HTTP_REPORTED",
                "FETCHER_CALL_FALLBACK",
            }:
                raise RuntimeError(f"{source} request-count basis is invalid")
            if state.get("coverage_start") != fingerprint["coverage_start"]:
                raise RuntimeError(f"{source} coverage start changed")
            if state.get("coverage_end") != fingerprint["coverage_end"]:
                raise RuntimeError(f"{source} coverage end changed")
            if not _text(state.get("checked_at")):
                raise RuntimeError(f"{source} completed without a check timestamp")
            for hash_name in ("response_sha256", "review_rows_sha256"):
                value = _text(state.get(hash_name))
                if len(value) != 64:
                    raise RuntimeError(f"{source} checkpoint {hash_name} is invalid")
        else:
            if any(int(state[name]) for name in (
                "request_count",
                "raw_row_count",
                "normalised_row_count",
                "review_row_count",
            )):
                raise RuntimeError(f"{source} has counts without completed coverage")
            if _text(state.get("response_sha256")) or _text(
                state.get("review_rows_sha256")
            ):
                raise RuntimeError(f"{source} has hashes without completed coverage")
        if state["status"] == "NOT_APPLICABLE":
            if int(state["target_bond_count"]) != 0:
                raise RuntimeError(f"{source} is marked not applicable despite targets")
            if state.get("request_count_basis") != "NOT_APPLICABLE":
                raise RuntimeError(f"{source} not-applicable state is inconsistent")
        elif state["status"] == "PENDING":
            if int(state["target_bond_count"]) <= 0:
                raise RuntimeError(f"{source} is pending without targets")
            if _text(state.get("request_count_basis")):
                raise RuntimeError(f"{source} pending state has a request-count basis")

    if not output_csv.exists():
        raise RuntimeError("review checkpoint exists but review CSV is missing")
    expected_hash = _text(checkpoint.get("output_csv_sha256"))
    actual_hash = _file_sha256(output_csv)
    if len(expected_hash) != 64 or actual_hash != expected_hash:
        raise RuntimeError("review CSV SHA256 does not match its checkpoint")
    frame = _read_output(output_csv)
    try:
        expected_rows = int(checkpoint.get("row_count", -1))
    except (TypeError, ValueError) as exc:
        raise RuntimeError("review checkpoint row_count is invalid") from exc
    if len(frame) != expected_rows:
        raise RuntimeError("review CSV row count does not match its checkpoint")
    if set(frame.columns) & FORBIDDEN_OUTPUT_COLUMNS:
        raise RuntimeError("review CSV contains executable or cash fields")
    if not frame.empty:
        if not frame["review_status"].eq("REVIEW_ONLY_NOT_EXECUTABLE").all():
            raise RuntimeError("review CSV contains a non-review record")
        expected_record_hashes = frame.apply(
            lambda row: _record_sha256(row.to_dict()),
            axis=1,
        )
        if not expected_record_hashes.eq(frame["record_sha256"]).all():
            raise RuntimeError("review CSV record SHA256 validation failed")
        if not set(frame["source"]).issubset(REQUIRED_SOURCES):
            raise RuntimeError("review CSV contains an unsupported source")
        if frame["record_sha256"].duplicated().any():
            raise RuntimeError("review CSV contains duplicate record identities")

    for source in REQUIRED_SOURCES:
        state = coverage[source]
        source_rows = frame[frame["source"].eq(source)].reindex(columns=OUTPUT_COLUMNS)
        if len(source_rows) != int(state["review_row_count"]):
            raise RuntimeError(f"{source} review row count does not match checkpoint")
        if state["status"] == "COMPLETE":
            if _frame_sha256(source_rows) != state["review_rows_sha256"]:
                raise RuntimeError(f"{source} review row SHA256 validation failed")
            if not source_rows.empty:
                expected_metadata = {
                    "fetched_at": _text(state["checked_at"]),
                    "source_coverage_start": _text(state["coverage_start"]),
                    "source_coverage_end": _text(state["coverage_end"]),
                    "source_request_count": _text(state["request_count"]),
                    "source_raw_row_count": _text(state["raw_row_count"]),
                    "source_normalised_row_count": _text(
                        state["normalised_row_count"]
                    ),
                    "source_response_sha256": _text(state["response_sha256"]),
                    "input_manifest_sha256": _text(
                        checkpoint["manifest_sha256"]
                    ),
                }
                for column, expected in expected_metadata.items():
                    if not source_rows[column].eq(expected).all():
                        raise RuntimeError(
                            f"{source} review rows disagree on {column}"
                        )
        elif not source_rows.empty:
            raise RuntimeError(f"{source} has rows without completed coverage")

    if not isinstance(checkpoint.get("complete"), bool):
        raise RuntimeError("review checkpoint completion flag is not boolean")
    aggregate_expectations = {
        "request_count": sum(
            int(coverage[source]["request_count"])
            for source in REQUIRED_SOURCES
        ),
        "raw_row_count": sum(
            int(coverage[source]["raw_row_count"])
            for source in REQUIRED_SOURCES
        ),
        "normalised_row_count": sum(
            int(coverage[source]["normalised_row_count"])
            for source in REQUIRED_SOURCES
        ),
        "row_count": len(frame),
    }
    for name, expected in aggregate_expectations.items():
        try:
            actual = int(checkpoint.get(name, -1))
        except (TypeError, ValueError) as exc:
            raise RuntimeError(f"review checkpoint {name} is invalid") from exc
        if actual != expected:
            raise RuntimeError(f"review checkpoint {name} is inconsistent")

    complete = checkpoint["complete"]
    states_complete = all(
        coverage[source]["status"] in {"COMPLETE", "NOT_APPLICABLE"}
        for source in REQUIRED_SOURCES
    )
    if complete != states_complete:
        raise RuntimeError("review checkpoint completion flag is inconsistent")
    return frame


def _with_review_lock(function):
    @functools.wraps(function)
    def wrapped(*args, **kwargs):
        output_csv = Path(
            kwargs.get(
                "output_csv",
                args[2] if len(args) >= 3 else OUTPUT_CSV,
            )
        )
        with exclusive_artifact_lock(output_csv):
            return function(*args, **kwargs)

    return wrapped


@_with_review_lock
def run(
    manifest_path: Path = MANIFEST_PATH,
    universe_path: Path = UNIVERSE_PATH,
    output_csv: Path = OUTPUT_CSV,
    output_json: Path = OUTPUT_JSON,
    *,
    gap_classes: Sequence[str] = DEFAULT_GAP_CLASSES,
    bond_codes: Sequence[str] | None = None,
    start_date: dt.date | str | None = None,
    end_date: dt.date | str | None = None,
    source_fetchers: Mapping[str, SourceFetcher] | None = None,
    force: bool = False,
    fetched_at: str | None = None,
) -> pd.DataFrame:
    """Fetch and checkpoint exchange evidence without promoting it to execution."""
    manifest_path = Path(manifest_path)
    universe_path = Path(universe_path)
    output_csv = Path(output_csv)
    output_json = Path(output_json)
    selected_classes = tuple(dict.fromkeys(_text(item) for item in gap_classes))

    manifest = _select_bond_codes(
        _read_manifest(manifest_path, selected_classes),
        bond_codes,
    )
    targets = _target_universe(manifest, universe_path)
    coverage_start, coverage_end = _resolve_window(targets, start_date, end_date)
    manifest_sha256 = _file_sha256(manifest_path)
    universe_sha256 = _file_sha256(universe_path)
    target_universe_sha256 = _frame_sha256(
        targets.reindex(columns=TARGET_HASH_COLUMNS)
    )
    fingerprint = _checkpoint_fingerprint(
        manifest_path=manifest_path,
        manifest_sha256=manifest_sha256,
        universe_path=universe_path,
        universe_sha256=universe_sha256,
        target_universe_sha256=target_universe_sha256,
        gap_classes=selected_classes,
        target_count=len(targets),
        start_date=coverage_start,
        end_date=coverage_end,
        output_csv=output_csv,
        output_json=output_json,
        source_target_counts={
            source: int(targets["target_market"].eq(source).sum())
            for source in REQUIRED_SOURCES
        },
        source_issuer_counts={
            source: int(
                targets.loc[
                    targets["target_market"].eq(source),
                    "stock_code",
                ].nunique()
            )
            for source in REQUIRED_SOURCES
        },
        target_bond_codes=sorted(targets["bond_code"].astype(str).tolist()),
    )

    if output_csv.resolve() == output_json.resolve():
        raise ValueError("review CSV and JSON paths must be different")
    existing_any = output_csv.exists() or output_json.exists()
    if existing_any and not force:
        if not output_csv.exists() or not output_json.exists():
            raise RuntimeError(
                "review artifacts are incomplete; use force=True only after inspection"
            )
        checkpoint = _read_checkpoint(output_json)
        validation_fingerprint = dict(fingerprint)
        if (
            checkpoint.get("target_universe_sha256")
            != fingerprint["target_universe_sha256"]
            and _artifact_compatible_target_hash(output_csv, targets)
            == checkpoint.get("target_universe_sha256")
        ):
            validation_fingerprint["target_universe_sha256"] = checkpoint[
                "target_universe_sha256"
            ]
        combined = _validate_checkpoint(
            checkpoint,
            validation_fingerprint,
            output_csv,
        )
        if bool(checkpoint["complete"]):
            combined.attrs["coverage"] = checkpoint
            combined.attrs["resumed"] = True
            return combined
    else:
        checked_at = fetched_at or dt.datetime.now().isoformat(timespec="seconds")
        checkpoint = _new_checkpoint(fingerprint, targets, checked_at)
        combined = _empty_output()

    configured = (
        _default_source_fetchers()
        if source_fetchers is None
        else {str(key).upper(): value for key, value in source_fetchers.items()}
    )
    unknown_sources = set(configured) - set(REQUIRED_SOURCES)
    if unknown_sources:
        raise ValueError(f"unsupported exchange fetchers: {sorted(unknown_sources)}")
    for source, fetcher in configured.items():
        if not callable(fetcher):
            raise TypeError(f"{source} fetcher is not callable")
    coverage = checkpoint["source_coverage"]
    if not isinstance(coverage, dict):
        raise RuntimeError("checkpoint source coverage is invalid")
    missing_fetchers = [
        source
        for source in REQUIRED_SOURCES
        if coverage[source]["status"] == "PENDING" and source not in configured
    ]
    if missing_fetchers:
        raise RuntimeError(
            f"missing fetchers for applicable exchanges: {missing_fetchers}"
        )

    for source in REQUIRED_SOURCES:
        state = coverage[source]
        if state["status"] in {"COMPLETE", "NOT_APPLICABLE"}:
            continue
        source_targets = targets[targets["target_market"].eq(source)].copy()
        checked_at = fetched_at or dt.datetime.now().isoformat(timespec="seconds")
        raw_object = configured[source](
            coverage_start,
            coverage_end,
            source_targets.copy(),
        )
        raw, request_count, request_basis = _validate_raw_response(
            raw_object,
            source,
        )
        response_sha256 = _frame_sha256(raw)
        normalised = _normalise_market_official(
            raw,
            source_targets,
            checked_at,
            source=source,
        )
        fresh = _review_rows(
            normalised,
            source_targets,
            source=source,
            start_date=coverage_start,
            end_date=coverage_end,
            request_count=request_count,
            raw_row_count=len(raw),
            normalised_row_count=len(normalised),
            response_sha256=response_sha256,
            manifest_sha256=manifest_sha256,
        )
        if not combined[combined["source"].eq(source)].empty:
            raise RuntimeError(f"{source} has uncommitted rows in the resume artifact")
        combined = pd.concat([combined, fresh], ignore_index=True).reindex(
            columns=OUTPUT_COLUMNS
        )
        for column in OUTPUT_COLUMNS:
            combined[column] = combined[column].map(_text)
        if not combined.empty:
            combined = combined.sort_values(
                ["target_bond_code", "announcement_date", "source"],
                kind="stable",
            ).reset_index(drop=True)

        state.update({
            "status": "COMPLETE",
            "checked_at": checked_at,
            "request_count": request_count,
            "request_count_basis": request_basis,
            "raw_row_count": int(len(raw)),
            "normalised_row_count": int(len(normalised)),
            "review_row_count": int(len(fresh)),
            "response_sha256": response_sha256,
            "review_rows_sha256": _frame_sha256(fresh),
        })
        _atomic_csv(combined, output_csv)
        csv_sha256 = _file_sha256(output_csv)
        _refresh_totals(checkpoint, combined, csv_sha256, checked_at)
        _atomic_json(checkpoint, output_json)

    if not bool(checkpoint["complete"]):
        raise RuntimeError("review fetch ended without complete source coverage")
    validated = _validate_checkpoint(checkpoint, fingerprint, output_csv)
    validated.attrs["coverage"] = checkpoint
    validated.attrs["resumed"] = existing_any and not force
    return validated


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Fetch review-only SSE/SZSE evidence for terminal-data gaps",
    )
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--universe", type=Path, default=UNIVERSE_PATH)
    parser.add_argument("--output-csv", type=Path, default=OUTPUT_CSV)
    parser.add_argument("--output-json", type=Path, default=OUTPUT_JSON)
    parser.add_argument("--gap-class", action="append", dest="gap_classes")
    parser.add_argument("--bond-code", action="append", dest="bond_codes")
    parser.add_argument("--start-date")
    parser.add_argument("--end-date")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    result = run(
        manifest_path=args.manifest,
        universe_path=args.universe,
        output_csv=args.output_csv,
        output_json=args.output_json,
        gap_classes=args.gap_classes or DEFAULT_GAP_CLASSES,
        bond_codes=args.bond_codes,
        start_date=args.start_date,
        end_date=args.end_date,
        force=args.force,
    )
    coverage = result.attrs["coverage"]
    print(
        "[terminal-gap-official] "
        f"targets={coverage['target_bond_count']} "
        f"requests={coverage['request_count']} "
        f"rows={coverage['row_count']} "
        f"csv_sha256={coverage['output_csv_sha256']}"
    )
    print(f"[terminal-gap-official] wrote {args.output_csv}")
    print(f"[terminal-gap-official] wrote {args.output_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
