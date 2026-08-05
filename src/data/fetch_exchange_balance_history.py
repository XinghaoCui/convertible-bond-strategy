"""Target missing balance histories through direct SSE and SZSE disclosures."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import shutil
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Mapping
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

import pandas as pd

from src.config import CB_DAILY_DIR, CB_UNIVERSE_DIR, DATA_DIR
from src.data.build_balance_history import (
    CB_CODE_PREFIXES,
    SZSE_LEGACY_BALANCE_PATH,
    build_daily_activity_universe,
)
from src.data.exchange_announcements import (
    SSE_PAGE_SIZE,
    SSE_QUERY_URL,
    SSE_STATIC_BASE,
    SZSE_ATTACHMENT_BASE,
    SZSE_PAGE_SIZE,
    SZSE_QUERY_URL,
    MAX_DATE_SPAN_DAYS,
    _absolute_url,
    _date_chunks,
    _http_json,
)
from src.data.fetch_balance_history import (
    OBSERVATION_COLUMNS,
    PARSE_VERSION,
    _atomic_csv,
    _atomic_json,
    _extract_pdf_text,
    classify_balance_title,
    extract_balance_observations,
)
from src.data.file_lock import exclusive_artifact_lock

BALANCE_DIR = DATA_DIR / "balance_history"
DIRECT_DIR = BALANCE_DIR / "exchange_direct"
METADATA_PATH = DIRECT_DIR / "announcements.csv"
QUERY_STATUS_PATH = DIRECT_DIR / "query_status.csv"
OBSERVATIONS_PATH = DIRECT_DIR / "observations.csv"
AUDIT_PATH = DIRECT_DIR / "audit.json"
MISSING_CLASSIFICATION_PATH = DIRECT_DIR / "missing_target_classification.csv"
PDF_DIR = DIRECT_DIR / "pdf"
SSE_QUERY_CACHE_DIR = DIRECT_DIR / "sse_query_cache_v3"
CNINFO_FACTOR_INPUT_PATH = BALANCE_DIR / "balance_observations_factor_input.csv"
LEGACY_SUPPLEMENT_PATH = BALANCE_DIR / "szse_legacy_quarterly_supplement.csv"
UNIVERSE_PATH = CB_UNIVERSE_DIR / "cb_universe_latest.csv"

QUERY_VERSION = "exchange_direct_balance_v5"
SSE_CACHE_VERSION = "sse_market_title_cache_v3"
AUDIT_VERSION = "exchange_direct_balance_audit_v3"
SSE_SEGMENT_ATTEMPTS = 3
SSE_STABLE_SEGMENTS_BEFORE_PARALLEL = 10
SSE_MAX_CONCURRENCY = 2
SEARCH_KEY = "转股"
SSE_SEARCH_TERMS = ("转股结果", "转股情况", "股份变动")
SSE_PREFIXES = ("110", "111", "113", "118")
SZSE_PREFIXES = ("123", "127", "128")
PIPELINE_LOCK_TARGET = DIRECT_DIR / "exchange_direct_pipeline"
QUERY_CONTRACT_SHA256 = hashlib.sha256(json.dumps({
    "query_version": QUERY_VERSION,
    "sse_url": SSE_QUERY_URL,
    "szse_url": SZSE_QUERY_URL,
    "sse_page_size": SSE_PAGE_SIZE,
    "szse_page_size": SZSE_PAGE_SIZE,
    "max_date_span_days": MAX_DATE_SPAN_DAYS,
    "search_key": SEARCH_KEY,
    "sse_search_terms": SSE_SEARCH_TERMS,
}, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode(
    "utf-8"
)).hexdigest()


def _http_json_once(
    method: str,
    url: str,
    data: dict[str, object],
) -> Mapping[str, object]:
    """Expose the first transport failure so parallel discovery can demote."""
    return _http_json(method, url, data, attempts=1)

METADATA_COLUMNS = [
    "source", "source_announcement_id", "source_stock_code",
    "announcement_time", "announcement_date", "time_precision",
    "announcement_title", "pdf_url", "target_bond_hints",
    "query_version", "download_status", "download_url", "pdf_sha256", "text_chars",
    "parsed_at", "error",
]
DOWNLOAD_AUDIT_COLUMNS = [
    "download_status", "download_url", "pdf_sha256", "text_chars",
    "parsed_at", "error",
]
DISCOVERY_IDENTITY_COLUMNS = [
    "source_stock_code", "announcement_time", "announcement_date",
    "time_precision", "announcement_title", "pdf_url",
]
QUERY_STATUS_COLUMNS = [
    "source", "stock_code", "target_bond_hints", "start_date", "end_date",
    "query_version", "status", "response_total", "accepted_announcements",
    "request_count", "cache_version", "query_contract_sha256",
    "cache_manifest_sha256", "result_manifest_sha256", "completed_at", "error",
]
MISSING_CLASSIFICATION_COLUMNS = [
    "bond_code", "bond_name", "stock_code", "source", "conv_start_date",
    "last_trade_date", "query_status", "accepted_announcements",
    "issuer_document_statuses", "issuer_parsed_codes",
    "issuer_review_statuses", "classification", "reason",
]


def _read_csv(path: Path, columns: list[str]) -> pd.DataFrame:
    if not path.exists() or path.stat().st_size == 0:
        return pd.DataFrame(columns=columns)
    frame = pd.read_csv(path, dtype=str).fillna("")
    for column in columns:
        if column not in frame.columns:
            frame[column] = ""
    return frame[columns]


def _frame_sha256(frame: pd.DataFrame) -> str:
    """Hash tabular content independent of row and column ordering."""
    work = frame.copy()
    work.columns = [str(column) for column in work.columns]
    columns = sorted(work.columns)
    work = work.reindex(columns=columns).astype("string").fillna("")
    if columns and not work.empty:
        work = work.sort_values(columns, kind="mergesort")
    payload = json.dumps(
        work.to_dict("records"),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _load_pre_direct_coverage(
    cninfo_path: Path = CNINFO_FACTOR_INPUT_PATH,
    legacy_supplement_path: Path = LEGACY_SUPPLEMENT_PATH,
) -> pd.DataFrame:
    """Keep direct-fetch targets stable after the final composite is rebuilt."""
    frames = []
    for path in (Path(cninfo_path), Path(legacy_supplement_path)):
        frame = pd.read_csv(path, dtype={"bond_code": str})
        if "bond_code" not in frame.columns:
            raise ValueError(f"pre-direct coverage lacks bond_code: {path}")
        if "quarantined" in frame.columns:
            quarantined = (
                frame["quarantined"].astype(str).str.lower()
                .isin({"true", "1"})
            )
            frame = frame.loc[~quarantined].copy()
        frames.append(frame[["bond_code"]])
    return pd.concat(frames, ignore_index=True)


def _historical_missing_targets(
    universe: pd.DataFrame,
    composite: pd.DataFrame,
    legacy: pd.DataFrame,
    *,
    daily_dir: Path,
    as_of: str,
    panel_start: str,
) -> pd.DataFrame:
    activity, _ = build_daily_activity_universe(
        universe,
        daily_dir=daily_dir,
        legacy_balance=legacy,
    )
    activity["bond_code"] = (
        activity["bond_code"].astype(str).str.strip().str.zfill(6)
    )
    start = pd.to_datetime(activity["conv_start_date"], errors="coerce")
    end = pd.to_datetime(activity["last_trade_date"], errors="coerce")
    historical = activity.loc[
        start.notna()
        & start.le(pd.Timestamp(as_of))
        & (end.isna() | end.ge(pd.Timestamp(panel_start)))
        & activity["bond_code"].str.startswith(CB_CODE_PREFIXES)
    ].copy()
    covered = set(
        composite["bond_code"].astype(str).str.strip().str.zfill(6)
    )
    missing = historical.loc[~historical["bond_code"].isin(covered)].copy()
    missing["stock_code"] = (
        missing["stock_code"].astype(str).str.replace(r"\.0$", "", regex=True)
        .str.strip().str.zfill(6)
    )
    invalid_stock = ~missing["stock_code"].str.fullmatch(r"\d{6}", na=False)
    if invalid_stock.any():
        bad = missing.loc[invalid_stock, "bond_code"].tolist()
        raise ValueError(f"missing targets lack stock codes: {bad}")
    missing["source"] = ""
    missing.loc[
        missing["bond_code"].str.startswith(SSE_PREFIXES), "source"
    ] = "SSE"
    missing.loc[
        missing["bond_code"].str.startswith(SZSE_PREFIXES), "source"
    ] = "SZSE"
    if missing["source"].eq("").any():
        raise ValueError("missing targets contain unsupported bond prefixes")
    return missing


def _query_sse_range(
    stock_code: str,
    search_term: str,
    start_date: str,
    end_date: str,
    *,
    requester=_http_json,
) -> tuple[list[dict], int, int]:
    records: list[dict] = []
    request_count = 0
    expected_total: int | None = None
    seen_ids: set[str] = set()
    page = 1
    while True:
        params: dict[str, object] = {
            "isPagination": "true",
            "pageHelp.pageSize": SSE_PAGE_SIZE,
            "pageHelp.pageNo": page,
            "pageHelp.beginPage": page,
            "pageHelp.endPage": page,
            "pageHelp.cacheSize": 1,
            "beginDate": start_date,
            "endDate": end_date,
            "companyCode": stock_code,
            "title": search_term,
        }
        payload = requester("GET", SSE_QUERY_URL, params)
        request_count += 1
        _raise_if_business_error(payload, "SSE")
        page_help = payload.get("pageHelp", {})
        if not isinstance(page_help, Mapping):
            raise RuntimeError("SSE response lacks pageHelp")
        rows = payload.get("result")
        if not isinstance(rows, list):
            rows = page_help.get("data")
        if not isinstance(rows, list):
            raise RuntimeError("SSE response lacks result rows")
        page_total = _required_nonnegative_total(
            page_help, "total", "SSE"
        )
        if expected_total is None:
            expected_total = page_total
        elif page_total != expected_total:
            raise RuntimeError("SSE total changed during pagination")
        if page_total > 0 and not rows:
            raise RuntimeError("SSE returned an empty nonterminal page")
        page_ids: set[str] = set()
        for row in rows:
            if not isinstance(row, Mapping):
                raise RuntimeError("SSE result contains a non-object row")
            record = dict(row)
            _validate_sse_record(record)
            identity = _sse_record_identity(record)
            if identity in page_ids or identity in seen_ids:
                raise RuntimeError("SSE pagination returned duplicate records")
            page_ids.add(identity)
            records.append(record)
        seen_ids.update(page_ids)
        if page * SSE_PAGE_SIZE >= page_total:
            break
        page += 1
        if page > 100:
            raise RuntimeError("SSE targeted pagination exceeded limit")
    if expected_total is None or len(seen_ids) != expected_total:
        raise RuntimeError("SSE unique records do not match reported total")
    return records, expected_total, request_count


def _raise_if_business_error(payload: Mapping[str, object], source: str) -> None:
    if "success" in payload:
        success = payload.get("success")
        explicit_success = (
            success is True
            or (
                not isinstance(success, bool)
                and success == 1
            )
            or str(success).strip().lower() in {"true", "1"}
        )
        if not explicit_success:
            raise RuntimeError(f"{source} response reports business failure")
    if "code" in payload:
        code = str(payload.get("code", "")).strip()
        if code not in {"", "0", "200"}:
            raise RuntimeError(
                f"{source} response reports business error code {code}"
            )


def _required_nonnegative_total(
    payload: Mapping[str, object], key: str, source: str
) -> int:
    if key not in payload:
        raise RuntimeError(f"{source} response lacks reported total")
    raw = payload[key]
    if isinstance(raw, bool):
        raise RuntimeError(f"{source} reported total is invalid")
    if isinstance(raw, int):
        value = raw
    elif isinstance(raw, str) and re.fullmatch(r"\d+", raw.strip()):
        value = int(raw.strip())
    else:
        raise RuntimeError(f"{source} reported total is invalid")
    if value < 0:
        raise RuntimeError(f"{source} reported total is negative")
    return value


def _validate_sse_record(row: Mapping[str, object]) -> None:
    required = (
        "ORG_BULLETIN_ID", "security_Code", "SSEDate", "title", "URL"
    )
    missing = [
        key for key in required
        if not str(row.get(key, "") or "").strip()
    ]
    if missing:
        raise RuntimeError(f"SSE record lacks required fields: {missing}")
    code = str(row["security_Code"]).strip()
    if not re.fullmatch(r"\d{6}", code):
        raise RuntimeError(f"SSE record has invalid security_Code: {code}")


def _sse_record_identity(row: Mapping[str, object]) -> str:
    bulletin_id = str(row.get("ORG_BULLETIN_ID", "") or "").strip()
    file_id = str(row.get("URL", "") or "").rsplit("/", 1)[-1].strip()
    if bulletin_id or file_id:
        return f"{bulletin_id}:{file_id}"
    return json.dumps(dict(row), ensure_ascii=False, sort_keys=True)


def _dedupe_sse_records(records: list[dict]) -> list[dict]:
    unique: dict[str, dict] = {}
    for row in records:
        identity = _sse_record_identity(row)
        existing = unique.get(identity)
        if existing is not None:
            critical = (
                "ORG_BULLETIN_ID", "security_Code", "SSEDate",
                "title", "URL", "ADDDATE",
            )
            if any(
                str(existing.get(key, "") or "").strip()
                != str(row.get(key, "") or "").strip()
                for key in critical
            ):
                raise RuntimeError(
                    "SSE duplicate identity contains conflicting fields"
                )
            continue
        unique[identity] = row
    return list(unique.values())


def _sse_records_sha256(records: list[dict]) -> str:
    payload = json.dumps(
        records, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _sse_cache_path(
    cache_dir: Path,
    start_date: str,
    end_date: str,
    search_term: str,
) -> Path:
    term_id = hashlib.sha256(search_term.encode("utf-8")).hexdigest()[:10]
    return Path(cache_dir) / f"{start_date}_{end_date}_{term_id}.json"


def _load_sse_query_cache(
    path: Path,
    *,
    start_date: str,
    end_date: str,
    search_term: str,
) -> tuple[list[dict], int] | None:
    if not path.exists() or path.stat().st_size == 0:
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
        records = payload["records"]
        if not isinstance(records, list) or not all(
            isinstance(row, dict) for row in records
        ):
            return None
        reported_total = int(payload.get("reported_total", -1))
        expected_pages = max(
            1, (reported_total + SSE_PAGE_SIZE - 1) // SSE_PAGE_SIZE
        )
        deduped = _dedupe_sse_records(records)
        valid = (
            payload.get("cache_version") == SSE_CACHE_VERSION
            and payload.get("query_version") == QUERY_VERSION
            and payload.get("start_date") == start_date
            and payload.get("end_date") == end_date
            and payload.get("search_term") == search_term
            and isinstance(records, list)
            and int(payload.get("row_count", -1)) == len(records)
            and reported_total == len(records)
            and len(deduped) == len(records)
            and int(payload.get("page_count", 0)) == expected_pages
            and int(payload.get("request_count", 0))
            == int(payload.get("page_count", 0))
            and payload.get("records_sha256") == _sse_records_sha256(records)
        )
        if not valid:
            return None
        for row in records:
            _validate_sse_record(row)
        return records, int(payload.get("request_count", 0))
    except (
        OSError, ValueError, TypeError, KeyError, json.JSONDecodeError,
        RuntimeError,
    ):
        return None


def _archive_invalid_cache(path: Path) -> Path | None:
    """Keep an immutable copy of a rejected cache before replacing it."""
    path = Path(path)
    if not path.exists() or not path.is_file():
        return None
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    evidence = path.with_name(
        f"{path.stem}.invalid_{digest[:16]}{path.suffix}"
    )
    if not evidence.exists():
        shutil.copy2(path, evidence)
    return evidence


def _sse_cache_manifest_sha256(
    start_date: str,
    end_date: str,
    *,
    cache_dir: Path = SSE_QUERY_CACHE_DIR,
) -> str:
    """Hash only a complete set of currently valid v3 cache segments."""
    start = dt.date.fromisoformat(start_date)
    end = dt.date.fromisoformat(end_date)
    entries: list[tuple[str, str]] = []
    for chunk_start, chunk_end in _date_chunks(start, end):
        for search_term in SSE_SEARCH_TERMS:
            path = _sse_cache_path(
                Path(cache_dir), chunk_start.isoformat(),
                chunk_end.isoformat(), search_term,
            )
            cached = _load_sse_query_cache(
                path,
                start_date=chunk_start.isoformat(),
                end_date=chunk_end.isoformat(),
                search_term=search_term,
            )
            if cached is None:
                return ""
            entries.append((
                path.name, hashlib.sha256(path.read_bytes()).hexdigest()
            ))
    payload = json.dumps(
        entries, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _write_sse_query_cache(
    path: Path,
    records: list[dict],
    *,
    start_date: str,
    end_date: str,
    search_term: str,
    request_count: int,
    reported_total: int,
) -> None:
    _atomic_json({
        "cache_version": SSE_CACHE_VERSION,
        "query_version": QUERY_VERSION,
        "source_url": SSE_QUERY_URL,
        "start_date": start_date,
        "end_date": end_date,
        "search_term": search_term,
        "request_count": int(request_count),
        "page_count": int(request_count),
        "reported_total": int(reported_total),
        "row_count": len(records),
        "records_sha256": _sse_records_sha256(records),
        "fetched_at": pd.Timestamp.now(tz="Asia/Shanghai").isoformat(),
        "records": records,
    }, path)


def _query_sse_issuer(
    stock_code: str,
    start_date: str,
    end_date: str,
    *,
    requester=_http_json,
) -> tuple[list[dict], int, int]:
    """Retained for diagnostics; SSE companyCode is not a coverage proof."""
    records: list[dict] = []
    request_count = 0
    for search_term in SSE_SEARCH_TERMS:
        rows, _, count = _query_sse_range(
            stock_code, search_term, start_date, end_date,
            requester=requester,
        )
        records.extend(rows)
        request_count += count
    deduped = _dedupe_sse_records(records)
    return deduped, len(deduped), request_count


def _query_sse_market(
    start_date: str,
    end_date: str,
    *,
    requester=_http_json_once,
    cache_dir: Path | None = SSE_QUERY_CACHE_DIR,
) -> tuple[list[dict], int, int]:
    """Query the official market feed, then filter issuers locally."""
    start = dt.date.fromisoformat(start_date)
    end = dt.date.fromisoformat(end_date)
    segments = [
        (chunk_start.isoformat(), chunk_end.isoformat(), search_term)
        for chunk_start, chunk_end in _date_chunks(start, end)
        for search_term in SSE_SEARCH_TERMS
    ]

    def run_segment(
        segment: tuple[str, str, str],
        *,
        attempts: int = SSE_SEGMENT_ATTEMPTS,
    ) -> tuple[list[dict], int]:
        chunk_start_text, chunk_end_text, search_term = segment
        cached = None
        cache_path = None
        if cache_dir is not None:
            cache_path = _sse_cache_path(
                Path(cache_dir), chunk_start_text,
                chunk_end_text, search_term,
            )
            cached = _load_sse_query_cache(
                cache_path,
                start_date=chunk_start_text,
                end_date=chunk_end_text,
                search_term=search_term,
            )
        if cached is not None:
            return cached
        if cache_path is not None and cache_path.exists():
            _archive_invalid_cache(cache_path)
        last_error: Exception | None = None
        for segment_attempt in range(attempts):
            try:
                rows, reported_total, count = _query_sse_range(
                    "", search_term, chunk_start_text,
                    chunk_end_text, requester=requester,
                )
                break
            except Exception as exc:  # noqa: BLE001 - bounded retry
                last_error = exc
                if segment_attempt < attempts - 1:
                    time.sleep(2.0 * (segment_attempt + 1))
        else:
            raise RuntimeError(
                "SSE market query failed for "
                f"{chunk_start_text}..{chunk_end_text}, "
                f"term={search_term}"
            ) from last_error
        if cache_path is not None:
            _write_sse_query_cache(
                cache_path, rows,
                start_date=chunk_start_text,
                end_date=chunk_end_text,
                search_term=search_term,
                request_count=count,
                reported_total=reported_total,
            )
        return rows, count

    segment_results: dict[int, tuple[list[dict], int]] = {}
    cursor = 0
    serial_warmup = min(
        SSE_STABLE_SEGMENTS_BEFORE_PARALLEL, len(segments)
    )
    while cursor < serial_warmup:
        segment_results[cursor] = run_segment(segments[cursor])
        cursor += 1

    parallel_enabled = SSE_MAX_CONCURRENCY > 1
    while cursor < len(segments):
        if not parallel_enabled:
            segment_results[cursor] = run_segment(segments[cursor])
            cursor += 1
            continue
        batch_indices = list(range(
            cursor, min(cursor + SSE_MAX_CONCURRENCY, len(segments))
        ))
        failed: list[int] = []
        with ThreadPoolExecutor(
            max_workers=SSE_MAX_CONCURRENCY
        ) as pool:
            futures = {
                pool.submit(
                    run_segment, segments[index], attempts=1
                ): index
                for index in batch_indices
            }
            for future in as_completed(futures):
                index = futures[future]
                try:
                    segment_results[index] = future.result()
                except Exception:  # noqa: BLE001 - fall back to serial
                    failed.append(index)
        if failed:
            parallel_enabled = False
            for index in sorted(failed):
                segment_results[index] = run_segment(segments[index])
        cursor += len(batch_indices)

    records: list[dict] = []
    request_count = 0
    for index in range(len(segments)):
        rows, count = segment_results[index]
        records.extend(rows)
        request_count += count
    deduped = _dedupe_sse_records(records)
    return deduped, len(deduped), request_count


def _query_szse_issuer(
    stock_code: str,
    start_date: str,
    end_date: str,
    *,
    requester=_http_json,
) -> tuple[list[dict], int, int]:
    start = dt.date.fromisoformat(start_date)
    end = dt.date.fromisoformat(end_date)
    records: list[dict] = []
    request_count = 0
    for chunk_start, chunk_end in _date_chunks(start, end):
        rows, _, count = _query_szse_range(
            stock_code,
            chunk_start.isoformat(),
            chunk_end.isoformat(),
            requester=requester,
        )
        records.extend(rows)
        request_count += count
    deduped = _dedupe_szse_records(records)
    return deduped, len(deduped), request_count


def _query_szse_range(
    stock_code: str,
    start_date: str,
    end_date: str,
    *,
    requester=_http_json,
) -> tuple[list[dict], int, int]:
    records: list[dict] = []
    request_count = 0
    page = 1
    expected_total: int | None = None
    seen_ids: set[str] = set()
    while True:
        body: dict[str, object] = {
            "seDate": [start_date, end_date],
            "channelCode": ["listedNotice_disc"],
            "stock": [stock_code],
            "searchKey": [SEARCH_KEY],
            "pageSize": SZSE_PAGE_SIZE,
            "pageNum": page,
        }
        payload = requester("POST", SZSE_QUERY_URL, body)
        request_count += 1
        _raise_if_business_error(payload, "SZSE")
        rows = payload.get("data")
        if not isinstance(rows, list):
            raise RuntimeError("SZSE response lacks data rows")
        page_total = _required_nonnegative_total(
            payload, "announceCount", "SZSE"
        )
        if expected_total is None:
            expected_total = page_total
        elif page_total != expected_total:
            raise RuntimeError("SZSE total changed during pagination")
        if page_total > 0 and not rows:
            raise RuntimeError("SZSE returned an empty nonterminal page")
        page_ids: set[str] = set()
        for row in rows:
            if not isinstance(row, Mapping):
                raise RuntimeError("SZSE result contains a non-object row")
            record = dict(row)
            _validate_szse_record(record, stock_code)
            identity = _szse_record_identity(record)
            if identity in page_ids or identity in seen_ids:
                raise RuntimeError("SZSE pagination returned duplicate records")
            page_ids.add(identity)
            records.append(record)
        seen_ids.update(page_ids)
        if page * SZSE_PAGE_SIZE >= page_total:
            break
        page += 1
        if page > 100:
            raise RuntimeError("SZSE targeted pagination exceeded limit")
    if expected_total is None or len(seen_ids) != expected_total:
        raise RuntimeError("SZSE unique records do not match reported total")
    return records, expected_total, request_count


def _szse_record_identity(row: Mapping[str, object]) -> str:
    announcement_id = str(
        row.get("annId") or row.get("id") or ""
    ).strip()
    file_id = str(row.get("attachPath", "") or "").rsplit("/", 1)[-1]
    return f"{announcement_id}:{file_id}"


def _validate_szse_record(
    row: Mapping[str, object], stock_code: str
) -> None:
    announcement_id = str(
        row.get("annId") or row.get("id") or ""
    ).strip()
    required_values = {
        "announcement_id": announcement_id,
        "publishTime": str(row.get("publishTime", "") or "").strip(),
        "title": str(row.get("title", "") or "").strip(),
        "attachPath": str(row.get("attachPath", "") or "").strip(),
    }
    missing = [key for key, value in required_values.items() if not value]
    if missing:
        raise RuntimeError(f"SZSE record lacks required fields: {missing}")
    issuer_values: list[str] = []
    for key in ("secCode", "secCodeList", "stockCode", "securityCode"):
        if key not in row:
            continue
        value = row.get(key)
        if isinstance(value, list):
            issuer_values.extend(str(item) for item in value)
        else:
            issuer_values.extend(re.split(r"[,|\s]+", str(value or "")))
    issuer_codes = {
        value.strip().zfill(6)
        for value in issuer_values
        if value.strip()
    }
    if not issuer_codes:
        raise RuntimeError("SZSE record lacks a verifiable issuer code")
    if stock_code not in issuer_codes:
        raise RuntimeError(
            "SZSE record issuer does not match the requested issuer"
        )


def _dedupe_szse_records(records: list[dict]) -> list[dict]:
    unique: dict[str, dict] = {}
    for row in records:
        identity = _szse_record_identity(row)
        existing = unique.get(identity)
        if existing is not None:
            critical = (
                "annId", "id", "publishTime", "title", "attachPath"
            )
            if any(
                str(existing.get(key, "") or "").strip()
                != str(row.get(key, "") or "").strip()
                for key in critical
            ):
                raise RuntimeError(
                    "SZSE duplicate identity contains conflicting fields"
                )
            continue
        unique[identity] = row
    return list(unique.values())


def _normalise_records(
    source: str,
    stock_code: str,
    target_hints: str,
    records: list[dict],
) -> pd.DataFrame:
    rows: list[dict] = []
    for item in records:
        title = str(item.get("title", "") or "").strip()
        if not title:
            raise RuntimeError(f"{source} record has a blank title")
        if not is_direct_balance_title(title):
            continue
        if source == "SSE":
            source_id_base = str(
                item.get("ORG_BULLETIN_ID", "") or ""
            ).strip()
            relative_url = str(item.get("URL", "") or "").strip()
            file_id = relative_url.rsplit("/", 1)[-1]
            source_id = (
                f"{source_id_base}:{file_id}" if source_id_base else file_id
            )
            published = str(item.get("SSEDate", "") or "").strip()
            url = _absolute_url(SSE_STATIC_BASE, relative_url)
        else:
            source_id_base = str(
                item.get("annId") or item.get("id") or ""
            ).strip()
            relative_url = str(item.get("attachPath", "") or "").strip()
            file_id = relative_url.rsplit("/", 1)[-1]
            source_id = (
                f"{source_id_base}:{file_id}"
                if source_id_base else file_id
            )
            published = str(item.get("publishTime", "") or "").strip()
            url = _absolute_url(
                SZSE_ATTACHMENT_BASE, relative_url
            )
        stamp = pd.to_datetime(published, errors="coerce")
        if pd.isna(stamp) or not source_id or not url:
            raise RuntimeError(
                f"{source} relevant record lacks date, identity, or PDF URL"
            )
        precision = "DATE_ONLY" if stamp.time() == dt.time() else "TIMESTAMP"
        rows.append({
            "source": source,
            "source_announcement_id": source_id,
            "source_stock_code": stock_code,
            "announcement_time": stamp.strftime("%Y-%m-%d %H:%M:%S"),
            "announcement_date": stamp.date().isoformat(),
            "time_precision": precision,
            "announcement_title": title,
            "pdf_url": url,
            "target_bond_hints": target_hints,
            "query_version": QUERY_VERSION,
            "download_status": "",
            "download_url": "",
            "pdf_sha256": "",
            "text_chars": "",
            "parsed_at": "",
            "error": "",
        })
    return pd.DataFrame(rows, columns=METADATA_COLUMNS)


def is_direct_balance_title(title: object) -> bool:
    """Accept named-bond periodic titles while excluding price/start notices."""
    text = re.sub(r"<[^>]+>", "", str(title or "")).strip()
    if classify_balance_title(text) != "IGNORE":
        return True
    candidate = bool(re.search(
        r"(?:转债|可转换公司债券).*转股"
        r".*(?:结果|情况|股份变动)",
        text,
    ))
    excluded = bool(re.search(
        r"转股价格|开始转股|停止转股|恢复转股|暂停转股|"
        r"募集说明书|发行结果|持有人持有|质押|解除质押",
        text,
    ))
    return candidate and not excluded


def _merge_discovered_metadata(
    metadata: pd.DataFrame,
    accepted: pd.DataFrame,
) -> pd.DataFrame:
    """Refresh discovery fields without erasing prior download/parse evidence."""
    if accepted.empty:
        return metadata
    key_columns = ["source", "source_announcement_id"]
    refreshed = accepted.copy()
    previous = (
        metadata.loc[:, key_columns + DOWNLOAD_AUDIT_COLUMNS]
        .drop_duplicates(key_columns, keep="last")
        .set_index(key_columns)
    )
    for index, row in refreshed.iterrows():
        key = (row["source"], row["source_announcement_id"])
        if key not in previous.index:
            continue
        old_full = metadata.loc[
            metadata["source"].eq(key[0])
            & metadata["source_announcement_id"].eq(key[1])
        ].iloc[-1]
        unchanged = all(
            str(old_full[column] or "").strip()
            == str(row[column] or "").strip()
            for column in DISCOVERY_IDENTITY_COLUMNS
        )
        if not unchanged:
            continue
        old = previous.loc[key]
        for column in DOWNLOAD_AUDIT_COLUMNS:
            value = old[column]
            if pd.notna(value) and str(value).strip():
                refreshed.at[index, column] = value
    identities = pd.MultiIndex.from_frame(refreshed[key_columns])
    old_identities = pd.MultiIndex.from_frame(metadata[key_columns])
    retained = metadata.loc[~old_identities.isin(identities)].copy()
    return pd.concat([retained, refreshed], ignore_index=True)


def _replace_issuer_discovery_metadata(
    metadata: pd.DataFrame,
    accepted: pd.DataFrame,
    *,
    source: str,
    stock_code: str,
) -> pd.DataFrame:
    """Replace one current issuer result while retaining matching parse evidence."""
    refreshed = _merge_discovered_metadata(metadata, accepted)
    accepted_ids = set(accepted["source_announcement_id"].astype(str))
    issuer_current = (
        refreshed["source"].eq(source)
        & refreshed["source_stock_code"].astype(str).str.zfill(6).eq(
            str(stock_code).zfill(6)
        )
        & refreshed["query_version"].eq(QUERY_VERSION)
    )
    stale = issuer_current & ~refreshed["source_announcement_id"].astype(
        str
    ).isin(accepted_ids)
    return refreshed.loc[~stale].reset_index(drop=True)


def _discovery_manifest_sha256(frame: pd.DataFrame) -> str:
    columns = [
        column for column in METADATA_COLUMNS
        if column not in DOWNLOAD_AUDIT_COLUMNS
    ]
    work = frame.copy()
    for column in columns:
        if column not in work.columns:
            work[column] = ""
    return _frame_sha256(work[columns])


def _resumable_issuer_keys(
    statuses: pd.DataFrame,
    metadata: pd.DataFrame,
    *,
    start_date: str,
    end_date: str,
    sse_cache_manifest_sha256: str,
) -> set[tuple[str, str]]:
    """Resume only when current status, evidence files, and metadata all agree."""
    candidates = statuses.loc[
        statuses["status"].isin({"SUCCESS", "SUCCESS_EMPTY"})
        & statuses["query_version"].eq(QUERY_VERSION)
        & statuses["start_date"].eq(start_date)
        & statuses["end_date"].eq(end_date)
        & statuses["query_contract_sha256"].eq(QUERY_CONTRACT_SHA256)
    ].copy()
    completed: set[tuple[str, str]] = set()
    for row in candidates.itertuples(index=False):
        source = str(row.source)
        stock_code = str(row.stock_code).zfill(6)
        if source != "SSE":
            # SZSE responses are not yet persisted independently of metadata;
            # refetch rather than treating a status row as a response cache.
            continue
        if (
            not sse_cache_manifest_sha256
            or str(row.cache_version) != SSE_CACHE_VERSION
            or str(row.cache_manifest_sha256)
            != sse_cache_manifest_sha256
        ):
            continue
        issuer_metadata = metadata.loc[
            metadata["source"].eq(source)
            & metadata["source_stock_code"].astype(str).str.zfill(6).eq(
                stock_code
            )
            & metadata["query_version"].eq(QUERY_VERSION)
        ].copy()
        try:
            accepted = int(row.accepted_announcements or 0)
        except (TypeError, ValueError):
            continue
        if (
            len(issuer_metadata) != accepted
            or issuer_metadata.duplicated(
                ["source", "source_announcement_id"]
            ).any()
            or _discovery_manifest_sha256(issuer_metadata)
            != str(row.result_manifest_sha256)
        ):
            continue
        completed.add((source, stock_code))
    return completed


def discover(
    *,
    targets: pd.DataFrame,
    start_date: str,
    end_date: str,
    workers: int = 4,
    metadata_path: Path = METADATA_PATH,
    status_path: Path = QUERY_STATUS_PATH,
    _lock_held: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Query every missing issuer, retaining explicit empty and failure states."""
    if not _lock_held:
        lock_target = Path(metadata_path).parent / "exchange_direct_pipeline"
        with exclusive_artifact_lock(lock_target):
            return discover(
                targets=targets,
                start_date=start_date,
                end_date=end_date,
                workers=workers,
                metadata_path=metadata_path,
                status_path=status_path,
                _lock_held=True,
            )
    if workers <= 0:
        raise ValueError("workers must be positive")
    metadata = _read_csv(Path(metadata_path), METADATA_COLUMNS)
    statuses = _read_csv(Path(status_path), QUERY_STATUS_COLUMNS)
    sse_cache_manifest = _sse_cache_manifest_sha256(start_date, end_date)
    completed = _resumable_issuer_keys(
        statuses,
        metadata,
        start_date=start_date,
        end_date=end_date,
        sse_cache_manifest_sha256=sse_cache_manifest,
    )
    grouped = []
    for (source, stock_code), group in targets.groupby(
        ["source", "stock_code"], sort=True
    ):
        if (source, stock_code) in completed:
            continue
        hints = "|".join(sorted(set(group["bond_code"].astype(str))))
        grouped.append((source, stock_code, hints))

    def run_one(item: tuple[str, str, str]) -> dict:
        source, stock_code, hints = item
        try:
            records, total, request_count = _query_szse_issuer(
                stock_code, start_date, end_date
            )
            accepted = _normalise_records(
                source, stock_code, hints, records
            )
            return {
                "source": source,
                "stock_code": stock_code,
                "hints": hints,
                "total": total,
                "request_count": request_count,
                "accepted": accepted,
                "status": "SUCCESS" if total else "SUCCESS_EMPTY",
                "cache_version": "NO_PERSISTED_RESPONSE_V1",
                "cache_manifest_sha256": "",
                "error": "",
            }
        except Exception as exc:  # noqa: BLE001 - preserve issuer failure
            return {
                "source": source,
                "stock_code": stock_code,
                "hints": hints,
                "total": 0,
                "request_count": 0,
                "accepted": pd.DataFrame(columns=METADATA_COLUMNS),
                "status": "FAILED",
                "cache_version": "NO_PERSISTED_RESPONSE_V1",
                "cache_manifest_sha256": "",
                "error": f"{type(exc).__name__}: {exc}"[:500],
            }

    results: list[dict] = []
    sse_items = [item for item in grouped if item[0] == "SSE"]
    szse_items = [item for item in grouped if item[0] == "SZSE"]
    if sse_items:
        try:
            market_records, _, market_request_count = _query_sse_market(
                start_date, end_date
            )
            sse_cache_manifest = _sse_cache_manifest_sha256(
                start_date, end_date
            )
            if not sse_cache_manifest:
                raise RuntimeError(
                    "SSE v3 cache manifest is incomplete after discovery"
                )
            for item_index, (source, stock_code, hints) in enumerate(sse_items):
                issuer_records = [
                    row for row in market_records
                    if str(row.get("security_Code", "")).strip().zfill(6)
                    == stock_code
                ]
                accepted = _normalise_records(
                    source, stock_code, hints, issuer_records
                )
                results.append({
                    "source": source,
                    "stock_code": stock_code,
                    "hints": hints,
                    "total": len(issuer_records),
                    "request_count": (
                        market_request_count if item_index == 0 else 0
                    ),
                    "accepted": accepted,
                    "status": (
                        "SUCCESS" if issuer_records else "SUCCESS_EMPTY"
                    ),
                    "cache_version": SSE_CACHE_VERSION,
                    "cache_manifest_sha256": sse_cache_manifest,
                    "error": "",
                })
        except Exception as exc:  # noqa: BLE001 - fail every SSE target closed
            for source, stock_code, hints in sse_items:
                results.append({
                    "source": source,
                    "stock_code": stock_code,
                    "hints": hints,
                    "total": 0,
                    "request_count": 0,
                    "accepted": pd.DataFrame(columns=METADATA_COLUMNS),
                    "status": "FAILED",
                    "cache_version": SSE_CACHE_VERSION,
                    "cache_manifest_sha256": "",
                    "error": f"{type(exc).__name__}: {exc}"[:500],
                })
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(run_one, item) for item in szse_items]
        results.extend(future.result() for future in as_completed(futures))

    for result in results:
            key_mask = (
                statuses["source"].eq(result["source"])
                & statuses["stock_code"].eq(result["stock_code"])
                & statuses["query_version"].eq(QUERY_VERSION)
                & statuses["start_date"].eq(start_date)
                & statuses["end_date"].eq(end_date)
            )
            statuses = statuses.loc[~key_mask].copy()
            statuses = pd.concat([
                statuses,
                pd.DataFrame([{
                    "source": result["source"],
                    "stock_code": result["stock_code"],
                    "target_bond_hints": result["hints"],
                    "start_date": start_date,
                    "end_date": end_date,
                    "query_version": QUERY_VERSION,
                    "status": result["status"],
                    "response_total": result["total"],
                    "accepted_announcements": len(result["accepted"]),
                    "request_count": result["request_count"],
                    "cache_version": result["cache_version"],
                    "query_contract_sha256": QUERY_CONTRACT_SHA256,
                    "cache_manifest_sha256": result[
                        "cache_manifest_sha256"
                    ],
                    "result_manifest_sha256": (
                        _discovery_manifest_sha256(result["accepted"])
                    ),
                    "completed_at": pd.Timestamp.now(
                        tz="Asia/Shanghai"
                    ).isoformat(),
                    "error": result["error"],
                }]),
            ], ignore_index=True)
            accepted = result["accepted"]
            metadata = _replace_issuer_discovery_metadata(
                metadata,
                accepted,
                source=result["source"],
                stock_code=result["stock_code"],
            )
            _atomic_csv(metadata, Path(metadata_path))
            _atomic_csv(statuses, Path(status_path))
    return metadata, statuses


def _sse_download_candidates(url: str) -> list[str]:
    parsed = urlparse(url)
    candidates = [url]
    if parsed.netloc in {"static.sse.com.cn", "www.sse.com.cn"}:
        mirror = (
            "https://big5.sse.com.cn/site/cht/www.sse.com.cn"
            + parsed.path
        )
        if mirror not in candidates:
            if re.search(r"/(?:2018|2019)-\d{2}-\d{2}/", parsed.path):
                candidates.insert(0, mirror)
            else:
                candidates.append(mirror)
    return candidates


def _download_pdf(url: str, source: str) -> tuple[bytes, str]:
    referer = (
        "https://www.sse.com.cn/" if source == "SSE"
        else "https://www.szse.cn/"
    )
    candidates = _sse_download_candidates(url) if source == "SSE" else [url]
    last_error: Exception | None = None
    for candidate in candidates:
        request = Request(
            candidate,
            headers={
                "User-Agent": "Mozilla/5.0 (ConvertibleBondResearch/1.0)",
                "Referer": referer,
            },
        )
        for attempt in range(3):
            try:
                with urlopen(request, timeout=45) as response:  # noqa: S310
                    payload = response.read()
                if not payload.startswith(b"%PDF"):
                    raise RuntimeError("official attachment is not a PDF")
                return payload, candidate
            except (
                HTTPError, URLError, TimeoutError, OSError, RuntimeError
            ) as exc:
                last_error = exc
                if attempt < 2:
                    time.sleep(0.5 * (2 ** attempt))
    raise RuntimeError(f"official PDF download failed: {url}") from last_error


def _document_pdf_path(row: pd.Series, pdf_dir: Path) -> Path:
    source_id = str(row["source_announcement_id"])
    safe_id = source_id.replace(":", "_").replace("/", "_")
    return Path(pdf_dir) / f"{row['source']}_{safe_id}.pdf"


def _document_is_current(
    row: pd.Series,
    observations: pd.DataFrame,
    pdf_dir: Path,
) -> bool:
    if str(row.get("download_status", "")) != "PARSED":
        return False
    expected_hash = str(row.get("pdf_sha256", "") or "").strip()
    if not expected_hash:
        return False
    related = observations.loc[
        observations["source"].astype(str).eq(str(row["source"]))
        & observations["source_announcement_id"].astype(str).eq(
            str(row["source_announcement_id"])
        )
    ]
    if related.empty:
        return False
    if not related["parse_version"].astype(str).eq(PARSE_VERSION).all():
        return False
    if not related["pdf_sha256"].astype(str).eq(expected_hash).all():
        return False
    path = _document_pdf_path(row, Path(pdf_dir))
    if not path.exists() or path.stat().st_size == 0:
        return False
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest() == expected_hash
    except OSError:
        return False


def parse_documents(
    *,
    metadata_path: Path = METADATA_PATH,
    observations_path: Path = OBSERVATIONS_PATH,
    pdf_dir: Path = PDF_DIR,
    workers: int = 4,
    _lock_held: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Download and parse direct-exchange documents without main-cache writes."""
    if not _lock_held:
        lock_target = Path(metadata_path).parent / "exchange_direct_pipeline"
        with exclusive_artifact_lock(lock_target):
            return parse_documents(
                metadata_path=metadata_path,
                observations_path=observations_path,
                pdf_dir=pdf_dir,
                workers=workers,
                _lock_held=True,
            )
    metadata = _read_csv(Path(metadata_path), METADATA_COLUMNS)
    observations = _read_csv(Path(observations_path), OBSERVATION_COLUMNS)
    Path(pdf_dir).mkdir(parents=True, exist_ok=True)
    current_version = metadata["query_version"].eq(QUERY_VERSION)
    current = pd.Series(True, index=metadata.index, dtype=bool)
    current.loc[current_version] = metadata.loc[current_version].apply(
        lambda row: _document_is_current(
            row, observations, Path(pdf_dir)
        ),
        axis=1,
    ).astype(bool)
    pending = metadata.loc[~current].copy()

    def parse_one(index: int, row: pd.Series) -> dict:
        source_id = str(row["source_announcement_id"])
        path = _document_pdf_path(row, Path(pdf_dir))
        try:
            payload = path.read_bytes() if path.exists() else b""
            download_url = str(row.get("download_url", "") or row["pdf_url"])
            expected_hash = str(row.get("pdf_sha256", "") or "").strip()
            if payload.startswith(b"%PDF") and not expected_hash:
                actual_hash = hashlib.sha256(payload).hexdigest()
                evidence = path.with_suffix(
                    f".unverified_{actual_hash[:12]}.pdf"
                )
                if not evidence.exists():
                    evidence.write_bytes(payload)
                payload = b""
            elif payload.startswith(b"%PDF") and expected_hash:
                actual_hash = hashlib.sha256(payload).hexdigest()
                if actual_hash != expected_hash:
                    evidence = path.with_suffix(
                        f".hash_mismatch_{actual_hash[:12]}.pdf"
                    )
                    if not evidence.exists():
                        evidence.write_bytes(payload)
                    payload = b""
            if not payload.startswith(b"%PDF"):
                payload, download_url = _download_pdf(
                    str(row["pdf_url"]), str(row["source"])
                )
                tmp = path.with_suffix(".pdf.tmp")
                try:
                    tmp.write_bytes(payload)
                    tmp.replace(path)
                finally:
                    tmp.unlink(missing_ok=True)
            digest = hashlib.sha256(payload).hexdigest()
            text = _extract_pdf_text(payload)
            meta = pd.Series({
                "source": row["source"],
                "announcement_id": source_id,
                "source_stock_code": row["source_stock_code"],
                "announcement_time": row["announcement_time"],
                "announcement_date": row["announcement_date"],
                "time_precision": row["time_precision"],
                "announcement_title": row["announcement_title"],
                "document_type": "PERIODIC_CONVERSION",
                "pdf_url": download_url,
                "pdf_sha256": digest,
            })
            parsed = extract_balance_observations(text, meta)
            return {
                "index": index,
                "id": source_id,
                "source": str(row["source"]),
                "digest": digest,
                "download_url": download_url,
                "text_chars": len(text),
                "parsed": parsed,
                "status": "PARSED",
                "error": "",
            }
        except Exception as exc:  # noqa: BLE001 - preserve document failure
            return {
                "index": index,
                "id": source_id,
                "source": str(row["source"]),
                "digest": "",
                "download_url": "",
                "text_chars": 0,
                "parsed": None,
                "status": "FAILED",
                "error": f"{type(exc).__name__}: {exc}"[:500],
            }

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [
            pool.submit(parse_one, index, row)
            for index, row in pending.iterrows()
        ]
        uncheckpointed = 0
        for future in as_completed(futures):
            result = future.result()
            index = result["index"]
            if result["status"] == "PARSED":
                observations = observations.loc[
                    ~(
                        observations["source"].astype(str).eq(result["source"])
                        & observations["source_announcement_id"].astype(str).eq(
                            result["id"]
                        )
                    )
                ].copy()
                parsed = result["parsed"].copy().where(
                    pd.notna(result["parsed"]), ""
                )
                observations = (
                    parsed.reset_index(drop=True)
                    if observations.empty
                    else pd.concat(
                        [observations, parsed], ignore_index=True
                    )
                )
                metadata.loc[index, [
                    "download_status", "download_url", "pdf_sha256", "text_chars",
                    "parsed_at", "error",
                ]] = [
                    "PARSED", result["download_url"], result["digest"],
                    str(result["text_chars"]),
                    pd.Timestamp.now(tz="Asia/Shanghai").isoformat(), "",
                ]
            else:
                metadata.loc[index, [
                    "download_status", "parsed_at", "error",
                ]] = [
                    "FAILED", pd.Timestamp.now(
                        tz="Asia/Shanghai"
                    ).isoformat(), result["error"],
                ]
            uncheckpointed += 1
            if uncheckpointed >= 25:
                _atomic_csv(observations, Path(observations_path))
                _atomic_csv(metadata, Path(metadata_path))
                uncheckpointed = 0
        if uncheckpointed:
            _atomic_csv(observations, Path(observations_path))
            _atomic_csv(metadata, Path(metadata_path))
    return metadata, observations


def validated_observation_view(
    metadata: pd.DataFrame,
    observations: pd.DataFrame,
) -> tuple[pd.DataFrame, dict]:
    """Keep only observations proven to come from the current PDF evidence."""
    meta = metadata.copy()
    obs = observations.copy()
    for column in METADATA_COLUMNS:
        if column not in meta.columns:
            meta[column] = ""
    for column in OBSERVATION_COLUMNS:
        if column not in obs.columns:
            obs[column] = ""
    key_columns = ["source", "source_announcement_id"]
    duplicate_metadata = meta.duplicated(key_columns, keep=False)
    unique_meta = meta.loc[~duplicate_metadata].copy()
    obs = obs.reset_index(drop=True)
    obs["_observation_row"] = obs.index
    linked = obs.merge(
        unique_meta[[
            "source", "source_announcement_id", "source_stock_code",
            "download_status", "pdf_sha256",
        ]],
        on=key_columns,
        how="inner",
        validate="many_to_one",
        suffixes=("", "_metadata"),
    )
    observation_stock = (
        linked["source_stock_code"].astype(str).str.strip().str.zfill(6)
    )
    metadata_stock = (
        linked["source_stock_code_metadata"]
        .astype(str).str.strip().str.zfill(6)
    )
    observation_hash = linked["pdf_sha256"].astype(str).str.strip()
    metadata_hash = linked["pdf_sha256_metadata"].astype(str).str.strip()
    effective_date = pd.to_datetime(
        linked["effective_date"], errors="coerce"
    )
    first_public_at = pd.to_datetime(
        linked["first_public_at"], errors="coerce"
    )
    balance = pd.to_numeric(
        linked["outstanding_balance_yuan"], errors="coerce"
    )
    source_identity = (
        linked["source"].astype(str).str.strip().ne("")
        & linked["source_announcement_id"].astype(str).str.strip().ne("")
    )
    bond_code = linked["bond_code"].astype(str).str.strip().str.zfill(6)
    structure_valid = (
        source_identity
        & observation_stock.str.fullmatch(r"\d{6}", na=False)
        & bond_code.str.fullmatch(r"\d{6}", na=False)
        & bond_code.str.startswith(CB_CODE_PREFIXES)
        & effective_date.notna()
        & first_public_at.notna()
        & effective_date.le(first_public_at.dt.normalize())
        & balance.notna()
        & balance.gt(0)
        & linked["revision_version"].astype(str).str.strip().ne("")
        & observation_hash.str.fullmatch(r"[0-9a-fA-F]{64}", na=False)
    )
    valid = (
        linked["download_status"].eq("PARSED")
        & metadata_hash.ne("")
        & observation_hash.eq(metadata_hash)
        & observation_stock.eq(metadata_stock)
        & linked["parse_version"].astype(str).eq(PARSE_VERSION)
        & structure_valid
    )
    valid_rows = linked.loc[valid, "_observation_row"].astype(int).tolist()
    validated = (
        obs.iloc[valid_rows]
        .drop(columns=["_observation_row"], errors="ignore")
        .copy()
        .reset_index(drop=True)
    )
    summary = {
        "metadata_duplicate_identity_rows": int(duplicate_metadata.sum()),
        "raw_observation_rows": int(len(observations)),
        "linked_observation_rows": int(len(linked)),
        "validated_observation_rows": int(valid.sum()),
        "invalid_linked_observation_rows": int((~valid).sum()),
        "invalid_structure_observation_rows": int((~structure_valid).sum()),
        "orphan_observation_rows": int(len(observations) - len(linked)),
    }
    return validated, summary


def classify_missing_targets(
    targets: pd.DataFrame,
    statuses: pd.DataFrame,
    observations: pd.DataFrame,
    *,
    as_of: str,
    metadata: pd.DataFrame | None = None,
) -> pd.DataFrame:
    """Explain every unfilled target without treating absence as usable data."""
    target_work = targets.copy()
    target_work["bond_code"] = (
        target_work["bond_code"].astype(str).str.strip().str.zfill(6)
    )
    target_identities = set(
        target_work[["source", "stock_code", "bond_code"]]
        .fillna("").astype(str)
        .assign(
            stock_code=lambda frame: frame["stock_code"].str.zfill(6),
            bond_code=lambda frame: frame["bond_code"].str.zfill(6),
        )
        .itertuples(index=False, name=None)
    )
    observation_identities = observations[
        ["source", "source_stock_code", "bond_code"]
    ].fillna("").astype(str).assign(
        source_stock_code=lambda frame: frame[
            "source_stock_code"
        ].str.zfill(6),
        bond_code=lambda frame: frame["bond_code"].str.zfill(6),
    )
    exact_target_observation = pd.Series(
        list(observation_identities.itertuples(index=False, name=None)),
        index=observations.index,
    ).isin(target_identities)
    parsed_codes = set(
        observations.loc[
            observations["parse_status"].eq("PARSED")
            & exact_target_observation,
            "bond_code",
        ].astype(str).str.strip().str.zfill(6)
    )
    missing = target_work.loc[
        ~target_work["bond_code"].isin(parsed_codes)
    ].copy()
    current_status = statuses.loc[
        statuses["query_version"].eq(QUERY_VERSION)
    ].sort_values("completed_at", kind="mergesort").drop_duplicates(
        ["source", "stock_code"], keep="last"
    )
    status_lookup = {
        (str(row.source), str(row.stock_code).zfill(6)): row
        for row in current_status.itertuples(index=False)
    }
    obs = observations.copy()
    obs["source_stock_code"] = (
        obs["source_stock_code"].astype(str).str.strip().str.zfill(6)
    )
    obs["bond_code"] = (
        obs["bond_code"].astype(str).str.strip().str.zfill(6)
    )
    documents = (
        pd.DataFrame(columns=METADATA_COLUMNS)
        if metadata is None else metadata.copy()
    )
    for column in METADATA_COLUMNS:
        if column not in documents.columns:
            documents[column] = ""
    documents["source_stock_code"] = (
        documents["source_stock_code"].astype(str).str.strip().str.zfill(6)
    )
    documents = documents.loc[
        documents["query_version"].eq(QUERY_VERSION)
    ].copy()
    as_of_ts = pd.Timestamp(as_of)
    prior_quarter_end = as_of_ts.to_period("Q").start_time - pd.Timedelta(days=1)
    rows: list[dict] = []
    for item in missing.itertuples(index=False):
        source = str(item.source)
        stock_code = str(item.stock_code).zfill(6)
        bond_code = str(item.bond_code).zfill(6)
        status = status_lookup.get((source, stock_code))
        issuer_obs = obs.loc[
            obs["source"].eq(source)
            & obs["source_stock_code"].eq(stock_code)
        ]
        issuer_documents = documents.loc[
            documents["source"].eq(source)
            & documents["source_stock_code"].eq(stock_code)
        ]
        issuer_document_statuses = sorted(set(
            issuer_documents["download_status"].replace("", "PENDING")
            .astype(str)
        ))
        exact_review = issuer_obs.loc[
            issuer_obs["bond_code"].eq(bond_code)
            & ~issuer_obs["parse_status"].eq("PARSED")
        ]
        issuer_parsed_codes = sorted(set(
            issuer_obs.loc[
                issuer_obs["parse_status"].eq("PARSED"), "bond_code"
            ].replace("000000", "").loc[lambda value: value.ne("")]
        ))
        issuer_review_statuses = sorted(set(
            issuer_obs.loc[
                ~issuer_obs["parse_status"].eq("PARSED"), "parse_status"
            ].astype(str)
        ))
        conv_start = pd.to_datetime(
            getattr(item, "conv_start_date", ""), errors="coerce"
        )
        last_trade = pd.to_datetime(
            getattr(item, "last_trade_date", ""), errors="coerce"
        )
        query_status = str(getattr(status, "status", "MISSING"))
        accepted = int(getattr(status, "accepted_announcements", 0) or 0)
        if query_status == "FAILED":
            classification = "BLOCKED_QUERY_FAILED"
            reason = "官方发行人查询未闭合"
        elif issuer_documents["download_status"].eq("FAILED").any():
            classification = "BLOCKED_DOCUMENT_DOWNLOAD_FAILED"
            reason = "公告已命中，但至少一份官方附件下载失败"
        elif (
            not issuer_documents.empty
            and not issuer_documents["download_status"].eq("PARSED").all()
        ):
            classification = "PENDING_DOCUMENT_PROCESSING"
            reason = "公告已命中，但下载或解析流程尚未完成"
        elif not exact_review.empty:
            classification = "REVIEW_UNRESOLVED_EXACT_CODE"
            reason = "存在目标券文件，但解析状态仍需复核"
        elif pd.notna(conv_start) and conv_start > prior_quarter_end:
            classification = "WAIT_FIRST_PERIODIC_DISCLOSURE"
            reason = (
                "转股起始日晚于最近已完成季末，尚未产生首份季度余额公告"
            )
        elif (
            pd.notna(conv_start)
            and pd.notna(last_trade)
            and last_trade <= conv_start.to_period("Q").end_time.normalize()
        ):
            classification = "BLOCKED_SHORT_LIVED_BEFORE_FIRST_QUARTER_END"
            reason = "转股期在首个季度结束前终止，可能不存在周期余额公告"
        elif issuer_parsed_codes:
            classification = "BLOCKED_ISSUER_DOCUMENTS_NO_EXACT_TARGET_CODE"
            reason = "同发行人公告只解析到其他代转债，不允许跨代码映射"
        elif issuer_review_statuses:
            classification = "REVIEW_ISSUER_DOCUMENT_UNRESOLVED"
            reason = "同发行人存在未解析文件，尚不能确认属于目标券"
        elif query_status == "SUCCESS_EMPTY":
            classification = "BLOCKED_OFFICIAL_QUERY_EMPTY"
            reason = "官方接口完成查询，但没有命中周期余额公告"
        else:
            classification = "BLOCKED_NO_EXACT_PARSED_RECORD"
            reason = "官方查询闭合，但没有目标券的可靠解析记录"
        rows.append({
            "bond_code": bond_code,
            "bond_name": str(getattr(item, "bond_name", "")),
            "stock_code": stock_code,
            "source": source,
            "conv_start_date": (
                conv_start.date().isoformat() if pd.notna(conv_start) else ""
            ),
            "last_trade_date": (
                last_trade.date().isoformat() if pd.notna(last_trade) else ""
            ),
            "query_status": query_status,
            "accepted_announcements": accepted,
            "issuer_document_statuses": "|".join(
                issuer_document_statuses
            ),
            "issuer_parsed_codes": "|".join(issuer_parsed_codes),
            "issuer_review_statuses": "|".join(issuer_review_statuses),
            "classification": classification,
            "reason": reason,
        })
    return pd.DataFrame(
        rows, columns=MISSING_CLASSIFICATION_COLUMNS
    ).sort_values("bond_code").reset_index(drop=True)


def audit(
    targets: pd.DataFrame,
    metadata: pd.DataFrame,
    statuses: pd.DataFrame,
    observations: pd.DataFrame,
    *,
    path: Path = AUDIT_PATH,
    missing_path: Path = MISSING_CLASSIFICATION_PATH,
    pdf_dir: Path = PDF_DIR,
    start_date: str | None = None,
    as_of: str | None = None,
    _lock_held: bool = False,
    _sse_cache_manifest_override: str | None = None,
) -> dict:
    if not _lock_held:
        lock_target = Path(path).parent / "exchange_direct_pipeline"
        with exclusive_artifact_lock(lock_target):
            return audit(
                targets,
                metadata,
                statuses,
                observations,
                path=path,
                missing_path=missing_path,
                pdf_dir=pdf_dir,
                start_date=start_date,
                as_of=as_of,
                _lock_held=True,
                _sse_cache_manifest_override=_sse_cache_manifest_override,
            )
    version_statuses = statuses.loc[
        statuses["query_version"].eq(QUERY_VERSION)
    ].copy()
    if start_date is None:
        starts = version_statuses["start_date"].dropna().astype(str).unique()
        if len(starts) != 1:
            raise ValueError("audit requires an unambiguous start_date")
        start_date = str(starts[0])
    if as_of is None:
        ends = version_statuses["end_date"].dropna().astype(str).unique()
        if len(ends) != 1:
            raise ValueError("audit requires an unambiguous as_of")
        as_of = str(ends[0])
    statuses = version_statuses.loc[
        version_statuses["start_date"].eq(start_date)
        & version_statuses["end_date"].eq(as_of)
    ].copy()
    target_codes = set(targets["bond_code"].astype(str).str.zfill(6))
    status_counts = statuses["status"].value_counts().to_dict()
    target_issuer_keys = set(
        targets[["source", "stock_code"]].astype(str)
        .assign(stock_code=lambda frame: frame["stock_code"].str.zfill(6))
        .itertuples(index=False, name=None)
    )
    status_keys_series = statuses[["source", "stock_code"]].astype(str)
    status_keys_series["stock_code"] = status_keys_series["stock_code"].str.zfill(6)
    status_issuer_keys = set(
        status_keys_series.itertuples(index=False, name=None)
    )
    duplicate_status_keys = int(status_keys_series.duplicated().sum())
    metadata_work = metadata.copy()
    metadata_work["source_stock_code"] = (
        metadata_work["source_stock_code"].astype(str).str.zfill(6)
    )
    metadata_keys = pd.MultiIndex.from_frame(
        metadata_work[["source", "source_stock_code"]]
    )
    target_issuer_index = (
        pd.MultiIndex.from_tuples(
            sorted(target_issuer_keys),
            names=["source", "stock_code"],
        )
        if target_issuer_keys
        else pd.MultiIndex.from_arrays(
            [[], []], names=["source", "stock_code"]
        )
    )
    relevant_metadata = metadata_work.loc[
        metadata_work["query_version"].eq(QUERY_VERSION)
        & metadata_keys.isin(target_issuer_index)
    ].copy()
    validated_observations, linkage = validated_observation_view(
        relevant_metadata, observations
    )
    parsed = validated_observations.loc[
        validated_observations["parse_status"].eq("PARSED")
    ].copy()
    unresolved_observations = validated_observations.loc[
        ~validated_observations["parse_status"].eq("PARSED")
    ].copy()
    target_identities = set(
        targets[["source", "stock_code", "bond_code"]]
        .fillna("").astype(str)
        .assign(
            stock_code=lambda frame: frame["stock_code"].str.zfill(6),
            bond_code=lambda frame: frame["bond_code"].str.zfill(6),
        )
        .itertuples(index=False, name=None)
    )
    parsed_identity = parsed[
        ["source", "source_stock_code", "bond_code"]
    ].fillna("").astype(str).assign(
        source_stock_code=lambda frame: frame[
            "source_stock_code"
        ].str.zfill(6),
        bond_code=lambda frame: frame["bond_code"].str.zfill(6),
    )
    exact_parsed = pd.Series(
        list(parsed_identity.itertuples(index=False, name=None)),
        index=parsed.index,
    ).isin(target_identities)
    parsed_codes = set(
        parsed.loc[exact_parsed, "bond_code"].astype(str).str.zfill(6)
    )
    parse_counts = (
        validated_observations["parse_status"].value_counts().to_dict()
    )
    missing_classification = classify_missing_targets(
        targets, statuses, validated_observations,
        as_of=as_of, metadata=relevant_metadata,
    )
    classification_counts = (
        missing_classification["classification"].value_counts().to_dict()
        if not missing_classification.empty else {}
    )
    blocking_missing = missing_classification.loc[
        ~missing_classification["classification"].eq(
            "WAIT_FIRST_PERIODIC_DISCLOSURE"
        )
    ].copy()
    expected_by_issuer = {
        (str(row.source), str(row.stock_code).zfill(6)): int(
            row.accepted_announcements or 0
        )
        for row in statuses.itertuples(index=False)
    }
    actual_by_issuer = relevant_metadata.groupby(
        ["source", "source_stock_code"]
    )["source_announcement_id"].nunique().to_dict()
    metadata_count_matches_status = all(
        actual_by_issuer.get(key, 0) == expected
        for key, expected in expected_by_issuer.items()
    )
    current_sse_cache_manifest = (
        _sse_cache_manifest_override
        if _sse_cache_manifest_override is not None
        else _sse_cache_manifest_sha256(start_date, as_of)
    )
    status_contract_rows: list[bool] = []
    for row in statuses.itertuples(index=False):
        source = str(row.source)
        stock_code = str(row.stock_code).zfill(6)
        issuer_metadata = relevant_metadata.loc[
            relevant_metadata["source"].eq(source)
            & relevant_metadata["source_stock_code"].eq(stock_code)
        ]
        contract_ok = bool(
            str(row.query_contract_sha256) == QUERY_CONTRACT_SHA256
            and str(row.result_manifest_sha256)
            == _discovery_manifest_sha256(issuer_metadata)
        )
        if source == "SSE":
            contract_ok = bool(
                contract_ok
                and current_sse_cache_manifest
                and str(row.cache_version) == SSE_CACHE_VERSION
                and str(row.cache_manifest_sha256)
                == current_sse_cache_manifest
            )
        elif source == "SZSE":
            contract_ok = bool(
                contract_ok
                and str(row.cache_version) == "NO_PERSISTED_RESPONSE_V1"
                and not str(row.cache_manifest_sha256)
            )
        else:
            contract_ok = False
        status_contract_rows.append(contract_ok)
    query_provenance_complete = all(status_contract_rows)

    identity_columns = [
        "source", "source_announcement_id", "bond_code",
        "effective_date", "revision_version",
    ]
    identity_work = validated_observations.copy()
    identity_work["effective_date"] = pd.to_datetime(
        identity_work["effective_date"], errors="coerce", format="mixed"
    ).dt.strftime("%Y-%m-%d")
    identity_work["outstanding_balance_yuan"] = pd.to_numeric(
        identity_work["outstanding_balance_yuan"], errors="coerce"
    )
    duplicate_observation_identity_rows = int(
        identity_work.duplicated(identity_columns, keep=False).sum()
    )
    conflicting_observation_identity_groups = int(
        identity_work.groupby(identity_columns, dropna=False)[
            "outstanding_balance_yuan"
        ].nunique(dropna=False).gt(1).sum()
    )
    if relevant_metadata.empty:
        current_documents = pd.Series(
            dtype=bool, index=relevant_metadata.index
        )
    else:
        current_documents = relevant_metadata.apply(
            lambda row: _document_is_current(
                row, observations, Path(pdf_dir)
            ),
            axis=1,
        ).astype(bool)
    pending_documents = relevant_metadata.loc[~current_documents]
    query_gate_pass = bool(
        target_issuer_keys == status_issuer_keys
        and duplicate_status_keys == 0
        and len(statuses) == len(target_issuer_keys)
        and statuses["status"].isin({"SUCCESS", "SUCCESS_EMPTY"}).all()
        and metadata_count_matches_status
        and linkage["metadata_duplicate_identity_rows"] == 0
        and query_provenance_complete
    )
    result = {
        "generated_at": pd.Timestamp.now(tz="Asia/Shanghai").isoformat(),
        "audit_version": AUDIT_VERSION,
        "query_version": QUERY_VERSION,
        "parse_version": PARSE_VERSION,
        "start_date": start_date,
        "end_date": as_of,
        "target_bonds": len(target_codes),
        "target_issuers": int(
            targets[["source", "stock_code"]].drop_duplicates().shape[0]
        ),
        "announcement_count": int(len(relevant_metadata)),
        "all_version_announcement_count": int(len(metadata)),
        "query_status_counts": {
            str(key): int(value) for key, value in status_counts.items()
        },
        "observation_status_counts": {
            str(key): int(value) for key, value in parse_counts.items()
        },
        "observation_linkage": linkage,
        "parsed_target_bonds": len(target_codes.intersection(parsed_codes)),
        "still_missing_target_codes": sorted(target_codes - parsed_codes),
        "missing_target_classification_counts": {
            str(key): int(value)
            for key, value in classification_counts.items()
        },
        "target_issuer_status_complete": target_issuer_keys == status_issuer_keys,
        "missing_issuer_status_keys": sorted(
            f"{source}:{code}"
            for source, code in target_issuer_keys - status_issuer_keys
        ),
        "unexpected_issuer_status_keys": sorted(
            f"{source}:{code}"
            for source, code in status_issuer_keys - target_issuer_keys
        ),
        "duplicate_issuer_status_rows": duplicate_status_keys,
        "metadata_count_matches_status": metadata_count_matches_status,
        "query_contract_sha256": QUERY_CONTRACT_SHA256,
        "sse_cache_version": SSE_CACHE_VERSION,
        "sse_cache_manifest_sha256": current_sse_cache_manifest,
        "query_provenance_complete": query_provenance_complete,
        "duplicate_observation_identity_rows": (
            duplicate_observation_identity_rows
        ),
        "conflicting_observation_identity_groups": (
            conflicting_observation_identity_groups
        ),
        "pending_document_count": int(len(pending_documents)),
        "unresolved_observation_count": int(len(unresolved_observations)),
        "blocking_missing_target_count": int(len(blocking_missing)),
        "blocking_missing_targets": blocking_missing[
            ["bond_code", "source", "stock_code", "classification", "reason"]
        ].head(100).to_dict("records"),
        "target_coverage_gate": len(blocking_missing) == 0,
        "query_gate_pass": query_gate_pass,
        "failed_queries": statuses.loc[
            statuses["status"].eq("FAILED")
        ].to_dict("records"),
        "failed_documents": relevant_metadata.loc[
            relevant_metadata["download_status"].eq("FAILED")
        ][[
            "source", "source_announcement_id", "source_stock_code",
            "announcement_title", "pdf_url", "error",
        ]].to_dict("records"),
        "pending_documents": pending_documents[[
            "source", "source_announcement_id", "source_stock_code",
            "announcement_title", "download_status", "error",
        ]].head(100).to_dict("records"),
        "unresolved_observations": unresolved_observations[[
            "source", "source_announcement_id", "source_stock_code",
            "bond_code", "effective_date", "parse_status",
            "announcement_title",
        ]].head(100).to_dict("records"),
        "input_fingerprint": {
            "targets_sha256": _frame_sha256(targets),
            "metadata_sha256": _frame_sha256(relevant_metadata),
            "query_status_sha256": _frame_sha256(statuses),
            "observations_sha256": _frame_sha256(observations),
        },
    }
    result["data_gate_pass"] = (
        result["query_gate_pass"]
        and result["pending_document_count"] == 0
        and result["unresolved_observation_count"] == 0
        and linkage["invalid_linked_observation_rows"] == 0
        and result["target_coverage_gate"]
        and result["duplicate_observation_identity_rows"] == 0
        and result["conflicting_observation_identity_groups"] == 0
    )
    _atomic_csv(missing_classification, Path(missing_path))
    _atomic_json(result, Path(path))
    return result


def _run_pipeline(args: argparse.Namespace) -> dict:
    universe = pd.read_csv(UNIVERSE_PATH, dtype={"bond_code": str})
    composite = _load_pre_direct_coverage()
    legacy = pd.read_csv(
        SZSE_LEGACY_BALANCE_PATH, dtype={"bond_code": str}
    )
    targets = _historical_missing_targets(
        universe,
        composite,
        legacy,
        daily_dir=CB_DAILY_DIR,
        as_of=args.end,
        panel_start=args.start,
    )
    metadata = _read_csv(METADATA_PATH, METADATA_COLUMNS)
    statuses = _read_csv(QUERY_STATUS_PATH, QUERY_STATUS_COLUMNS)
    observations = _read_csv(OBSERVATIONS_PATH, OBSERVATION_COLUMNS)
    if args.stage in {"discover", "all"}:
        metadata, statuses = discover(
            targets=targets,
            start_date=args.start,
            end_date=args.end,
            workers=args.workers,
            _lock_held=True,
        )
    if args.stage in {"parse", "all"}:
        metadata, observations = parse_documents(
            workers=args.workers, _lock_held=True
        )
    result = audit(
        targets, metadata, statuses, observations,
        start_date=args.start, as_of=args.end,
        _lock_held=True,
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="定向抓取交易所官方转债余额公告"
    )
    parser.add_argument(
        "--stage", choices=("discover", "parse", "audit", "all"),
        default="all",
    )
    parser.add_argument("--start", default="2018-09-04")
    parser.add_argument("--end", default="2026-08-03")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    with exclusive_artifact_lock(PIPELINE_LOCK_TARGET):
        result = _run_pipeline(args)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
