"""Audit cross-source balance anomalies without changing the source databases."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Iterable

import pandas as pd

from src.config import DATA_DIR
from src.data.fetch_szse_legacy_balance import (
    _canonical_payload,
    _payload_rows,
    _verified_snapshot,
    fetch_history,
    normalize_payload,
    trading_dates,
)
from src.data.file_lock import exclusive_artifact_lock

BALANCE_DIR = DATA_DIR / "balance_history"
OUTPUT_DIR = BALANCE_DIR / "anomaly_audit"
OBSERVATIONS_PATH = (
    BALANCE_DIR / "balance_observations_research_eligible.csv"
)
CONVERSION_PATH = BALANCE_DIR / "szse_conversion_daily.csv"
ACTION_PATH = DATA_DIR / "redemption" / "corporate_action_history.csv"
BALANCE_PDF_DIR = BALANCE_DIR / "pdf"
RETRY_DIR = OUTPUT_DIR / "missing_date_retry"
SUPPLEMENTAL_EVIDENCE_PATH = OUTPUT_DIR / "supplemental_evidence.csv"
BENCHMARK_PATH = DATA_DIR / "benchmark_cbond_index.csv"
LEGACY_MANIFEST_PATH = BALANCE_DIR / "szse_legacy_manifest.csv"
LEGACY_AUDIT_PATH = BALANCE_DIR / "szse_legacy_balance_audit.json"
CNINFO_COVERAGE_PATH = BALANCE_DIR / "cninfo_balance_coverage.json"
FACTOR_INPUT_PATH = BALANCE_DIR / "balance_observations_factor_input.csv"
SUMMARY_PATH = OUTPUT_DIR / "summary.json"
ANOMALY_AUDIT_VERSION = "balance_anomaly_audit_v2"

MISSING_DATES = ("2019-10-28", "2022-12-16")
SZSE_HISTORY_START = "2023-01-05"
DEFAULT_TOLERANCE_YUAN = 100.0
ACTION_LOOKBACK_DAYS = 15
ACTION_LOOKAHEAD_DAYS = 15

RECONCILIATION_COLUMNS = [
    "interval_id",
    "bond_code",
    "previous_effective_date",
    "effective_date",
    "previous_balance_yuan",
    "outstanding_balance_yuan",
    "cninfo_balance_decrease_yuan",
    "szse_converted_face_yuan",
    "residual_other_reduction_yuan",
    "absolute_residual_yuan",
    "previous_source_announcement_id",
    "source_announcement_id",
    "previous_first_public_at",
    "first_public_at",
    "next_first_public_at",
    "announcement_title",
    "source_excerpt",
    "pdf_url",
    "pdf_sha256",
]

EVIDENCE_COLUMNS = [
    "evidence_id",
    "interval_id",
    "bond_code",
    "event_category",
    "evidence_source",
    "evidence_level",
    "amount_match",
    "evidence_amount_yuan",
    "matched_unit",
    "source_announcement_id",
    "evidence_date",
    "evidence_title",
    "source_url",
    "local_path",
    "source_sha256",
    "fetch_status",
    "fetch_error",
    "evidence_excerpt",
]

SUPPLEMENTAL_COLUMNS = [
    "interval_id",
    "event_category",
    "evidence_level",
    "evidence_amount_yuan",
    "source_announcement_id",
    "evidence_date",
    "evidence_title",
    "source_url",
    "local_path",
    "source_sha256",
    "evidence_excerpt",
]

EVENT_KEYWORDS = {
    "PUTBACK": ("回售",),
    "REDEMPTION": ("提前赎回", "赎回"),
    "MATURITY": ("到期兑付", "到期赎回", "到期清偿"),
    "CANCELLATION": (
        "债券清偿",
        "可转债清偿",
        "可转换公司债券清偿",
        "减资提前清偿",
        "债券注销",
        "可转债注销",
        "注销摘牌",
    ),
    "RESTRUCTURING": ("重整计划", "债权清偿"),
    "REVISION": ("更正公告", "修订公告", "更正", "修订"),
}

ACTION_CATEGORY = {
    "OFFICIAL_PUT": "PUTBACK",
    "OFFICIAL_REDEEM": "REDEMPTION",
    "OFFICIAL_MATURITY_REDEMPTION": "MATURITY",
}


def _atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    frame.to_csv(temp, index=False, encoding="utf-8-sig")
    temp.replace(path)


def _atomic_json(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, default=str),
        encoding="utf-8",
    )
    temp.replace(path)


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _clean_code(series: pd.Series) -> pd.Series:
    return series.astype(str).str.strip().str.zfill(6)


def _require_columns(
    frame: pd.DataFrame,
    required: Iterable[str],
    *,
    label: str,
) -> None:
    missing = sorted(set(required).difference(frame.columns))
    if missing:
        raise ValueError(f"{label} missing columns: {missing}")


def build_reconciliation_intervals(
    observations: pd.DataFrame,
    conversion_daily: pd.DataFrame,
    *,
    history_start: str = SZSE_HISTORY_START,
) -> pd.DataFrame:
    """Reproduce every comparable CNINFO/SZSE interval as a data table."""
    _require_columns(
        observations,
        {
            "parse_status",
            "bond_code",
            "effective_date",
            "first_public_at",
            "outstanding_balance_yuan",
            "source_announcement_id",
            "announcement_title",
        },
        label="observations",
    )
    _require_columns(
        conversion_daily,
        {
            "bond_code",
            "conversion_date",
            "cumulative_converted_face_yuan",
        },
        label="conversion_daily",
    )

    left = observations.loc[
        observations["parse_status"].eq("PARSED")
    ].copy()
    left["bond_code"] = _clean_code(left["bond_code"])
    left["effective_date_dt"] = pd.to_datetime(
        left["effective_date"],
        errors="coerce",
    )
    left["first_public_at_dt"] = pd.to_datetime(
        left["first_public_at"],
        errors="coerce",
    )
    left["balance"] = pd.to_numeric(
        left["outstanding_balance_yuan"],
        errors="coerce",
    )
    left = left.loc[
        left["bond_code"].str.startswith(("123", "124", "127", "128"))
        & left["effective_date_dt"].ge(pd.Timestamp(history_start))
        & left["effective_date_dt"].notna()
        & left["balance"].notna()
    ].sort_values(
        ["bond_code", "effective_date_dt", "first_public_at_dt"]
    )
    group = left.groupby("bond_code", sort=False)
    left["previous_effective_date_dt"] = group[
        "effective_date_dt"
    ].shift()
    left["previous_balance"] = group["balance"].shift()
    left["previous_source_announcement_id"] = group[
        "source_announcement_id"
    ].shift()
    left["previous_first_public_at_dt"] = group[
        "first_public_at_dt"
    ].shift()
    left["next_first_public_at_dt"] = group[
        "first_public_at_dt"
    ].shift(-1)
    intervals = left.loc[
        left["previous_effective_date_dt"].notna()
        & left["previous_balance"].notna()
    ].copy()

    right = conversion_daily.copy()
    right["bond_code"] = _clean_code(right["bond_code"])
    right["conversion_date_dt"] = pd.to_datetime(
        right["conversion_date"],
        errors="coerce",
    )
    right["cumulative_converted_yuan"] = pd.to_numeric(
        right["cumulative_converted_face_yuan"],
        errors="coerce",
    )
    right = right.loc[
        right["conversion_date_dt"].notna()
        & right["cumulative_converted_yuan"].notna()
    ].sort_values(["bond_code", "conversion_date_dt"])
    right_by_code = {
        code: group.reset_index(drop=True)
        for code, group in right.groupby("bond_code", sort=False)
    }

    records: list[dict] = []
    optional_text = {
        "source_excerpt": "",
        "pdf_url": "",
        "pdf_sha256": "",
    }
    for _, row in intervals.iterrows():
        history = right_by_code.get(row["bond_code"])
        if history is None or history.empty:
            continue
        previous = history.loc[
            history["conversion_date_dt"].le(
                row["previous_effective_date_dt"]
            )
        ]
        current = history.loc[
            history["conversion_date_dt"].le(row["effective_date_dt"])
        ]
        if previous.empty or current.empty:
            continue
        converted = float(
            current.iloc[-1]["cumulative_converted_yuan"]
            - previous.iloc[-1]["cumulative_converted_yuan"]
        )
        decrease = float(row["previous_balance"] - row["balance"])
        residual = decrease - converted
        previous_date = (
            row["previous_effective_date_dt"].date().isoformat()
        )
        current_date = row["effective_date_dt"].date().isoformat()
        record = {
            "interval_id": (
                f"{row['bond_code']}|{previous_date}|{current_date}"
            ),
            "bond_code": row["bond_code"],
            "previous_effective_date": previous_date,
            "effective_date": current_date,
            "previous_balance_yuan": float(row["previous_balance"]),
            "outstanding_balance_yuan": float(row["balance"]),
            "cninfo_balance_decrease_yuan": decrease,
            "szse_converted_face_yuan": converted,
            "residual_other_reduction_yuan": residual,
            "absolute_residual_yuan": abs(residual),
            "previous_source_announcement_id": str(
                row["previous_source_announcement_id"]
            ),
            "source_announcement_id": str(
                row["source_announcement_id"]
            ),
            "previous_first_public_at": (
                row["previous_first_public_at_dt"].isoformat()
                if pd.notna(row["previous_first_public_at_dt"])
                else ""
            ),
            "first_public_at": (
                row["first_public_at_dt"].isoformat()
                if pd.notna(row["first_public_at_dt"])
                else ""
            ),
            "next_first_public_at": (
                row["next_first_public_at_dt"].isoformat()
                if pd.notna(row["next_first_public_at_dt"])
                else ""
            ),
            "announcement_title": str(
                row.get("announcement_title", "") or ""
            ),
        }
        for column, default in optional_text.items():
            value = row.get(column, default)
            record[column] = "" if pd.isna(value) else str(value)
        records.append(record)
    result = pd.DataFrame(records, columns=RECONCILIATION_COLUMNS)
    return result.sort_values(
        ["bond_code", "effective_date"]
    ).reset_index(drop=True)


def detect_compensating_conflicts(
    intervals: pd.DataFrame,
    *,
    tolerance_yuan: float = DEFAULT_TOLERANCE_YUAN,
) -> pd.DataFrame:
    """Identify a bad middle observation from cancelling residuals."""
    result = intervals.copy()
    for column in (
        "compensating_pair_id",
        "compensating_pair_role",
        "quarantined_observation_id",
        "quarantined_observation_effective_date",
        "quarantined_observation_first_public_at",
        "replacement_first_public_at",
    ):
        result[column] = ""
    used: set[int] = set()
    for _, group in result.groupby("bond_code", sort=False):
        indices = list(group.sort_values("effective_date").index)
        for position, index in enumerate(indices):
            residual = float(
                result.at[index, "residual_other_reduction_yuan"]
            )
            if residual >= -tolerance_yuan or index in used:
                continue
            candidates: list[tuple[float, int, str]] = []
            if position > 0:
                other_index = indices[position - 1]
                other = float(
                    result.at[
                        other_index,
                        "residual_other_reduction_yuan",
                    ]
                )
                adjacent = (
                    result.at[other_index, "effective_date"]
                    == result.at[index, "previous_effective_date"]
                )
                if (
                    adjacent
                    and other > tolerance_yuan
                    and other_index not in used
                ):
                    candidates.append(
                        (abs(other + residual), other_index, "PREVIOUS")
                    )
            if position + 1 < len(indices):
                other_index = indices[position + 1]
                other = float(
                    result.at[
                        other_index,
                        "residual_other_reduction_yuan",
                    ]
                )
                adjacent = (
                    result.at[index, "effective_date"]
                    == result.at[
                        other_index,
                        "previous_effective_date",
                    ]
                )
                if (
                    adjacent
                    and other > tolerance_yuan
                    and other_index not in used
                ):
                    candidates.append(
                        (abs(other + residual), other_index, "NEXT")
                    )
            candidates = [
                item for item in candidates if item[0] <= tolerance_yuan
            ]
            if not candidates:
                continue
            _, positive_index, side = min(candidates)
            if side == "PREVIOUS":
                bad_id = result.at[
                    positive_index,
                    "source_announcement_id",
                ]
                bad_date = result.at[positive_index, "effective_date"]
                bad_public = result.at[
                    positive_index,
                    "first_public_at",
                ]
                replacement_public = result.at[index, "first_public_at"]
            else:
                bad_id = result.at[index, "source_announcement_id"]
                bad_date = result.at[index, "effective_date"]
                bad_public = result.at[index, "first_public_at"]
                replacement_public = result.at[
                    positive_index,
                    "first_public_at",
                ]
            pair_id = (
                f"{result.at[index, 'bond_code']}|"
                f"{bad_date}|COMPENSATING"
            )
            for pair_index, role in (
                (index, "DIRECTION_CONFLICT_SIDE"),
                (positive_index, "POSITIVE_SIDE"),
            ):
                result.at[pair_index, "compensating_pair_id"] = pair_id
                result.at[pair_index, "compensating_pair_role"] = role
                result.at[
                    pair_index,
                    "quarantined_observation_id",
                ] = str(bad_id)
                result.at[
                    pair_index,
                    "quarantined_observation_effective_date",
                ] = str(bad_date)
                result.at[
                    pair_index,
                    "quarantined_observation_first_public_at",
                ] = str(bad_public)
                result.at[
                    pair_index,
                    "replacement_first_public_at",
                ] = str(replacement_public)
            used.update({index, positive_index})
    return result


def _compact_text(value: str) -> str:
    return re.sub(r"[\s,，]", "", str(value or ""))


def _amount_tokens(amount_yuan: float) -> list[tuple[str, str]]:
    rounded = int(round(float(amount_yuan)))
    if abs(float(amount_yuan) - rounded) > 1e-6 or rounded < 0:
        return []
    tokens = [(str(rounded), "元")]
    if rounded % 100 == 0:
        tokens.append((str(rounded // 100), "张"))
    return tokens


def _keyword_excerpt(
    text: str,
    keywords: Iterable[str],
    *,
    width: int = 220,
) -> str:
    flattened = re.sub(r"\s+", " ", str(text or "")).strip()
    for keyword in keywords:
        position = flattened.find(keyword)
        if position >= 0:
            start = max(0, position - width)
            end = min(len(flattened), position + len(keyword) + width)
            return flattened[start:end]
    return flattened[: 2 * width]


def extract_action_principal_amount(
    text: str,
    event_category: str,
) -> float | None:
    """Extract a uniquely stated principal reduction from an action result."""
    compact = _compact_text(text)
    patterns: tuple[str, ...]
    if event_category == "PUTBACK":
        patterns = (
            r"回售有效申报数量(?:为|[:：])?(\d+)张",
            r"有效回售申报数量(?:为|[:：])?(\d+)张",
        )
    else:
        return None
    quantities = {
        int(match.group(1))
        for pattern in patterns
        for match in re.finditer(pattern, compact)
    }
    if len(quantities) != 1:
        return None
    return float(quantities.pop() * 100)


def extract_document_evidence(
    *,
    interval_id: str,
    bond_code: str,
    residual_yuan: float,
    text: str,
    evidence_source: str,
    source_announcement_id: str,
    evidence_date: str,
    evidence_title: str,
    source_url: str,
    local_path: str,
    source_sha256: str,
    categories: Iterable[str] | None = None,
    context_width: int = 1200,
) -> pd.DataFrame:
    """Extract event categories and exact principal/count matches."""
    compact = _compact_text(text)
    candidate_categories = (
        list(categories) if categories is not None else list(EVENT_KEYWORDS)
    )
    rows: list[dict] = []
    for category in candidate_categories:
        keywords = EVENT_KEYWORDS.get(category, ())
        keyword_positions = [
            match.start()
            for keyword in keywords
            for match in re.finditer(re.escape(keyword), compact)
        ]
        if not keyword_positions:
            continue
        matched_unit = ""
        amount_match = False
        tokens = _amount_tokens(residual_yuan)
        for position in keyword_positions:
            window = compact[
                max(0, position - context_width):
                position + context_width
            ]
            for token, unit in tokens:
                if f"{token}{unit}" in window:
                    amount_match = True
                    matched_unit = unit
                    break
            if amount_match:
                break
        evidence_id = (
            f"{interval_id}|{evidence_source}|"
            f"{source_announcement_id}|{category}"
        )
        rows.append({
            "evidence_id": evidence_id,
            "interval_id": interval_id,
            "bond_code": bond_code,
            "event_category": category,
            "evidence_source": evidence_source,
            "evidence_level": (
                "AMOUNT_MATCH" if amount_match else "EVENT_TEXT_ONLY"
            ),
            "amount_match": amount_match,
            "evidence_amount_yuan": (
                float(residual_yuan) if amount_match else pd.NA
            ),
            "matched_unit": matched_unit,
            "source_announcement_id": source_announcement_id,
            "evidence_date": evidence_date,
            "evidence_title": evidence_title,
            "source_url": source_url,
            "local_path": local_path,
            "source_sha256": source_sha256,
            "fetch_status": "LOCAL",
            "fetch_error": "",
            "evidence_excerpt": _keyword_excerpt(text, keywords),
        })
    return pd.DataFrame(rows, columns=EVIDENCE_COLUMNS)


def _read_pdf_text(path: Path) -> str:
    import fitz

    with fitz.open(path) as document:
        return "\n".join(page.get_text() for page in document)


def build_balance_document_evidence(
    anomalous_intervals: pd.DataFrame,
    *,
    pdf_dir: Path = BALANCE_PDF_DIR,
) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for row in anomalous_intervals.itertuples(index=False):
        announcement_id = str(row.source_announcement_id)
        path = Path(pdf_dir) / f"{announcement_id}.pdf"
        if not path.exists():
            frames.append(pd.DataFrame([{
                "evidence_id": (
                    f"{row.interval_id}|BALANCE_PDF|"
                    f"{announcement_id}|MISSING"
                ),
                "interval_id": row.interval_id,
                "bond_code": row.bond_code,
                "event_category": "",
                "evidence_source": "BALANCE_PDF",
                "evidence_level": "MISSING_DOCUMENT",
                "amount_match": False,
                "evidence_amount_yuan": pd.NA,
                "matched_unit": "",
                "source_announcement_id": announcement_id,
                "evidence_date": row.first_public_at,
                "evidence_title": row.announcement_title,
                "source_url": row.pdf_url,
                "local_path": str(path),
                "source_sha256": "",
                "fetch_status": "MISSING",
                "fetch_error": "local balance announcement PDF missing",
                "evidence_excerpt": "",
            }], columns=EVIDENCE_COLUMNS))
            continue
        try:
            text = _read_pdf_text(path)
            frame = extract_document_evidence(
                interval_id=row.interval_id,
                bond_code=row.bond_code,
                residual_yuan=abs(
                    float(row.residual_other_reduction_yuan)
                ),
                text=text,
                evidence_source="BALANCE_PDF",
                source_announcement_id=announcement_id,
                evidence_date=row.first_public_at,
                evidence_title=row.announcement_title,
                source_url=row.pdf_url,
                local_path=str(path),
                source_sha256=_file_sha256(path),
            )
            if not frame.empty:
                frames.append(frame)
        except Exception as exc:  # noqa: BLE001 - retained as audit data
            frames.append(pd.DataFrame([{
                "evidence_id": (
                    f"{row.interval_id}|BALANCE_PDF|"
                    f"{announcement_id}|PARSE_FAILED"
                ),
                "interval_id": row.interval_id,
                "bond_code": row.bond_code,
                "event_category": "",
                "evidence_source": "BALANCE_PDF",
                "evidence_level": "PARSE_FAILED",
                "amount_match": False,
                "evidence_amount_yuan": pd.NA,
                "matched_unit": "",
                "source_announcement_id": announcement_id,
                "evidence_date": row.first_public_at,
                "evidence_title": row.announcement_title,
                "source_url": row.pdf_url,
                "local_path": str(path),
                "source_sha256": _file_sha256(path),
                "fetch_status": "PARSE_FAILED",
                "fetch_error": f"{type(exc).__name__}: {exc}",
                "evidence_excerpt": "",
            }], columns=EVIDENCE_COLUMNS))
    if not frames:
        return pd.DataFrame(columns=EVIDENCE_COLUMNS)
    return pd.DataFrame.from_records(
        [record for frame in frames for record in frame.to_dict("records")],
        columns=EVIDENCE_COLUMNS,
    )


def build_action_title_evidence(
    positive_intervals: pd.DataFrame,
    actions: pd.DataFrame,
) -> pd.DataFrame:
    if actions.empty:
        return pd.DataFrame(columns=EVIDENCE_COLUMNS)
    _require_columns(
        actions,
        {
            "announcement_id",
            "bond_code",
            "event_type",
            "event_stage",
            "known_at",
            "announcement_title",
            "announcement_url",
            "match_state",
            "evidence_level",
        },
        label="actions",
    )
    action = actions.copy()
    action["bond_code"] = _clean_code(action["bond_code"])
    action["known_at_dt"] = pd.to_datetime(
        action["known_at"],
        errors="coerce",
    )
    action = action.loc[
        action["match_state"].eq("MATCHED")
        & action["evidence_level"].eq("TITLE_MATCHED")
        & action["event_type"].isin(ACTION_CATEGORY)
        & action["event_stage"].isin(("RESULT", "IMPLEMENTATION"))
        & action["known_at_dt"].notna()
    ].copy()
    by_code = {
        code: group
        for code, group in action.groupby("bond_code", sort=False)
    }
    rows: list[dict] = []
    for interval in positive_intervals.itertuples(index=False):
        candidates = by_code.get(interval.bond_code)
        if candidates is None:
            continue
        start = (
            pd.Timestamp(interval.previous_effective_date)
            - pd.Timedelta(days=ACTION_LOOKBACK_DAYS)
        )
        end = (
            pd.Timestamp(interval.effective_date)
            + pd.Timedelta(days=ACTION_LOOKAHEAD_DAYS)
        )
        candidates = candidates.loc[
            candidates["known_at_dt"].ge(start)
            & candidates["known_at_dt"].le(end)
        ]
        for event in candidates.itertuples(index=False):
            category = ACTION_CATEGORY[str(event.event_type)]
            announcement_id = str(event.announcement_id)
            event_date = event.known_at_dt.date().isoformat()
            static_url = (
                "https://static.cninfo.com.cn/finalpage/"
                f"{event_date}/{announcement_id}.PDF"
            )
            rows.append({
                "evidence_id": (
                    f"{interval.interval_id}|ACTION_TITLE|"
                    f"{announcement_id}|{category}"
                ),
                "interval_id": interval.interval_id,
                "bond_code": interval.bond_code,
                "event_category": category,
                "evidence_source": "ACTION_TITLE",
                "evidence_level": "TITLE_MATCHED_RESULT_OR_IMPLEMENTATION",
                "amount_match": False,
                "evidence_amount_yuan": pd.NA,
                "matched_unit": "",
                "source_announcement_id": announcement_id,
                "evidence_date": event_date,
                "evidence_title": str(event.announcement_title),
                "source_url": static_url,
                "local_path": "",
                "source_sha256": "",
                "fetch_status": "NOT_FETCHED",
                "fetch_error": "",
                "evidence_excerpt": str(event.announcement_title),
            })
    return pd.DataFrame(rows, columns=EVIDENCE_COLUMNS).drop_duplicates(
        ["interval_id", "source_announcement_id", "event_category"]
    ).reset_index(drop=True)


def _download_one(
    *,
    url: str,
    path: Path,
    timeout_sec: float,
    retries: int,
    allow_network: bool = True,
) -> dict:
    import requests

    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        payload = path.read_bytes()
        if payload.startswith(b"%PDF"):
            return {
                "status": "CACHED",
                "error": "",
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
    if not allow_network:
        return {
            "status": "NOT_FETCHED",
            "error": "cached PDF is unavailable",
            "sha256": "",
        }
    last_error = ""
    for attempt in range(retries + 1):
        try:
            response = requests.get(
                url,
                headers={
                    "User-Agent": (
                        "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"
                    ),
                    "Referer": "https://www.cninfo.com.cn/",
                },
                timeout=timeout_sec,
            )
            response.raise_for_status()
            payload = response.content
            if not payload.startswith(b"%PDF"):
                raise ValueError(
                    f"response is not a PDF ({len(payload)} bytes)"
                )
            temp = path.with_suffix(path.suffix + ".tmp")
            temp.write_bytes(payload)
            temp.replace(path)
            return {
                "status": "FETCHED",
                "error": "",
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        except Exception as exc:  # noqa: BLE001 - retained in evidence log
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt < retries:
                time.sleep(1.0 + attempt)
    return {"status": "FAILED", "error": last_error, "sha256": ""}


def fetch_action_evidence_pdfs(
    evidence: pd.DataFrame,
    *,
    destination: Path,
    workers: int = 6,
    timeout_sec: float = 30.0,
    retries: int = 1,
    allow_network: bool = True,
) -> pd.DataFrame:
    result = evidence.copy()
    if result.empty:
        return result
    unique = result.loc[
        result["evidence_source"].eq("ACTION_TITLE")
        & result["source_url"].astype(str).ne("")
    ].drop_duplicates("source_announcement_id")
    jobs: dict = {}
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for row in unique.itertuples(index=False):
            path = (
                Path(destination)
                / f"{row.source_announcement_id}.pdf"
            )
            future = pool.submit(
                _download_one,
                url=str(row.source_url),
                path=path,
                timeout_sec=timeout_sec,
                retries=retries,
                allow_network=allow_network,
            )
            jobs[future] = (str(row.source_announcement_id), path)
        outcomes: dict[str, tuple[Path, dict]] = {}
        for future in as_completed(jobs):
            announcement_id, path = jobs[future]
            outcomes[announcement_id] = (path, future.result())

    for index, row in result.iterrows():
        announcement_id = str(row["source_announcement_id"])
        outcome = outcomes.get(announcement_id)
        if outcome is None:
            continue
        path, state = outcome
        result.at[index, "local_path"] = str(path)
        result.at[index, "source_sha256"] = state["sha256"]
        result.at[index, "fetch_status"] = state["status"]
        result.at[index, "fetch_error"] = state["error"]
    return result


def enrich_action_pdf_evidence(
    evidence: pd.DataFrame,
    intervals: pd.DataFrame,
) -> pd.DataFrame:
    result = evidence.copy()
    if result.empty:
        return result
    residual_by_interval = intervals.set_index("interval_id")[
        "residual_other_reduction_yuan"
    ].to_dict()
    for index, row in result.loc[
        result["evidence_source"].eq("ACTION_TITLE")
        & result["local_path"].astype(str).ne("")
        & result["fetch_status"].isin(("FETCHED", "CACHED"))
    ].iterrows():
        path = Path(str(row["local_path"]))
        try:
            text = _read_pdf_text(path)
            extracted = extract_document_evidence(
                interval_id=str(row["interval_id"]),
                bond_code=str(row["bond_code"]),
                residual_yuan=abs(float(
                    residual_by_interval[str(row["interval_id"])]
                )),
                text=text,
                evidence_source="ACTION_PDF",
                source_announcement_id=str(
                    row["source_announcement_id"]
                ),
                evidence_date=str(row["evidence_date"]),
                evidence_title=str(row["evidence_title"]),
                source_url=str(row["source_url"]),
                local_path=str(path),
                source_sha256=str(row["source_sha256"]),
                categories=[str(row["event_category"])],
                context_width=2400,
            )
            if not extracted.empty:
                extracted_row = extracted.iloc[0]
                category = str(row["event_category"])
                residual = abs(float(
                    residual_by_interval[str(row["interval_id"])]
                ))
                parsed_amount = extract_action_principal_amount(
                    text,
                    category,
                )
                parsed_match = (
                    parsed_amount is not None
                    and abs(parsed_amount - residual)
                    <= DEFAULT_TOLERANCE_YUAN
                )
                result.at[index, "evidence_source"] = "ACTION_PDF"
                result.at[index, "evidence_level"] = extracted_row[
                    "evidence_level"
                ]
                result.at[index, "amount_match"] = bool(
                    extracted_row["amount_match"]
                )
                result.at[index, "evidence_amount_yuan"] = (
                    extracted_row["evidence_amount_yuan"]
                )
                result.at[index, "matched_unit"] = extracted_row[
                    "matched_unit"
                ]
                result.at[index, "evidence_excerpt"] = extracted_row[
                    "evidence_excerpt"
                ]
                if parsed_amount is not None:
                    result.at[index, "evidence_amount_yuan"] = parsed_amount
                    result.at[index, "matched_unit"] = "张"
                    if parsed_match:
                        result.at[index, "amount_match"] = True
                        result.at[index, "evidence_level"] = "AMOUNT_MATCH"
                    elif not bool(extracted_row["amount_match"]):
                        result.at[index, "evidence_level"] = (
                            "QUANTIFIED_EVENT_AMOUNT"
                        )
        except Exception as exc:  # noqa: BLE001 - retained in evidence log
            result.at[index, "fetch_status"] = "PARSE_FAILED"
            result.at[index, "fetch_error"] = (
                f"{type(exc).__name__}: {exc}"
            )
    return result


def load_supplemental_evidence(
    path: Path,
    intervals: pd.DataFrame,
    *,
    tolerance_yuan: float = DEFAULT_TOLERANCE_YUAN,
) -> pd.DataFrame:
    if not Path(path).exists():
        return pd.DataFrame(columns=EVIDENCE_COLUMNS)
    source = pd.read_csv(path, dtype=str).fillna("")
    _require_columns(
        source,
        {
            "interval_id",
            "event_category",
            "evidence_amount_yuan",
            "source_announcement_id",
            "evidence_date",
            "evidence_title",
            "source_url",
            "evidence_excerpt",
        },
        label="supplemental_evidence",
    )
    interval_map = intervals.set_index("interval_id")
    rows: list[dict] = []
    for row in source.itertuples(index=False):
        if row.interval_id not in interval_map.index:
            raise ValueError(
                f"unknown supplemental interval: {row.interval_id}"
            )
        interval = interval_map.loc[row.interval_id]
        amount = pd.to_numeric(
            pd.Series([row.evidence_amount_yuan]),
            errors="coerce",
        ).iloc[0]
        residual = abs(
            float(interval["residual_other_reduction_yuan"])
        )
        amount_match = (
            pd.notna(amount)
            and abs(float(amount) - residual) <= tolerance_yuan
        )
        local_path = str(getattr(row, "local_path", "") or "")
        recorded_hash = str(
            getattr(row, "source_sha256", "") or ""
        )
        fetch_status = "DECLARED"
        fetch_error = ""
        if local_path:
            local = Path(local_path)
            if not local.exists():
                fetch_status = "MISSING"
                fetch_error = "supplemental evidence file missing"
            else:
                actual_hash = _file_sha256(local)
                if recorded_hash and actual_hash != recorded_hash:
                    fetch_status = "HASH_MISMATCH"
                    fetch_error = "supplemental evidence hash mismatch"
                    amount_match = False
                else:
                    recorded_hash = actual_hash
                    fetch_status = "LOCAL"
        rows.append({
            "evidence_id": (
                f"{row.interval_id}|SUPPLEMENTAL|"
                f"{row.source_announcement_id}|{row.event_category}"
            ),
            "interval_id": row.interval_id,
            "bond_code": interval["bond_code"],
            "event_category": row.event_category,
            "evidence_source": "SUPPLEMENTAL",
            "evidence_level": str(
                getattr(row, "evidence_level", "") or "OFFICIAL_DOCUMENT"
            ),
            "amount_match": bool(amount_match),
            "evidence_amount_yuan": (
                float(amount) if pd.notna(amount) else pd.NA
            ),
            "matched_unit": "元" if amount_match else "",
            "source_announcement_id": row.source_announcement_id,
            "evidence_date": row.evidence_date,
            "evidence_title": row.evidence_title,
            "source_url": row.source_url,
            "local_path": local_path,
            "source_sha256": recorded_hash,
            "fetch_status": fetch_status,
            "fetch_error": fetch_error,
            "evidence_excerpt": row.evidence_excerpt,
        })
    return pd.DataFrame(rows, columns=EVIDENCE_COLUMNS)


def classify_intervals(
    intervals: pd.DataFrame,
    evidence: pd.DataFrame,
    *,
    tolerance_yuan: float = DEFAULT_TOLERANCE_YUAN,
) -> pd.DataFrame:
    result = intervals.copy()
    evidence_by_interval: dict[str, pd.DataFrame] = {
        interval_id: group
        for interval_id, group in evidence.groupby(
            "interval_id",
            sort=False,
        )
    } if not evidence.empty else {}
    classifications: list[str] = []
    evidence_levels: list[str] = []
    evidence_categories: list[str] = []
    evidence_ids: list[str] = []
    quarantine: list[bool] = []
    reasons: list[str] = []

    for row in result.itertuples(index=False):
        residual = float(row.residual_other_reduction_yuan)
        interval_evidence = evidence_by_interval.get(row.interval_id)
        if interval_evidence is None:
            amount_matched = pd.DataFrame(columns=EVIDENCE_COLUMNS)
            event_rows = pd.DataFrame(columns=EVIDENCE_COLUMNS)
        else:
            valid_source = ~interval_evidence["fetch_status"].isin(
                ("FAILED", "PARSE_FAILED", "HASH_MISMATCH", "MISSING")
            )
            event_rows = interval_evidence.loc[
                interval_evidence["event_category"].astype(str).ne("")
                & valid_source
            ]
            amount_matched = event_rows.loc[
                event_rows["amount_match"].astype(bool)
            ]
        categories = sorted(
            event_rows["event_category"].astype(str).unique()
        )
        matched_categories = sorted(
            amount_matched["event_category"].astype(str).unique()
        )
        levels = sorted(
            event_rows["evidence_level"].astype(str).unique()
        )
        ids = sorted(event_rows["evidence_id"].astype(str).unique())
        if residual > tolerance_yuan and not event_rows.empty:
            action_amounts = event_rows.loc[
                event_rows["evidence_source"].eq("ACTION_PDF")
                & ~event_rows["amount_match"].astype(bool)
            ].copy()
            action_amounts["evidence_amount_yuan"] = pd.to_numeric(
                action_amounts["evidence_amount_yuan"],
                errors="coerce",
            )
            action_amounts = action_amounts.loc[
                action_amounts["evidence_amount_yuan"].gt(0)
            ].drop_duplicates(
                ["source_announcement_id", "event_category"]
            )
            for category, group in action_amounts.groupby(
                "event_category",
                sort=False,
            ):
                if category in matched_categories:
                    continue
                if abs(
                    float(group["evidence_amount_yuan"].sum()) - residual
                ) <= tolerance_yuan:
                    matched_categories.append(str(category))
                    levels.append("AGGREGATED_AMOUNT_MATCH")
            matched_categories.sort()
            levels = sorted(set(levels))

        if abs(residual) <= tolerance_yuan:
            classification = "NUMERIC_TOLERANCE"
            is_quarantined = False
            reason = ""
        elif residual < -tolerance_yuan:
            if row.compensating_pair_id:
                classification = (
                    "DIRECTIONAL_CONFLICT_COMPENSATING_ANNOUNCEMENT_ERROR"
                )
            else:
                classification = "DIRECTIONAL_CONFLICT"
            is_quarantined = True
            reason = "CROSS_SOURCE_DIRECTION_CONFLICT"
        elif row.compensating_pair_id:
            classification = "ANNOUNCEMENT_BALANCE_ERROR_COMPENSATING"
            is_quarantined = True
            reason = "COMPENSATING_ANNOUNCEMENT_BALANCE_ERROR"
        elif matched_categories:
            classification = (
                "EXPLAINED_"
                + "_AND_".join(matched_categories)
                + "_AMOUNT_MATCH"
            )
            is_quarantined = False
            reason = ""
        elif categories:
            classification = (
                "EVENT_EVIDENCE_UNQUANTIFIED_"
                + "_AND_".join(categories)
            )
            is_quarantined = True
            reason = "EVENT_EVIDENCE_WITHOUT_AMOUNT_RECONCILIATION"
        else:
            classification = "UNEXPLAINED_OTHER_REDUCTION"
            is_quarantined = True
            reason = "NO_RECONCILING_EVENT_EVIDENCE"

        classifications.append(classification)
        evidence_levels.append("|".join(levels))
        evidence_categories.append("|".join(categories))
        evidence_ids.append("|".join(ids))
        quarantine.append(is_quarantined)
        reasons.append(reason)

    result["classification"] = classifications
    result["evidence_levels"] = evidence_levels
    result["evidence_categories"] = evidence_categories
    result["evidence_ids"] = evidence_ids
    result["quarantine"] = quarantine
    result["quarantine_reason"] = reasons
    result["factor_sample_eligible"] = ~result["quarantine"]
    return result


def build_quarantined_observations(
    classified: pd.DataFrame,
) -> pd.DataFrame:
    columns = [
        "bond_code",
        "source_announcement_id",
        "effective_date",
        "exclude_from_factor",
        "quarantine_start_public_at",
        "quarantine_end_public_at",
        "quarantine_reason",
        "related_interval_ids",
    ]
    records: list[dict] = []
    for row in classified.loc[classified["quarantine"]].itertuples(
        index=False
    ):
        if row.quarantined_observation_id:
            announcement_id = row.quarantined_observation_id
            effective_date = (
                row.quarantined_observation_effective_date
            )
            start_public = (
                row.quarantined_observation_first_public_at
            )
            end_public = row.replacement_first_public_at
        else:
            announcement_id = row.source_announcement_id
            effective_date = row.effective_date
            start_public = row.first_public_at
            end_public = row.next_first_public_at
        records.append({
            "bond_code": row.bond_code,
            "source_announcement_id": str(announcement_id),
            "effective_date": str(effective_date),
            "exclude_from_factor": True,
            "quarantine_start_public_at": str(start_public),
            "quarantine_end_public_at": str(end_public),
            "quarantine_reason": row.quarantine_reason,
            "related_interval_ids": row.interval_id,
        })
    if not records:
        return pd.DataFrame(columns=columns)
    frame = pd.DataFrame(records)
    grouped: list[dict] = []
    for keys, group in frame.groupby(
        ["bond_code", "source_announcement_id", "effective_date"],
        sort=True,
        dropna=False,
    ):
        grouped.append({
            "bond_code": keys[0],
            "source_announcement_id": keys[1],
            "effective_date": keys[2],
            "exclude_from_factor": True,
            "quarantine_start_public_at": min(
                value for value in group["quarantine_start_public_at"]
                if value
            ) if group["quarantine_start_public_at"].astype(bool).any()
            else "",
            "quarantine_end_public_at": max(
                value for value in group["quarantine_end_public_at"]
                if value
            ) if group["quarantine_end_public_at"].astype(bool).any()
            else "",
            "quarantine_reason": "|".join(
                sorted(set(group["quarantine_reason"]))
            ),
            "related_interval_ids": ";".join(
                sorted(set(group["related_interval_ids"]))
            ),
        })
    return pd.DataFrame(grouped, columns=columns)


def retry_missing_dates(
    *,
    retry_dir: Path = RETRY_DIR,
    dates: Iterable[str] = MISSING_DATES,
) -> None:
    """Run each requested date as an isolated one-day fetch."""
    for query_date in dates:
        compact = query_date.replace("-", "")
        fetch_history(
            start=query_date,
            end=query_date,
            workers=1,
            sleep_sec=0.0,
            raw_dir=Path(retry_dir) / "raw" / compact,
            manifest_path=(
                Path(retry_dir) / f"manifest_{compact}.csv"
            ),
            benchmark_path=BENCHMARK_PATH,
        )


def validate_retry_record(
    record: dict,
    envelope: dict | None,
    *,
    expected_date: str,
) -> dict:
    """Fail closed on failed, empty, missing, or hash-mismatched retries."""
    status = str(record.get("status", "") or "")
    error = str(record.get("error", "") or "")
    base = {
        "query_date": expected_date,
        "fetch_status": status,
        "fetch_error": error,
        "manifest_row_count": record.get("row_count", ""),
        "manifest_sha256": str(record.get("sha256", "") or ""),
        "raw_path": str(record.get("raw_path", "") or ""),
        "validation_status": "FAILED",
        "validation_error": "",
        "validated_row_count": 0,
        "validated_sha256": "",
        "usable_for_merge": False,
    }
    if status != "OK":
        base["validation_error"] = error or "fetch status is not OK"
        return base
    if envelope is None:
        base["validation_error"] = "raw envelope missing"
        return base
    if str(envelope.get("query_date", "")) != expected_date:
        base["validation_error"] = "raw envelope query_date mismatch"
        return base
    try:
        rows = _payload_rows(envelope.get("response"))
    except Exception as exc:  # noqa: BLE001 - surfaced in audit table
        base["validation_error"] = f"{type(exc).__name__}: {exc}"
        return base
    if not rows:
        base["validation_error"] = "empty response cannot validate"
        return base
    canonical = _canonical_payload(envelope.get("response"))
    digest = hashlib.sha256(canonical).hexdigest()
    if digest != str(record.get("sha256", "") or ""):
        base["validation_error"] = "raw response hash mismatch"
        return base
    try:
        manifest_count = int(record.get("row_count", ""))
    except (TypeError, ValueError):
        base["validation_error"] = "manifest row_count is invalid"
        return base
    if manifest_count != len(rows):
        base["validation_error"] = "manifest row_count mismatch"
        return base
    base.update({
        "validation_status": "VALIDATED",
        "validation_error": "",
        "validated_row_count": len(rows),
        "validated_sha256": digest,
        "usable_for_merge": True,
    })
    return base


def validate_retry_manifests(
    *,
    retry_dir: Path = RETRY_DIR,
    dates: Iterable[str] = MISSING_DATES,
    benchmark_path: Path = BENCHMARK_PATH,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    statuses: list[dict] = []
    normalized_frames: list[pd.DataFrame] = []
    exclusion_frames: list[pd.DataFrame] = []
    calendar = trading_dates(
        start="2018-01-01",
        end="2023-01-15",
        benchmark_path=benchmark_path,
    )
    position = {date: index for index, date in enumerate(calendar)}
    for query_date in dates:
        compact = query_date.replace("-", "")
        manifest_path = (
            Path(retry_dir) / f"manifest_{compact}.csv"
        )
        if not manifest_path.exists():
            statuses.append(validate_retry_record(
                {"status": "MISSING", "error": "manifest missing"},
                None,
                expected_date=query_date,
            ))
            continue
        manifest = pd.read_csv(manifest_path, dtype=str).fillna("")
        selected = manifest.loc[
            manifest["query_date"].eq(query_date)
        ]
        if selected.empty:
            statuses.append(validate_retry_record(
                {
                    "status": "MISSING",
                    "error": "query date absent from manifest",
                },
                None,
                expected_date=query_date,
            ))
            continue
        record = selected.iloc[-1].to_dict()
        raw_path = Path(str(record.get("raw_path", "") or ""))
        envelope = None
        if raw_path.exists():
            try:
                envelope = json.loads(
                    raw_path.read_text(encoding="utf-8")
                )
            except (OSError, ValueError, TypeError) as exc:
                record["status"] = "INVALID_RAW"
                record["error"] = f"{type(exc).__name__}: {exc}"
        status = validate_retry_record(
            record,
            envelope,
            expected_date=query_date,
        )
        if status["validation_status"] == "VALIDATED":
            index = position.get(query_date)
            if (
                index is None
                or index == 0
                or index + 1 >= len(calendar)
            ):
                status["validation_status"] = "FAILED"
                status["validation_error"] = (
                    "cannot determine neighboring trading dates"
                )
                status["usable_for_merge"] = False
            else:
                clean, excluded = normalize_payload(
                    envelope["response"],
                    query_date=query_date,
                    previous_trading_date=calendar[index - 1],
                    next_trading_date=calendar[index + 1],
                    source_sha256=status["validated_sha256"],
                )
                if clean.empty:
                    status["validation_status"] = "FAILED"
                    status["validation_error"] = (
                        "normalization produced no valid rows"
                    )
                    status["usable_for_merge"] = False
                else:
                    normalized_frames.append(clean)
                    if not excluded.empty:
                        exclusion_frames.append(excluded)
        statuses.append(status)
    normalized = (
        pd.concat(normalized_frames, ignore_index=True)
        if normalized_frames
        else pd.DataFrame()
    )
    exclusions = (
        pd.concat(exclusion_frames, ignore_index=True)
        if exclusion_frames
        else pd.DataFrame()
    )
    return pd.DataFrame(statuses), normalized, exclusions


def _input_fingerprint(paths: Iterable[Path]) -> dict:
    result = {}
    for path in paths:
        path = Path(path)
        result[str(path)] = {
            "exists": path.exists(),
            "size": path.stat().st_size if path.exists() else 0,
            "sha256": _file_sha256(path) if path.exists() else "",
        }
    return result


def _read_json_object(path: Path) -> dict:
    path = Path(path)
    if not path.exists():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return {}
    return value if isinstance(value, dict) else {}


def audit_retry_promotion(
    retry_status: pd.DataFrame,
    *,
    manifest_path: Path = LEGACY_MANIFEST_PATH,
    dates: Iterable[str] = MISSING_DATES,
) -> pd.DataFrame:
    """Prove that each validated retry is present in the canonical archive."""
    columns = [
        "query_date",
        "retry_usable",
        "retry_sha256",
        "canonical_status",
        "canonical_sha256",
        "canonical_row_count",
        "promotion_status",
        "promotion_error",
        "promoted",
    ]
    if not Path(manifest_path).exists():
        return pd.DataFrame([
            {
                "query_date": date,
                "retry_usable": False,
                "retry_sha256": "",
                "canonical_status": "MISSING_MANIFEST",
                "canonical_sha256": "",
                "canonical_row_count": 0,
                "promotion_status": "FAILED",
                "promotion_error": "canonical manifest is missing",
                "promoted": False,
            }
            for date in dates
        ], columns=columns)

    manifest = pd.read_csv(Path(manifest_path), dtype=str).fillna("")
    records: list[dict] = []
    for query_date in dates:
        retry = retry_status.loc[
            retry_status["query_date"].astype(str).eq(query_date)
        ]
        retry_usable = bool(
            len(retry) == 1 and bool(retry.iloc[0]["usable_for_merge"])
        )
        retry_sha = (
            str(retry.iloc[0]["validated_sha256"])
            if len(retry) == 1 else ""
        )
        canonical = manifest.loc[
            manifest["query_date"].astype(str).eq(query_date)
        ]
        base = {
            "query_date": query_date,
            "retry_usable": retry_usable,
            "retry_sha256": retry_sha,
            "canonical_status": "",
            "canonical_sha256": "",
            "canonical_row_count": 0,
            "promotion_status": "FAILED",
            "promotion_error": "",
            "promoted": False,
        }
        if not retry_usable:
            base["promotion_error"] = "retry is not uniquely validated"
            records.append(base)
            continue
        if len(canonical) != 1:
            base["promotion_error"] = (
                "canonical manifest must contain exactly one date row"
            )
            records.append(base)
            continue
        record = canonical.iloc[0].to_dict()
        base["canonical_status"] = str(record.get("status", ""))
        if base["canonical_status"] != "OK":
            base["promotion_error"] = "canonical manifest status is not OK"
            records.append(base)
            continue
        try:
            _, digest, row_count = _verified_snapshot(record)
        except Exception as exc:  # noqa: BLE001 - retained in audit output
            base["promotion_error"] = f"{type(exc).__name__}: {exc}"
            records.append(base)
            continue
        base["canonical_sha256"] = digest
        base["canonical_row_count"] = int(row_count)
        if digest != retry_sha:
            base["promotion_error"] = "canonical and retry hashes differ"
            records.append(base)
            continue
        base.update({
            "promotion_status": "VERIFIED",
            "promotion_error": "",
            "promoted": True,
        })
        records.append(base)
    return pd.DataFrame(records, columns=columns)


def build_factor_input_with_quarantine(
    observations: pd.DataFrame,
    quarantined_observations: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Attach a fail-closed event mask without deleting version history."""
    keys = ["bond_code", "source_announcement_id", "effective_date"]
    required_events = set(keys + ["revision_version"])
    missing_events = sorted(required_events.difference(observations.columns))
    if missing_events:
        raise ValueError(
            f"balance observations missing factor-input keys: {missing_events}"
        )

    events = observations.copy()
    events["bond_code"] = _clean_code(events["bond_code"])
    events["source_announcement_id"] = (
        events["source_announcement_id"].astype("string").str.strip()
    )
    events["effective_date"] = pd.to_datetime(
        events["effective_date"], errors="coerce"
    ).dt.date.astype("string")
    if events[keys].isna().any().any() or (
        events[keys].astype("string").eq("").any().any()
    ):
        raise ValueError("balance observations contain blank factor-input keys")
    if events.duplicated(keys).any():
        raise ValueError("balance observations contain duplicate event keys")

    mask_columns = keys + [
        "revision_version",
        "quarantined",
        "quarantine_reason",
        "related_interval_ids",
    ]
    if quarantined_observations.empty:
        mask = pd.DataFrame(columns=mask_columns)
    else:
        required_mask = set(keys + [
            "exclude_from_factor",
            "quarantine_reason",
            "related_interval_ids",
        ])
        missing_mask = sorted(
            required_mask.difference(quarantined_observations.columns)
        )
        if missing_mask:
            raise ValueError(
                f"quarantine observations missing keys: {missing_mask}"
            )
        raw_mask = quarantined_observations.copy()
        raw_mask["bond_code"] = _clean_code(raw_mask["bond_code"])
        raw_mask["source_announcement_id"] = (
            raw_mask["source_announcement_id"]
            .astype("string")
            .str.strip()
        )
        raw_mask["effective_date"] = pd.to_datetime(
            raw_mask["effective_date"], errors="coerce"
        ).dt.date.astype("string")
        flags = (
            raw_mask["exclude_from_factor"]
            .astype("string")
            .str.strip()
            .str.lower()
        )
        invalid_flags = ~flags.isin({"true", "false"})
        if invalid_flags.any():
            raise ValueError("quarantine flags must be explicit booleans")
        raw_mask = raw_mask.loc[flags.eq("true")].copy()
        if raw_mask.duplicated(keys).any():
            raise ValueError("quarantine observations contain duplicate keys")
        matched = raw_mask.merge(
            events[keys + ["revision_version"]],
            on=keys,
            how="left",
            validate="one_to_one",
            indicator=True,
        )
        unmatched = matched["_merge"].ne("both")
        if unmatched.any():
            sample = matched.loc[unmatched, keys].head(5).to_dict("records")
            raise ValueError(
                "quarantine observations do not uniquely match events: "
                f"{sample}"
            )
        mask = matched.assign(quarantined=True).rename(columns={
            "quarantine_reason": "quarantine_reason",
            "related_interval_ids": "related_interval_ids",
        })[mask_columns]

    clean = events.drop(
        columns=[
            "quarantined",
            "quarantine_reason",
            "quarantine_related_interval_ids",
        ],
        errors="ignore",
    )
    clean = clean.merge(
        mask.rename(columns={
            "related_interval_ids": "quarantine_related_interval_ids",
        }),
        on=keys + ["revision_version"],
        how="left",
        validate="one_to_one",
    )
    clean["quarantined"] = clean["quarantined"].eq(True)
    clean["quarantine_reason"] = (
        clean["quarantine_reason"].astype("string").fillna("")
    )
    clean["quarantine_related_interval_ids"] = (
        clean["quarantine_related_interval_ids"]
        .astype("string")
        .fillna("")
    )
    summary = {
        "source_rows": int(len(events)),
        "quarantine_mask_rows": int(len(mask)),
        "quarantined_event_rows": int(clean["quarantined"].sum()),
        "nonquarantined_event_rows": int((~clean["quarantined"]).sum()),
        "unique_bonds_after_quarantine": int(
            clean.loc[~clean["quarantined"], "bond_code"].nunique()
        ),
        "gate_pass": bool(
            len(mask) == int(clean["quarantined"].sum())
            and not clean.duplicated(keys).any()
        ),
    }
    return clean, mask, summary


def run_audit(
    *,
    observations_path: Path = OBSERVATIONS_PATH,
    conversion_path: Path = CONVERSION_PATH,
    action_path: Path = ACTION_PATH,
    output_dir: Path = OUTPUT_DIR,
    supplemental_path: Path = SUPPLEMENTAL_EVIDENCE_PATH,
    retry_network: bool = False,
    fetch_action_pdfs: bool = False,
    action_workers: int = 6,
    tolerance_yuan: float = DEFAULT_TOLERANCE_YUAN,
    factor_input_path: Path = FACTOR_INPUT_PATH,
    legacy_manifest_path: Path = LEGACY_MANIFEST_PATH,
    legacy_audit_path: Path = LEGACY_AUDIT_PATH,
    cninfo_coverage_path: Path = CNINFO_COVERAGE_PATH,
    _lock_held: bool = False,
) -> dict:
    if not _lock_held:
        lock_target = Path(output_dir) / "balance_anomaly_pipeline"
        with exclusive_artifact_lock(lock_target):
            return run_audit(
                observations_path=observations_path,
                conversion_path=conversion_path,
                action_path=action_path,
                output_dir=output_dir,
                supplemental_path=supplemental_path,
                retry_network=retry_network,
                fetch_action_pdfs=fetch_action_pdfs,
                action_workers=action_workers,
                tolerance_yuan=tolerance_yuan,
                factor_input_path=factor_input_path,
                legacy_manifest_path=legacy_manifest_path,
                legacy_audit_path=legacy_audit_path,
                cninfo_coverage_path=cninfo_coverage_path,
                _lock_held=True,
            )
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if retry_network:
        retry_missing_dates(retry_dir=output_dir / "missing_date_retry")
    retry_status, retry_rows, retry_exclusions = (
        validate_retry_manifests(
            retry_dir=output_dir / "missing_date_retry",
        )
    )
    _atomic_csv(
        retry_status,
        output_dir / "missing_date_retry_status.csv",
    )
    _atomic_csv(
        retry_rows,
        output_dir / "missing_date_retry_validated_rows.csv",
    )
    _atomic_csv(
        retry_exclusions,
        output_dir / "missing_date_retry_exclusions.csv",
    )

    observations = pd.read_csv(
        observations_path,
        dtype={
            "bond_code": str,
            "source_announcement_id": str,
        },
    )
    conversion = pd.read_csv(
        conversion_path,
        dtype={"bond_code": str},
    )
    intervals = build_reconciliation_intervals(
        observations,
        conversion,
    )
    intervals = detect_compensating_conflicts(
        intervals,
        tolerance_yuan=tolerance_yuan,
    )
    anomalous = intervals.loc[
        intervals["absolute_residual_yuan"].gt(tolerance_yuan)
    ].copy()
    positive = anomalous.loc[
        anomalous["residual_other_reduction_yuan"].gt(tolerance_yuan)
    ].copy()

    balance_evidence = build_balance_document_evidence(positive)
    if Path(action_path).exists():
        actions = pd.read_csv(
            action_path,
            dtype={"bond_code": str, "announcement_id": str},
        )
    else:
        actions = pd.DataFrame()
    action_evidence = build_action_title_evidence(positive, actions)
    if not action_evidence.empty:
        action_evidence = fetch_action_evidence_pdfs(
            action_evidence,
            destination=output_dir / "action_evidence_pdf",
            workers=action_workers,
            allow_network=fetch_action_pdfs,
        )
        action_evidence = enrich_action_pdf_evidence(
            action_evidence,
            intervals,
        )
    supplemental = load_supplemental_evidence(
        supplemental_path,
        intervals,
        tolerance_yuan=tolerance_yuan,
    )
    evidence = pd.concat(
        [balance_evidence, action_evidence, supplemental],
        ignore_index=True,
    ).drop_duplicates("evidence_id", keep="last")
    classified = classify_intervals(
        intervals,
        evidence,
        tolerance_yuan=tolerance_yuan,
    )
    other_reductions = classified.loc[
        classified["residual_other_reduction_yuan"].gt(
            tolerance_yuan
        )
    ].copy()
    directional = classified.loc[
        classified["residual_other_reduction_yuan"].lt(
            -tolerance_yuan
        )
    ].copy()
    quarantine_intervals = classified.loc[
        classified["quarantine"]
    ].copy()
    quarantined_observations = build_quarantined_observations(
        classified
    )
    factor_input, event_quarantine_mask, factor_input_summary = (
        build_factor_input_with_quarantine(
            observations,
            quarantined_observations,
        )
    )

    _atomic_csv(
        classified,
        output_dir / "reconciliation_intervals.csv",
    )
    _atomic_csv(
        other_reductions,
        output_dir / "other_reduction_classification.csv",
    )
    _atomic_csv(
        directional,
        output_dir / "directional_conflicts.csv",
    )
    _atomic_csv(evidence, output_dir / "event_evidence.csv")
    _atomic_csv(
        quarantine_intervals,
        output_dir / "quarantine_intervals.csv",
    )
    _atomic_csv(
        quarantined_observations,
        output_dir / "quarantined_observations.csv",
    )
    _atomic_csv(
        event_quarantine_mask,
        output_dir / "event_quarantine_mask.csv",
    )
    retry_pass = (
        len(retry_status) == len(MISSING_DATES)
        and retry_status["usable_for_merge"].astype(bool).all()
    )
    promotion_status = audit_retry_promotion(
        retry_status,
        manifest_path=legacy_manifest_path,
    )
    _atomic_csv(
        promotion_status,
        output_dir / "missing_date_promotion_status.csv",
    )
    retry_promoted = bool(
        len(promotion_status) == len(MISSING_DATES)
        and promotion_status["promoted"].astype(bool).all()
    )
    legacy_audit = _read_json_object(Path(legacy_audit_path))
    cninfo_coverage = _read_json_object(Path(cninfo_coverage_path))
    legacy_gate_pass = bool(
        legacy_audit.get("gate_pass", False)
        and int(legacy_audit.get("missing_snapshot_count", -1)) == 0
        and int(legacy_audit.get("snapshot_failure_count", -1)) == 0
        and int(legacy_audit.get("snapshot_count", -1))
        == int(legacy_audit.get("expected_snapshot_count", -2))
    )
    cninfo_gate_pass = bool(
        cninfo_coverage.get("research_gate_pass", False)
    )
    risk_classification = classified["classification"].str.startswith(
        (
            "UNEXPLAINED",
            "EVENT_EVIDENCE_UNQUANTIFIED",
            "DIRECTIONAL_CONFLICT",
            "ANNOUNCEMENT_BALANCE_ERROR",
        )
    )
    risk_intervals_quarantined = bool(
        classified.loc[risk_classification, "quarantine"]
        .astype(bool)
        .all()
    )
    classifications_complete = bool(
        len(classified) > 0
        and classified["classification"].astype(str).str.strip().ne("").all()
    )
    classification_counts = {
        str(key): int(value)
        for key, value in other_reductions[
            "classification"
        ].value_counts().sort_index().items()
    }
    summary = {
        "generated_at": dt.datetime.now(
            dt.timezone(dt.timedelta(hours=8))
        ).isoformat(timespec="seconds"),
        "audit_version": ANOMALY_AUDIT_VERSION,
        "tolerance_yuan": tolerance_yuan,
        "comparable_intervals": int(len(classified)),
        "numeric_tolerance_intervals": int(
            classified["classification"].eq(
                "NUMERIC_TOLERANCE"
            ).sum()
        ),
        "other_reduction_intervals": int(len(other_reductions)),
        "directional_conflict_intervals": int(len(directional)),
        "compensating_conflict_pairs": int(
            classified["compensating_pair_id"]
            .replace("", pd.NA)
            .dropna()
            .nunique()
        ),
        "other_reduction_classification_counts": (
            classification_counts
        ),
        "quarantine_intervals": int(len(quarantine_intervals)),
        "quarantined_observations": int(
            len(quarantined_observations)
        ),
        "pristine_data": len(quarantine_intervals) == 0,
        "factor_input": factor_input_summary,
        "missing_date_retry": {
            "expected_dates": list(MISSING_DATES),
            "validated_dates": retry_status.loc[
                retry_status["usable_for_merge"].astype(bool),
                "query_date",
            ].astype(str).tolist(),
            "validated_rows": int(len(retry_rows)),
            "excluded_rows": int(len(retry_exclusions)),
            "gate_pass": bool(retry_pass),
            "canonical_promotion_gate_pass": retry_promoted,
        },
        "source_gates": {
            "szse_legacy_gate_pass": legacy_gate_pass,
            "cninfo_research_gate_pass": cninfo_gate_pass,
        },
        "checks": {
            "expected_96_other_reductions": (
                len(other_reductions) == 96
            ),
            "expected_4_directional_conflicts": (
                len(directional) == 4
            ),
            "all_directional_conflicts_quarantined": bool(
                directional["quarantine"].astype(bool).all()
            ),
            "all_unexplained_intervals_quarantined": bool(
                classified.loc[
                    classified["classification"].str.startswith(
                        (
                            "UNEXPLAINED",
                            "EVENT_EVIDENCE_UNQUANTIFIED",
                        )
                    ),
                    "quarantine",
                ].astype(bool).all()
            ),
            "missing_dates_validated": bool(retry_pass),
            "missing_dates_promoted_to_canonical": retry_promoted,
            "all_classifications_complete": classifications_complete,
            "all_risk_intervals_quarantined": risk_intervals_quarantined,
            "quarantine_mask_matches_factor_input": bool(
                factor_input_summary["gate_pass"]
            ),
            "szse_legacy_complete": legacy_gate_pass,
            "cninfo_coverage_and_integrity": cninfo_gate_pass,
        },
        "data_gate_pass": bool(
            retry_pass
            and retry_promoted
            and legacy_gate_pass
            and cninfo_gate_pass
            and classifications_complete
            and risk_intervals_quarantined
            and bool(factor_input_summary["gate_pass"])
        ),
        "input_fingerprint": _input_fingerprint([
            Path(observations_path),
            Path(conversion_path),
            Path(action_path),
            Path(supplemental_path),
            Path(legacy_manifest_path),
            Path(legacy_audit_path),
            Path(cninfo_coverage_path),
        ]),
    }
    summary["outputs_published"] = bool(summary["data_gate_pass"])
    if summary["outputs_published"]:
        _atomic_csv(factor_input, Path(factor_input_path))
        summary["output_fingerprint"] = {
            "factor_input_sha256": _file_sha256(Path(factor_input_path)),
            "event_quarantine_mask_sha256": _file_sha256(
                output_dir / "event_quarantine_mask.csv"
            ),
            "quarantine_intervals_sha256": _file_sha256(
                output_dir / "quarantine_intervals.csv"
            ),
        }
    else:
        summary["output_fingerprint"] = {}
    _atomic_json(summary, output_dir / "summary.json")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Audit balance gaps and cross-source anomalies"
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=OUTPUT_DIR,
    )
    parser.add_argument(
        "--retry-missing-dates",
        action="store_true",
        help="rerun only the two registered missing dates",
    )
    parser.add_argument(
        "--fetch-action-pdfs",
        action="store_true",
        help="download matched result/implementation PDFs for amount checks",
    )
    parser.add_argument("--action-workers", type=int, default=6)
    args = parser.parse_args()
    summary = run_audit(
        output_dir=args.output_dir,
        supplemental_path=(
            args.output_dir / "supplemental_evidence.csv"
        ),
        retry_network=args.retry_missing_dates,
        fetch_action_pdfs=args.fetch_action_pdfs,
        action_workers=args.action_workers,
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
