"""Build a point-in-time history of convertible-bond outstanding balances.

The current-universe ``outstanding_size`` field is intentionally not used here:
missing live values are allowed to fall back to issue size in the market merge.
Historical research instead starts from dated official announcements, retains
the source document, and fails closed when identity, date, or amount is unclear.
"""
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

from src.config import DATA_DIR, PANEL_START, ensure_dirs
from src.data.fetch_redemption_announcements import clean_title

BALANCE_DIR = DATA_DIR / "balance_history"
METADATA_PATH = BALANCE_DIR / "cninfo_balance_announcements.csv"
OBSERVATIONS_PATH = BALANCE_DIR / "balance_observations.csv"
COVERAGE_PATH = BALANCE_DIR / "balance_history_coverage.json"
PDF_DIR = BALANCE_DIR / "pdf"
RAW_QUERY_DIR = BALANCE_DIR / "raw_queries"

QUERY_VERSION = "cninfo_balance_history_v1"
PARSE_VERSION = "balance_pdf_v12"
MIN_COVERAGE_GATE = 0.80
BALANCE_FRESHNESS_DAYS = 120
DEFAULT_KEYWORDS = (
    "转股结果暨股份变动",
    "可转换公司债券转股情况",
    "可转债转股",
    "可转换公司债券转股",
    "转股情况",
    "转股结果",
    "股份变动情况",
)
DEFAULT_CHUNK_DAYS = 92
CNINFO_QUERY_URL = "http://www.cninfo.com.cn/new/hisAnnouncement/query"
CNINFO_PDF_ROOT = "https://static.cninfo.com.cn/"

METADATA_COLUMNS = [
    "source", "source_stock_code", "source_stock_name", "announcement_id",
    "announcement_time", "announcement_date", "time_precision",
    "announcement_title", "document_type", "pdf_url", "adjunct_size_kb",
    "query_keyword", "fetched_at", "download_status", "pdf_sha256",
    "text_chars", "parsed_at", "error",
]

OBSERVATION_COLUMNS = [
    "source", "source_announcement_id", "source_stock_code", "bond_code",
    "effective_date", "first_public_at", "time_precision", "availability_rule",
    "outstanding_balance", "outstanding_balance_yuan", "balance_unit",
    "event_type", "document_type", "revision_version", "parse_status",
    "parse_pattern", "source_excerpt", "announcement_title", "pdf_url",
    "pdf_sha256", "parse_version", "issue_size_yuan", "issue_size_source",
    "publication_time_assumption",
]


def classify_balance_title(title: object) -> str:
    """Identify periodic conversion disclosures without broad keyword leakage."""
    text = clean_title(title)
    if not text:
        return "IGNORE"
    if re.search(
        r"(?:可转债|可转换公司债券).{0,12}转股"
        r".{0,20}(?:结果|情况|股份变动)",
        text,
    ) and not re.search(
        r"转股价格|预案|募集说明书|发行结果|可转债持有比例|"
        r"债券持有人持有|回购股份注销|权益分派调整",
        text,
    ):
        return "PERIODIC_CONVERSION"
    return "IGNORE"


def _timestamp_from_millis(value: object) -> tuple[str, str, str]:
    stamp = pd.to_datetime(value, unit="ms", utc=True, errors="coerce")
    if pd.isna(stamp):
        return "", "", "UNKNOWN"
    local = stamp.tz_convert("Asia/Shanghai").tz_localize(None)
    precision = "DATE_ONLY" if local.time() == dt.time() else "TIMESTAMP"
    return (
        local.strftime("%Y-%m-%d %H:%M:%S"),
        local.date().isoformat(),
        precision,
    )


def _pdf_url(value: object) -> str:
    text = str(value or "").strip().lstrip("/")
    if not text:
        return ""
    if text.startswith(("http://", "https://")):
        return text.replace("http://", "https://", 1)
    return CNINFO_PDF_ROOT + text


def normalise_cninfo_page(
    page: dict,
    *,
    query_keyword: str,
    fetched_at: str,
) -> pd.DataFrame:
    """Retain stable CNInfo identity and attachment paths from one API page."""
    announcements = page.get("announcements", []) if isinstance(page, dict) else []
    rows: list[dict] = []
    for item in announcements or []:
        title = clean_title(item.get("announcementTitle", ""))
        document_type = classify_balance_title(title)
        if document_type == "IGNORE":
            continue
        announcement_time, announcement_date, precision = _timestamp_from_millis(
            item.get("announcementTime")
        )
        announcement_id = str(item.get("announcementId", "") or "").strip()
        url = _pdf_url(item.get("adjunctUrl", ""))
        if not announcement_id or not announcement_date or not url:
            continue
        source_code = str(item.get("secCode", "") or "").strip()
        source_code = source_code.zfill(6) if source_code.isdigit() else ""
        rows.append({
            "source": "CNINFO",
            "source_stock_code": source_code,
            "source_stock_name": clean_title(item.get("secName", "")),
            "announcement_id": announcement_id,
            "announcement_time": announcement_time,
            "announcement_date": announcement_date,
            "time_precision": precision,
            "announcement_title": title,
            "document_type": document_type,
            "pdf_url": url,
            "adjunct_size_kb": item.get("adjunctSize", ""),
            "query_keyword": query_keyword,
            "fetched_at": fetched_at,
            "download_status": "",
            "pdf_sha256": "",
            "text_chars": "",
            "parsed_at": "",
            "error": "",
        })
    return pd.DataFrame(rows, columns=METADATA_COLUMNS)


def _parse_chinese_date(value: str) -> str:
    match = re.search(r"(\d{4})年(\d{1,2})月(\d{1,2})日", value)
    if not match:
        return ""
    try:
        return dt.date(*(int(part) for part in match.groups())).isoformat()
    except ValueError:
        return ""


def _number_to_yuan(number: str, unit: str) -> float | None:
    normalised = number.replace("，", ",").strip().rstrip(",")
    if "," in normalised and not re.fullmatch(
        r"\d{1,3}(?:,\d{3})+(?:\.\d+)?",
        normalised,
    ):
        return None
    cleaned = normalised.replace(",", "")
    try:
        value = float(cleaned)
    except ValueError:
        return None
    clean_unit = str(unit or "").replace("人民币", "")
    multiplier = {
        "元": 1.0,
        "万元": 10_000.0,
        "亿元": 100_000_000.0,
    }.get(clean_unit)
    if multiplier is None or value <= 0:
        return None
    return value * multiplier


BALANCE_PATTERNS = (
    (
        "UNCONVERTED_AMOUNT",
        re.compile(
            r"尚未(?:转股|换股)(?:的|之)?"
            r"(?:“[^”]{1,24}”|\"[^\"]{1,24}\"|"
            r"[A-Za-z0-9\u4e00-\u9fff]{1,16}转债|"
            r"可转换公司债券|可转债)?"
            r"(?:票面)?(?:总)?金额(?:为|：|:)?(?:面值)?(?:人民币)?"
            r"([0-9][0-9,，.]*)"
            r"(亿元|万元|元|人民币元|元人民币)"
        ),
    ),
    (
        "UNCONVERTED_FACE_VALUE",
        re.compile(
            r"尚未转股(?:的|之)?"
            r"(?:“[^”]{1,24}”|\"[^\"]{1,24}\"|"
            r"[A-Za-z0-9\u4e00-\u9fff]{1,16}转(?:债|0?2)|"
            r"可转换公司债券|可转债)?"
            r"(?:人民币)?(?:票面|面值)(?:总)?(?:金额|总额)?"
            r"(?:为|：|:)?(?:人民币)?"
            r"([0-9][0-9,，.]*)"
            r"(亿元|万元|元|人民币元|元人民币)"
        ),
    ),
    (
        "AMOUNT_BEFORE_UNCONVERTED",
        re.compile(
            r"(?:尚有|剩余)([0-9][0-9,，.]*)"
            r"(亿元|万元|元|人民币元|元人民币)"
            r"(?:的)?债券(?:尚)?未转股"
        ),
    ),
    (
        "UNCONVERTED_BALANCE",
        re.compile(
            r"(?:未转股|尚未转股)(?:的|之)?(?:可转换公司债券|可转债)?"
            r"(?:票面)?(?:总)?余额(?:为|：|:)"
            r"(?:人民币)?([0-9][0-9,，.]*)"
            r"(亿元|万元|元|人民币元|元人民币)"
        ),
    ),
    (
        "REMAINING_BALANCE",
        re.compile(
            r"(?:剩余|尚余)(?:的|之)?(?:可转换公司债券|可转债)?"
            r"(?:票面)?(?:总)?(?:金额|余额)(?:为|：|:)?"
            r"(?:人民币)?([0-9][0-9,，.]*)"
            r"(亿元|万元|元|人民币元|元人民币)"
        ),
    ),
    (
        "CB_BALANCE",
        re.compile(
            r"(?:可转换公司债券|可转债)(?:的)?(?:票面)?(?:总)?余额"
            r"(?:为|：|:)(?:人民币)?([0-9][0-9,，.]*)"
            r"(亿元|万元|元|人民币元|元人民币)"
        ),
    ),
    (
        "REMAINING_FACE_AMOUNT",
        re.compile(
            r"(?:剩余|尚余|尚有)"
            r"[^。；;]{0,100}?"
            r"(?:剩余)?(?:可转换公司债券|可转债)?"
            r"(?:对应)?票面(?:总)?(?:金额|总额)"
            r"(?:为|：|:)?(?:人民币)?"
            r"([0-9][0-9,，.]*)"
            r"(亿元|万元|元|人民币元|元人民币)"
        ),
    ),
    (
        "NAMED_CB_BALANCE",
        re.compile(
            r"(?:[A-Za-z0-9\u4e00-\u9fff]{1,20}转(?:债|0?2)"
            r"[”\"]?|可转换公司债券|可转债)"
            r"(?:的)?(?:剩余)?(?:总面值|余额)"
            r"(?:为|：|:)(?:人民币)?"
            r"([0-9][0-9,，.]*)"
            r"(亿元|万元|元|人民币元|元人民币)"
        ),
    ),
    (
        "REMAINING_TOTAL_FACE",
        re.compile(
            r"(?:剩余|尚余|尚有)"
            r"[^。；;]{0,80}?"
            r"(?:总面值|票面总额|票面总金额)"
            r"(?:为|：|:)?(?:人民币)?"
            r"([0-9][0-9,，.]*)"
            r"(亿元|万元|元|人民币元|元人民币)"
        ),
    ),
    (
        "RMB_AMOUNT_NO_SUFFIX",
        re.compile(
            r"(?:尚未转股|未转股|剩余|尚余)"
            r"[^。；;]{0,80}?"
            r"(?:金额|余额)(?:为|：|:)人民币"
            r"([0-9][0-9,，.]*)"
            r"(?![0-9,，.]|万|亿|元)"
            r"()"
        ),
    ),
)

CB_CODE_PREFIXES = (
    "110", "111", "113", "118", "123", "124", "125", "126", "127", "128",
)


def _bond_codes(text: str) -> list[str]:
    codes = re.findall(
        r"(?:(?:转债|债券)(?:证券)?代码|证券代码)"
        r"(?:为|：|:)?(\d{6})(?!\d)",
        text,
    )
    return sorted({
        code for code in codes if code.startswith(CB_CODE_PREFIXES)
    })


def _effective_date_before(text: str, position: int) -> str:
    prefix = text[max(0, position - 800):position]
    candidates: list[tuple[int, str]] = []
    for match in re.finditer(
        r"(?:截至|截止至|截止)(\d{4}年\d{1,2}月\d{1,2}日)",
        prefix,
    ):
        parsed = _parse_chinese_date(match.group(1))
        if parsed:
            candidates.append((match.end(), parsed))
    for match in re.finditer(
        r"自\d{4}年\d{1,2}月\d{1,2}日"
        r"至(\d{4}年\d{1,2}月\d{1,2}日)期间",
        prefix,
    ):
        parsed = _parse_chinese_date(match.group(1))
        if parsed:
            candidates.append((match.end(), parsed))

    quarter_map = {
        "一": 1, "二": 2, "三": 3, "四": 4,
        "1": 1, "2": 2, "3": 3, "4": 4,
    }
    for match in re.finditer(
        r"(?:截至|截止至|截止)"
        r"(\d{4})年(?:第)?([一二三四1234])季度末",
        prefix,
    ):
        year_text, quarter_text = match.groups()
        quarter = quarter_map[quarter_text]
        month = quarter * 3
        next_month = dt.date(
            int(year_text) + (1 if month == 12 else 0),
            1 if month == 12 else month + 1,
            1,
        )
        candidates.append((
            match.end(),
            (next_month - dt.timedelta(days=1)).isoformat(),
        ))
    return max(candidates, default=(-1, ""))[1]


def _effective_date_after(text: str, position: int) -> str:
    """Read only an explicit nearby conversion-period end after a summary."""
    suffix = text[position:position + 4_000]
    candidates: list[tuple[int, str]] = []
    patterns = (
        re.compile(
            r"(?:本次)?[^。；;]{0,40}?(?:转股|换股)期间"
            r"(?:为|：|:)?(?:自)?\d{4}年\d{1,2}月\d{1,2}日"
            r"(?:起)?至(\d{4}年\d{1,2}月\d{1,2}日)"
        ),
        re.compile(
            r"自\d{4}年\d{1,2}月\d{1,2}日"
            r"至(\d{4}年\d{1,2}月\d{1,2}日)期间"
        ),
    )
    for pattern in patterns:
        for match in pattern.finditer(suffix):
            parsed = _parse_chinese_date(match.group(1))
            if parsed:
                candidates.append((match.start(), parsed))
    return min(candidates, default=(len(suffix) + 1, ""))[1]


def _quarter_end_from_title(title: object) -> str:
    text = clean_title(title)
    match = re.search(
        r"(\d{4})年(?:第)?([一二三四1234])季度",
        text,
    )
    if not match:
        return ""
    quarter_map = {
        "一": 1, "二": 2, "三": 3, "四": 4,
        "1": 1, "2": 2, "3": 3, "4": 4,
    }
    year = int(match.group(1))
    month = quarter_map[match.group(2)] * 3
    next_month = dt.date(
        year + (1 if month == 12 else 0),
        1 if month == 12 else month + 1,
        1,
    )
    return (next_month - dt.timedelta(days=1)).isoformat()


def _candidate_effective_date(
    text: str,
    position: int,
    title: object,
) -> str:
    """Prefer a nearby body date and otherwise fall back to the title."""
    body_date = _effective_date_before(text, position)
    title_date = _quarter_end_from_title(title)
    return body_date or title_date or _effective_date_after(text, position)


def _observation_row(meta: pd.Series) -> dict:
    return {
        "source": str(meta.get("source", "CNINFO") or "CNINFO"),
        "source_announcement_id": str(meta.get("announcement_id", "") or ""),
        "source_stock_code": str(meta.get("source_stock_code", "") or ""),
        "bond_code": "",
        "effective_date": "",
        "first_public_at": str(
            meta.get("announcement_time", "") or meta.get("announcement_date", "")
        ),
        "time_precision": str(meta.get("time_precision", "") or ""),
        "availability_rule": "NEXT_TRADING_DAY",
        "outstanding_balance": pd.NA,
        "outstanding_balance_yuan": pd.NA,
        "balance_unit": "CNY",
        "event_type": "CONVERSION",
        "document_type": str(meta.get("document_type", "PERIODIC_CONVERSION") or ""),
        "revision_version": "",
        "parse_status": "",
        "parse_pattern": "",
        "source_excerpt": "",
        "announcement_title": str(meta.get("announcement_title", "") or ""),
        "pdf_url": str(meta.get("pdf_url", "") or ""),
        "pdf_sha256": str(meta.get("pdf_sha256", "") or ""),
        "parse_version": PARSE_VERSION,
        "issue_size_yuan": "",
        "issue_size_source": "",
        "publication_time_assumption": "",
    }


def extract_balance_observations(text: str, meta: pd.Series) -> pd.DataFrame:
    """Extract one conservative observation, or a review row, from a PDF."""
    base = _observation_row(meta)
    compact = re.sub(r"\s+", "", str(text or "").replace("\uf06c", ""))
    codes = _bond_codes(compact)
    if len(codes) != 1:
        base["parse_status"] = "REVIEW_IDENTITY"
        base["source_excerpt"] = compact[:240]
        return pd.DataFrame([base], columns=OBSERVATION_COLUMNS)
    base["bond_code"] = codes[0]

    title = clean_title(meta.get("announcement_title", ""))
    if re.search(r"更正|更新后|修订", title):
        base["revision_version"] = "CORRECTED"
        if "更正后" in compact:
            compact = compact.rsplit("更正后", 1)[1]
    elif "更新前" in title:
        base["revision_version"] = "PRE_UPDATE"
    else:
        base["revision_version"] = "ORIGINAL"

    candidates: list[dict] = []
    for pattern_name, pattern in BALANCE_PATTERNS:
        for match in pattern.finditer(compact):
            unit = match.group(2)
            if pattern_name == "RMB_AMOUNT_NO_SUFFIX" and not unit:
                unit = "元"
            value = _number_to_yuan(match.group(1), unit)
            effective_date = _candidate_effective_date(
                compact,
                match.start(),
                meta.get("announcement_title", ""),
            )
            if value is None:
                continue
            candidates.append({
                "value": value,
                "effective_date": effective_date,
                "pattern": pattern_name,
                "excerpt": compact[max(0, match.start() - 80):match.end() + 80],
            })

    paired_count_amount = re.compile(
        r"(?:剩余|尚余|尚有)[^。；;]{0,40}?"
        r"(?:可转换公司债券|可转债)?(?:张数|数量)?(?:为|：|:)?"
        r"([0-9][0-9,，.]*)张"
        r"[^。；;]{0,40}?"
        r"(?:剩余)?(?:可转换公司债券|可转债)?(?:票面)?(?:总)?"
        r"(?:金额|余额|总额)(?:为|：|:)?(?:人民币)?"
        r"([0-9][0-9,，.]*)"
        r"(亿元|万元|元|人民币元|元人民币)"
    )
    for match in paired_count_amount.finditer(compact):
        count = _number_to_yuan(match.group(1), "元")
        amount = _number_to_yuan(match.group(2), match.group(3))
        if count is None or amount is None:
            continue
        effective_date = _candidate_effective_date(
            compact,
            match.start(),
            meta.get("announcement_title", ""),
        )
        excerpt = compact[max(0, match.start() - 80):match.end() + 80]
        candidates.extend([
            {
                "value": count * 100.0,
                "effective_date": effective_date,
                "pattern": "PAIRED_BOND_COUNT_TIMES_PAR100",
                "excerpt": excerpt,
            },
            {
                "value": amount,
                "effective_date": effective_date,
                "pattern": "PAIRED_REMAINING_AMOUNT",
                "excerpt": excerpt,
            },
        ])

    parenthetical_count_amount = re.compile(
        r"(?:剩余|尚余|尚有)[^。；;]{0,40}?"
        r"(?:可转换公司债券|可转债)?(?:张数|数量|余额)?(?:为|：|:)?"
        r"([0-9][0-9,，.]*)张"
        r"[（(]([0-9][0-9,，.]*)"
        r"(亿元|万元|元|人民币元|元人民币)[）)]"
    )
    for match in parenthetical_count_amount.finditer(compact):
        count = _number_to_yuan(match.group(1), "元")
        amount = _number_to_yuan(match.group(2), match.group(3))
        if count is None or amount is None:
            continue
        effective_date = _candidate_effective_date(
            compact,
            match.start(),
            meta.get("announcement_title", ""),
        )
        excerpt = compact[max(0, match.start() - 80):match.end() + 80]
        candidates.extend([
            {
                "value": count * 100.0,
                "effective_date": effective_date,
                "pattern": "PARENTHETICAL_BOND_COUNT_TIMES_PAR100",
                "excerpt": excerpt,
            },
            {
                "value": amount,
                "effective_date": effective_date,
                "pattern": "PARENTHETICAL_REMAINING_AMOUNT",
                "excerpt": excerpt,
            },
        ])

    par_value_is_100 = bool(re.search(
        r"(?:票面金额(?:为|：|:)?(?:人民币)?"
        r"100(?:\.0+)?元/张"
        r"|每张面值(?:为|：|:)?(?:人民币)?100(?:\.0+)?元)",
        compact,
    ))
    if par_value_is_100:
        count_pattern = re.compile(
            r"(?:(?:剩余|尚余|尚有)[^，。；;]{0,80}?"
            r"|(?:转债|债券)[^，。；;]{0,24}余额(?:为|：|:)?)"
            r"([0-9][0-9,，.]*)张"
        )
        for match in count_pattern.finditer(compact):
            count = _number_to_yuan(match.group(1), "元")
            effective_date = _candidate_effective_date(
                compact,
                match.start(),
                meta.get("announcement_title", ""),
            )
            if count is None:
                continue
            candidates.append({
                "value": count * 100.0,
                "effective_date": effective_date,
                "pattern": "BOND_COUNT_TIMES_PAR100",
                "excerpt": compact[
                    max(0, match.start() - 80):match.end() + 80
                ],
            })

    title_date = _quarter_end_from_title(
        meta.get("announcement_title", "")
    )
    candidate_dates = {
        item["effective_date"]
        for item in candidates
        if item["effective_date"]
    }
    if title_date and len(candidate_dates) == 1:
        only_date = next(iter(candidate_dates))
        if abs((pd.Timestamp(only_date) - pd.Timestamp(title_date)).days) > 3:
            for item in candidates:
                if item["effective_date"] == only_date:
                    item["effective_date"] = title_date

    if not candidates:
        base["parse_status"] = "REVIEW_PARSE"
        base["source_excerpt"] = compact[:240]
        return pd.DataFrame([base], columns=OBSERVATION_COLUMNS)

    dated = [item for item in candidates if item["effective_date"]]
    if not dated:
        base["parse_status"] = "REVIEW_EFFECTIVE_DATE"
        base["source_excerpt"] = candidates[0]["excerpt"]
        return pd.DataFrame([base], columns=OBSERVATION_COLUMNS)

    values = {
        round(float(item["value"]), 2)
        for item in dated
    }
    dates = sorted({
        pd.Timestamp(item["effective_date"])
        for item in dated
    })
    near_equivalent_dates = (
        len(values) == 1
        and dates
        and (dates[-1] - dates[0]).days <= 3
    )
    if len(values) != 1 or not near_equivalent_dates:
        base["parse_status"] = "REVIEW_CONFLICT"
        base["effective_date"] = max(item["effective_date"] for item in dated)
        base["source_excerpt"] = " | ".join(
            dict.fromkeys(item["excerpt"] for item in dated)
        )[:1000]
        return pd.DataFrame([base], columns=OBSERVATION_COLUMNS)

    effective_date = dates[-1].date().isoformat()
    value = next(iter(values))
    first = next(
        item for item in dated
        if item["effective_date"] == effective_date
        and round(float(item["value"]), 2) == value
    )
    base.update({
        "effective_date": effective_date,
        "outstanding_balance": value,
        "outstanding_balance_yuan": value,
        "parse_status": "PARSED",
        "parse_pattern": first["pattern"],
        "source_excerpt": first["excerpt"],
    })
    return pd.DataFrame([base], columns=OBSERVATION_COLUMNS)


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


def _read_csv(path: Path, columns: list[str]) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=columns)
    try:
        return pd.read_csv(path, dtype=str).reindex(columns=columns).fillna("")
    except (OSError, pd.errors.ParserError):
        return pd.DataFrame(columns=columns)


def _archive_cninfo_page(
    page: dict,
    *,
    keyword: str,
    start_date: dt.date,
    end_date: dt.date,
    page_num: int,
    fetched_at: str,
    raw_query_dir: Path,
) -> Path:
    """Retain the exact source response and query identity for later audit."""
    envelope = {
        "source": "CNINFO",
        "query_version": QUERY_VERSION,
        "keyword": keyword,
        "start_date": start_date.isoformat(),
        "end_date": end_date.isoformat(),
        "page_num": page_num,
        "fetched_at": fetched_at,
        "response": page,
    }
    canonical = json.dumps(
        envelope,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    digest = hashlib.sha256(canonical).hexdigest()
    keyword_id = hashlib.sha256(keyword.encode("utf-8")).hexdigest()[:10]
    path = Path(raw_query_dir) / (
        f"{start_date.isoformat()}_{end_date.isoformat()}_"
        f"{keyword_id}_p{page_num:04d}_{digest[:12]}.json"
    )
    if not path.exists():
        _atomic_json(envelope, path)
    return path


def _merge_metadata(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    out = pd.concat([old, new], ignore_index=True).reindex(
        columns=METADATA_COLUMNS
    ).fillna("")
    if out.empty:
        return out
    operational = (
        "download_status", "pdf_sha256", "text_chars", "parsed_at", "error",
    )
    rows: list[pd.Series] = []
    for _, group in out.groupby("announcement_id", sort=False, dropna=False):
        row = group.iloc[-1].copy()
        keywords = sorted({
            value
            for cell in group["query_keyword"].astype(str)
            for value in cell.split("|")
            if value
        })
        row["query_keyword"] = "|".join(keywords)
        for column in operational:
            nonempty = group.loc[group[column].astype(str).ne(""), column]
            if not nonempty.empty:
                row[column] = nonempty.iloc[-1]
        rows.append(row)
    return pd.DataFrame(rows, columns=METADATA_COLUMNS).sort_values(
        ["announcement_date", "announcement_id"]
    ).reset_index(drop=True)


def _request_page(
    session,
    *,
    keyword: str,
    start_date: dt.date,
    end_date: dt.date,
    page_num: int,
    page_size: int = 30,
) -> dict:
    payload = {
        "pageNum": str(page_num),
        "pageSize": str(page_size),
        "column": "szse",
        "tabName": "fulltext",
        "plate": "",
        "stock": "",
        "searchkey": keyword,
        "secid": "",
        "category": "category_bnd_szsh;",
        "trade": "",
        "seDate": f"{start_date.isoformat()}~{end_date.isoformat()}",
        "sortName": "",
        "sortType": "",
        "isHLtitle": "true",
    }
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 Chrome/124 Safari/537.36"
        ),
        "Referer": "https://www.cninfo.com.cn/",
    }
    response = session.post(
        CNINFO_QUERY_URL,
        data=payload,
        headers=headers,
        timeout=30,
    )
    response.raise_for_status()
    value = response.json()
    if not isinstance(value, dict) or "announcements" not in value:
        raise RuntimeError("巨潮公告接口返回结构异常")
    return value


def fetch_cninfo_window(
    keyword: str,
    start_date: dt.date,
    end_date: dt.date,
    *,
    session=None,
    sleep_sec: float = 0.15,
    raw_query_dir: Path | None = RAW_QUERY_DIR,
) -> pd.DataFrame:
    """Fetch every CNInfo page for one bounded query window."""
    if session is None:
        import requests

        session = requests.Session()
    fetched_at = dt.datetime.now(dt.timezone(dt.timedelta(hours=8))).isoformat(
        timespec="seconds"
    )
    def get_page(page_num: int) -> dict:
        last_error: Exception | None = None
        for attempt in range(3):
            try:
                return _request_page(
                    session,
                    keyword=keyword,
                    start_date=start_date,
                    end_date=end_date,
                    page_num=page_num,
                )
            except Exception as exc:  # noqa: BLE001 - bounded network retry
                last_error = exc
                time.sleep(1.0 + attempt)
        if last_error is not None:
            raise last_error
        raise RuntimeError("巨潮公告分页请求未返回结果")

    first = get_page(1)
    if raw_query_dir is not None:
        _archive_cninfo_page(
            first,
            keyword=keyword,
            start_date=start_date,
            end_date=end_date,
            page_num=1,
            fetched_at=fetched_at,
            raw_query_dir=Path(raw_query_dir),
        )
    pages = max(1, int(first.get("totalpages", 1) or 1))
    frames = [
        normalise_cninfo_page(
            first,
            query_keyword=keyword,
            fetched_at=fetched_at,
        )
    ]
    for page_num in range(2, pages + 1):
        page = get_page(page_num)
        if raw_query_dir is not None:
            _archive_cninfo_page(
                page,
                keyword=keyword,
                start_date=start_date,
                end_date=end_date,
                page_num=page_num,
                fetched_at=fetched_at,
                raw_query_dir=Path(raw_query_dir),
            )
        frames.append(normalise_cninfo_page(
            page,
            query_keyword=keyword,
            fetched_at=fetched_at,
        ))
        if sleep_sec:
            time.sleep(sleep_sec)
    return _merge_metadata(pd.DataFrame(columns=METADATA_COLUMNS), pd.concat(
        frames,
        ignore_index=True,
    ))


def discover(
    *,
    start: str = PANEL_START,
    end: str | None = None,
    keywords: Iterable[str] = DEFAULT_KEYWORDS,
    chunk_days: int = DEFAULT_CHUNK_DAYS,
    metadata_path: Path = METADATA_PATH,
    coverage_path: Path = COVERAGE_PATH,
    raw_query_dir: Path = RAW_QUERY_DIR,
    workers: int = 4,
) -> pd.DataFrame:
    """Discover official PDFs in checkpointed date windows."""
    ensure_dirs()
    if workers <= 0:
        raise ValueError("workers must be positive")
    start_day = dt.date.fromisoformat(start)
    end_day = dt.date.fromisoformat(end) if end else dt.date.today()
    if end_day < start_day:
        raise ValueError("结束日期不能早于开始日期")
    if chunk_days <= 0:
        raise ValueError("chunk_days 必须为正数")
    keywords = tuple(dict.fromkeys(str(item).strip() for item in keywords if str(item).strip()))
    if not keywords:
        raise ValueError("至少需要一个公告检索词")

    metadata_path = Path(metadata_path)
    coverage_path = Path(coverage_path)
    old = _read_csv(metadata_path, METADATA_COLUMNS)
    state: dict = {}
    if coverage_path.exists():
        try:
            state = json.loads(coverage_path.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            state = {}
    if state.get("query_version") not in ("", None, QUERY_VERSION):
        raise RuntimeError("余额公告查询版本已改变，请另建缓存或显式迁移")
    completed = set(state.get("completed_queries", []))

    queries: list[tuple[str, str, dt.date, dt.date]] = []
    cursor = start_day
    while cursor <= end_day:
        window_end = min(end_day, cursor + dt.timedelta(days=chunk_days - 1))
        window_key = f"{cursor.isoformat()}~{window_end.isoformat()}"
        for keyword in keywords:
            query_key = f"{window_key}|{keyword}"
            queries.append((query_key, keyword, cursor, window_end))
        cursor = window_end + dt.timedelta(days=1)
    all_query_keys = {item[0] for item in queries}
    pending = [item for item in queries if item[0] not in completed]

    def run_query(item: tuple[str, str, dt.date, dt.date]):
        query_key, keyword, window_start, window_end = item
        fetched = fetch_cninfo_window(
            keyword,
            window_start,
            window_end,
            raw_query_dir=raw_query_dir,
        )
        return query_key, window_end, fetched

    if workers == 1:
        results = (run_query(item) for item in pending)
    else:
        pool = ThreadPoolExecutor(max_workers=workers)
        futures = {
            pool.submit(run_query, item): item[0]
            for item in pending
        }
        results = (future.result() for future in as_completed(futures))

    latest_completed_end = start_day
    try:
        for query_key, window_end, fetched in results:
            old = _merge_metadata(old, fetched)
            _atomic_csv(old, metadata_path)
            completed.add(query_key)
            latest_completed_end = max(latest_completed_end, window_end)
            _atomic_json({
                "query_version": QUERY_VERSION,
                "coverage_start": start_day.isoformat(),
                "covered_through": latest_completed_end.isoformat(),
                "completed_queries": sorted(completed),
                "keywords": list(keywords),
                "metadata_rows": int(len(old)),
                "complete": all_query_keys.issubset(completed),
                "updated_at": dt.datetime.now().isoformat(timespec="seconds"),
            }, coverage_path)
    finally:
        if workers != 1:
            pool.shutdown(wait=True)
    if not pending:
        _atomic_json({
            "query_version": QUERY_VERSION,
            "coverage_start": start_day.isoformat(),
            "covered_through": end_day.isoformat(),
            "completed_queries": sorted(completed),
            "keywords": list(keywords),
            "metadata_rows": int(len(old)),
            "complete": all_query_keys.issubset(completed),
            "updated_at": dt.datetime.now().isoformat(timespec="seconds"),
        }, coverage_path)
    return old


def _extract_pdf_text(payload: bytes) -> str:
    import fitz

    document = fitz.open(stream=payload, filetype="pdf")
    try:
        return "\n".join(page.get_text() for page in document)
    finally:
        document.close()


def _download_pdf(url: str, *, session=None) -> bytes:
    if session is None:
        import requests

        session = requests.Session()
    response = session.get(
        url,
        headers={"Referer": "https://www.cninfo.com.cn/"},
        timeout=45,
    )
    response.raise_for_status()
    payload = response.content
    if not payload.startswith(b"%PDF"):
        raise RuntimeError("公告附件不是有效 PDF")
    return payload


def assign_revision_versions(observations: pd.DataFrame) -> pd.DataFrame:
    out = observations.copy()
    parsed = out["parse_status"].eq("PARSED")
    if parsed.any():
        ordered = out.loc[parsed].sort_values(
            ["bond_code", "effective_date", "first_public_at",
             "source_announcement_id"]
        )
        versions = ordered.groupby(
            ["bond_code", "effective_date"],
            sort=False,
        ).cumcount().add(1).astype(str)
        out.loc[ordered.index, "revision_version"] = versions
    return out


def parse_documents(
    *,
    metadata_path: Path = METADATA_PATH,
    observations_path: Path = OBSERVATIONS_PATH,
    pdf_dir: Path = PDF_DIR,
    sleep_sec: float = 0.1,
    workers: int = 4,
    limit: int | None = None,
    checkpoint_every: int = 50,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Download, hash, parse, and atomically checkpoint bounded batches."""
    if workers <= 0:
        raise ValueError("workers must be positive")
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive")
    if checkpoint_every <= 0:
        raise ValueError("checkpoint_every must be positive")
    metadata_path = Path(metadata_path)
    observations_path = Path(observations_path)
    pdf_dir = Path(pdf_dir)
    metadata = _read_csv(metadata_path, METADATA_COLUMNS)
    if metadata.empty:
        raise FileNotFoundError(f"没有可解析的公告元数据：{metadata_path}")
    observations = _read_csv(observations_path, OBSERVATION_COLUMNS)
    current_parser = observations["parse_version"].eq(PARSE_VERSION)
    done_ids = set(
        observations.loc[
            current_parser,
            "source_announcement_id",
        ].astype(str)
    )
    pdf_dir.mkdir(parents=True, exist_ok=True)

    pending: list[tuple[int, pd.Series]] = []
    for index, item in metadata.iterrows():
        announcement_id = str(item["announcement_id"])
        if announcement_id in done_ids:
            continue
        pending.append((index, item.copy()))
    if limit is not None:
        pending = pending[:limit]

    def parse_one(index: int, item: pd.Series) -> dict:
        announcement_id = str(item["announcement_id"])
        pdf_path = pdf_dir / f"{announcement_id}.pdf"
        try:
            payload = pdf_path.read_bytes() if pdf_path.exists() else b""
            if not payload.startswith(b"%PDF"):
                payload = _download_pdf(str(item["pdf_url"]))
            digest = hashlib.sha256(payload).hexdigest()
            if not pdf_path.exists() or hashlib.sha256(
                pdf_path.read_bytes()
            ).hexdigest() != digest:
                tmp = pdf_path.with_suffix(".pdf.tmp")
                try:
                    tmp.write_bytes(payload)
                    tmp.replace(pdf_path)
                finally:
                    tmp.unlink(missing_ok=True)
            text = _extract_pdf_text(payload)
            meta = item.copy()
            meta["pdf_sha256"] = digest
            parsed = extract_balance_observations(text, meta)
            result = {
                "index": index,
                "announcement_id": announcement_id,
                "status": "PARSED",
                "digest": digest,
                "text_chars": str(len(text)),
                "parsed": parsed,
                "error": "",
            }
        except Exception as exc:  # noqa: BLE001 - preserve per-document failure
            result = {
                "index": index,
                "announcement_id": announcement_id,
                "status": "FAILED",
                "digest": "",
                "text_chars": "",
                "parsed": None,
                "error": f"{type(exc).__name__}: {exc}"[:500],
            }
        if sleep_sec:
            time.sleep(sleep_sec)
        return result

    if workers == 1:
        results = (parse_one(index, item) for index, item in pending)
    else:
        pool = ThreadPoolExecutor(max_workers=workers)
        futures = {
            pool.submit(parse_one, index, item): index
            for index, item in pending
        }
        results = (future.result() for future in as_completed(futures))

    uncheckpointed = 0
    try:
        for result in results:
            index = int(result["index"])
            announcement_id = str(result["announcement_id"])
            if result["status"] == "PARSED":
                parsed = result["parsed"]
                digest = str(result["digest"])
                observations = observations.loc[
                    observations["source_announcement_id"].astype(str).ne(
                        announcement_id
                    )
                ].copy()
                observations = (
                    parsed.copy().reset_index(drop=True)
                    if observations.empty
                    else pd.concat(
                        [observations, parsed],
                        ignore_index=True,
                    )
                )
                done_ids.add(announcement_id)
                metadata.loc[index, [
                    "download_status", "pdf_sha256", "text_chars",
                    "parsed_at", "error",
                ]] = [
                    "PARSED", digest, str(result["text_chars"]),
                    dt.datetime.now().isoformat(timespec="seconds"), "",
                ]
            else:
                metadata.loc[index, [
                    "download_status", "parsed_at", "error",
                ]] = [
                    "FAILED",
                    dt.datetime.now().isoformat(timespec="seconds"),
                    str(result["error"]),
                ]
            uncheckpointed += 1
            if uncheckpointed >= checkpoint_every:
                observations = assign_revision_versions(observations)
                _atomic_csv(observations, observations_path)
                _atomic_csv(metadata, metadata_path)
                uncheckpointed = 0
    finally:
        if uncheckpointed:
            observations = assign_revision_versions(observations)
            _atomic_csv(observations, observations_path)
            _atomic_csv(metadata, metadata_path)
        if workers != 1:
            pool.shutdown(wait=True)
    return metadata, observations


def audit_balance_coverage(
    observations: pd.DataFrame,
    universe: pd.DataFrame,
    *,
    as_of: str | None = None,
    min_coverage: float = MIN_COVERAGE_GATE,
    freshness_days: int | None = BALANCE_FRESHNESS_DAYS,
    panel_start: str = PANEL_START,
    audit_lag_days: int = 0,
) -> dict:
    """Measure PIT coverage against the full known historical bond universe."""
    if not 0 < min_coverage <= 1:
        raise ValueError("min_coverage must be in (0, 1]")
    if freshness_days is not None and freshness_days <= 0:
        raise ValueError("freshness_days must be positive")
    if audit_lag_days < 0:
        raise ValueError("audit_lag_days must be nonnegative")

    obs = observations.copy()
    uni = universe.copy()
    for column in (
        "bond_code", "parse_status", "effective_date", "first_public_at",
        "outstanding_balance_yuan",
    ):
        if column not in obs.columns:
            obs[column] = ""
    for column in ("bond_code", "conv_start_date", "last_trade_date"):
        if column not in uni.columns:
            uni[column] = ""

    obs["bond_code"] = obs["bond_code"].astype(str).str.strip().str.zfill(6)
    obs["effective_date_dt"] = pd.to_datetime(
        obs["effective_date"],
        errors="coerce",
    )
    obs["first_public_at_dt"] = pd.to_datetime(
        obs["first_public_at"],
        errors="coerce",
    )
    obs["balance"] = pd.to_numeric(
        obs["outstanding_balance_yuan"],
        errors="coerce",
    )
    parsed = obs["parse_status"].eq("PARSED")
    valid_identity = obs["bond_code"].str.fullmatch(r"\d{6}", na=False)
    valid = (
        parsed
        & valid_identity
        & obs["effective_date_dt"].notna()
        & obs["first_public_at_dt"].notna()
        & obs["balance"].gt(0)
    )
    chronology_violation = (
        valid
        & obs["effective_date_dt"].gt(obs["first_public_at_dt"])
    )
    valid &= ~chronology_violation
    valid_obs = obs.loc[valid].copy()

    uni["bond_code"] = uni["bond_code"].astype(str).str.strip().str.zfill(6)
    uni["conv_start_date_dt"] = pd.to_datetime(
        uni["conv_start_date"],
        errors="coerce",
    )
    uni["last_trade_date_dt"] = pd.to_datetime(
        uni["last_trade_date"],
        errors="coerce",
    )
    uni = uni.loc[
        uni["bond_code"].str.fullmatch(r"\d{6}", na=False)
    ].drop_duplicates("bond_code", keep="last")

    as_of_ts = pd.Timestamp(as_of).normalize() if as_of else pd.Timestamp.today().normalize()
    panel_start_ts = pd.Timestamp(panel_start)
    historical = uni.loc[
        uni["conv_start_date_dt"].notna()
        & uni["conv_start_date_dt"].le(as_of_ts)
        & (
            uni["last_trade_date_dt"].isna()
            | uni["last_trade_date_dt"].ge(panel_start_ts)
        )
    ].copy()
    historical_codes = set(historical["bond_code"])
    parsed_codes = set(valid_obs["bond_code"])
    covered_codes = historical_codes.intersection(parsed_codes)

    delisted = historical.loc[
        historical["last_trade_date_dt"].notna()
        & historical["last_trade_date_dt"].le(as_of_ts)
    ]
    delisted_codes = set(delisted["bond_code"])
    covered_delisted = delisted_codes.intersection(parsed_codes)

    quarter_ends = pd.date_range(
        panel_start_ts,
        as_of_ts,
        freq="QE",
    )
    quarterly: list[dict] = []
    for quarter_end in quarter_ends:
        audit_date = quarter_end + pd.Timedelta(days=audit_lag_days)
        if audit_date > as_of_ts:
            continue
        active = historical.loc[
            historical["conv_start_date_dt"].le(quarter_end)
            & (
                historical["last_trade_date_dt"].isna()
                | historical["last_trade_date_dt"].ge(quarter_end)
            )
        ]
        active_codes = set(active["bond_code"])
        usable_mask = (
            valid_obs["first_public_at_dt"].le(audit_date)
            & valid_obs["effective_date_dt"].le(quarter_end)
        )
        if freshness_days is not None:
            cutoff = quarter_end - pd.Timedelta(days=freshness_days)
            usable_mask &= valid_obs["effective_date_dt"].ge(cutoff)
        usable = valid_obs.loc[usable_mask]
        fresh_codes = active_codes.intersection(set(usable["bond_code"]))
        coverage = (
            len(fresh_codes) / len(active_codes)
            if active_codes else 1.0
        )
        quarterly.append({
            "date": quarter_end.date().isoformat(),
            "audit_date": audit_date.date().isoformat(),
            "active_bonds": len(active_codes),
            "freshly_covered_bonds": len(fresh_codes),
            "coverage": coverage,
        })

    unique_coverage = (
        len(covered_codes) / len(historical_codes)
        if historical_codes else 0.0
    )
    delisted_coverage = (
        len(covered_delisted) / len(delisted_codes)
        if delisted_codes else 1.0
    )
    min_quarterly_coverage = (
        min(item["coverage"] for item in quarterly)
        if quarterly else 0.0
    )
    parse_rate = float(parsed.mean()) if len(obs) else 0.0
    checks = {
        "parse_rate": parse_rate >= min_coverage,
        "historical_unique_bond_coverage": unique_coverage >= min_coverage,
        "delisted_bond_coverage": delisted_coverage >= min_coverage,
        "minimum_quarterly_fresh_coverage": (
            min_quarterly_coverage >= min_coverage
        ),
        "no_effective_date_after_publication": (
            int(chronology_violation.sum()) == 0
        ),
    }
    return {
        "as_of": as_of_ts.date().isoformat(),
        "panel_start": panel_start_ts.date().isoformat(),
        "minimum_required_coverage": min_coverage,
        "freshness_days": freshness_days,
        "audit_lag_days": audit_lag_days,
        "observation_count": int(len(obs)),
        "parsed_observation_count": int(parsed.sum()),
        "valid_observation_count": int(valid.sum()),
        "parse_rate": parse_rate,
        "chronology_violation_count": int(chronology_violation.sum()),
        "historical_bond_count": len(historical_codes),
        "historical_covered_bond_count": len(covered_codes),
        "historical_unique_bond_coverage": unique_coverage,
        "delisted_bond_count": len(delisted_codes),
        "delisted_covered_bond_count": len(covered_delisted),
        "delisted_bond_coverage": delisted_coverage,
        "minimum_quarterly_fresh_coverage": min_quarterly_coverage,
        "quarterly_coverage": quarterly,
        "gate_checks": checks,
        "gate_pass": all(checks.values()),
    }


def _summary(metadata: pd.DataFrame, observations: pd.DataFrame) -> dict:
    parsed = observations["parse_status"].eq("PARSED") if not observations.empty else pd.Series(dtype=bool)
    return {
        "query_version": QUERY_VERSION,
        "parse_version": PARSE_VERSION,
        "announcement_count": int(len(metadata)),
        "downloaded_count": int(metadata["download_status"].eq("PARSED").sum()),
        "download_failed_count": int(metadata["download_status"].eq("FAILED").sum()),
        "parsed_observation_count": int(parsed.sum()),
        "review_count": int((~parsed).sum()) if not observations.empty else 0,
        "unique_bonds_parsed": int(
            observations.loc[parsed, "bond_code"].nunique()
        ) if parsed.any() else 0,
        "parse_rate": (
            float(parsed.mean()) if not observations.empty else 0.0
        ),
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="逐时点可转债剩余余额公告管道")
    parser.add_argument(
        "--stage",
        choices=("discover", "parse", "audit", "all"),
        default="all",
    )
    parser.add_argument("--start", default=PANEL_START)
    parser.add_argument("--end", default=None)
    parser.add_argument("--chunk-days", type=int, default=DEFAULT_CHUNK_DAYS)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--parse-limit", type=int, default=None)
    args = parser.parse_args()

    ensure_dirs()
    metadata = _read_csv(METADATA_PATH, METADATA_COLUMNS)
    if args.stage in {"discover", "all"}:
        metadata = discover(
            start=args.start,
            end=args.end,
            chunk_days=args.chunk_days,
            workers=args.workers,
        )
    observations = _read_csv(OBSERVATIONS_PATH, OBSERVATION_COLUMNS)
    if args.stage in {"parse", "all"}:
        metadata, observations = parse_documents(
            workers=args.workers,
            limit=args.parse_limit,
        )
    state = {}
    if COVERAGE_PATH.exists():
        try:
            state = json.loads(COVERAGE_PATH.read_text(encoding="utf-8"))
        except (OSError, ValueError, TypeError):
            state = {}
    state.update(_summary(metadata, observations))
    universe_path = DATA_DIR / "cb_universe" / "cb_universe_latest.csv"
    if args.stage in {"audit", "all"} and universe_path.exists():
        universe = pd.read_csv(universe_path, dtype={"bond_code": str})
        state["coverage_audit"] = audit_balance_coverage(
            observations,
            universe,
            as_of=args.end,
        )
    _atomic_json(state, COVERAGE_PATH)
    print(json.dumps(_summary(metadata, observations), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
