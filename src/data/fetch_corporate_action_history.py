"""Checkpointed CNInfo history for convertible-bond corporate-action events.

This is deliberately separate from the live redemption guard.  The live cache
answers "what must be blocked now"; this pipeline builds point-in-time research
evidence from PANEL_START onward.  It stores raw announcement identities and a
matched, strategy-independent event table, and commits coverage only after both
artifacts have been replaced successfully.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import re
import time
from pathlib import Path
from typing import Callable, Iterable

import pandas as pd

from src.config import CB_UNIVERSE_DIR, DATA_DIR, PANEL_START, ensure_dirs
from src.data.fetch_redemption_announcements import (
    _first_value,
    _normalise_code,
    _normalise_market_official,
    _text,
    announcement_id_from_url,
    clean_title,
)

HISTORY_DIR = DATA_DIR / "redemption"
RAW_HISTORY_PATH = HISTORY_DIR / "corporate_action_history_raw.csv"
EVENT_HISTORY_PATH = HISTORY_DIR / "corporate_action_history.csv"
HISTORY_COVERAGE_PATH = HISTORY_DIR / "corporate_action_history_coverage.json"
UNIVERSE_PATH = CB_UNIVERSE_DIR / "cb_universe_latest.csv"

HISTORY_QUERY_VERSION = "cninfo_event_history_v1"
HISTORY_INTEGRITY_VERSION = 1
HISTORY_CLASSIFIER_VERSION = "corporate_action_classifier_v2"
DEFAULT_KEYWORDS = ("赎回", "到期", "兑付", "回售", "违约", "清偿")
DEFAULT_CHUNK_DAYS = 366

RAW_COLUMNS = [
    "source_stock_code", "source_stock_name", "announcement_id",
    "announcement_date", "announcement_title", "announcement_url",
    "query_keyword", "fetched_at",
]
EVENT_COLUMNS = [
    "event_id", "announcement_id", "bond_code", "bond_name",
    "source_stock_code", "event_type", "event_stage", "action",
    "known_at", "effective_date", "cash_per_bond", "cash_basis",
    "source_pdf_sha256", "review_fingerprint", "reviewer", "reviewed_at",
    "announcement_title", "announcement_url", "match_state", "match_method",
    "evidence_level", "status", "fetched_at",
]


def classify_stage(title: object, event_type: str) -> str:
    """Separate decision, implementation, reminder, and result documents."""
    text = clean_title(title)
    if not text:
        return "UNKNOWN"
    if any(token in text for token in (
        "结果公告",
        "赎回结果",
        "兑付结果",
        "回售结果",
        "完成公告",
        "摘牌结果",
    )):
        return "RESULT"
    if event_type == "OFFICIAL_NO_REDEEM":
        return "DECISION"
    if any(token in text for token in (
        "实施",
        "赎回暨摘牌",
        "到期兑付暨摘牌",
        "赎回及摘牌",
        "兑付及摘牌",
        "到期赎回及摘牌",
        "现金清偿",
        "清偿暨摘牌",
        "根据重整计划清偿",
    )) or (
        event_type == "OFFICIAL_MATURITY_REDEMPTION"
        and re.search(r"到期.{0,12}(?:兑付|摘牌)", text)
    ) or (
        event_type == "OFFICIAL_REDEEM"
        and re.search(r"赎回.{0,24}(?:转债|可转换公司债券).{0,4}公告", text)
    ):
        return "IMPLEMENTATION"
    if "提示性公告" in text or "提示公告" in text or "第" in text and "次提示" in text:
        return "REMINDER"
    if event_type in {"OFFICIAL_REDEEM", "OFFICIAL_MATURITY_REDEMPTION"}:
        return "DECISION"
    return "NOTICE"


def _event_action(event_type: str) -> str:
    if event_type in {"OFFICIAL_REDEEM", "OFFICIAL_MATURITY_REDEMPTION"}:
        return "EXIT_BLOCK_BUY"
    return "RISK_ONLY"


def _event_id(announcement_id: str, bond_code: str, title: str, known_at: str) -> str:
    if announcement_id:
        return f"cninfo_{announcement_id}_{bond_code or 'unmatched'}"
    payload = f"{bond_code}|{known_at}|{title}".encode("utf-8")
    return f"cninfo_sha1_{hashlib.sha1(payload).hexdigest()[:16]}"


def _normalise_raw(raw: pd.DataFrame, keyword: str, fetched_at: str) -> pd.DataFrame:
    if not isinstance(raw, pd.DataFrame):
        raise TypeError("巨潮历史公告查询未返回 DataFrame")
    if raw.empty:
        return pd.DataFrame(columns=RAW_COLUMNS)
    title_cols = ("公告标题", "announcement_title", "title")
    date_cols = ("公告时间", "announcement_date", "announcementTime")
    url_cols = ("公告链接", "announcement_url", "adjunctUrl")
    code_cols = ("代码", "证券代码", "公司代码", "stock_code", "secCode")
    name_cols = ("简称", "证券简称", "公司简称", "stock_name", "secName")
    if not any(c in raw.columns for c in title_cols):
        raise ValueError("巨潮历史公告缺少标题字段")
    if not any(c in raw.columns for c in date_cols):
        raise ValueError("巨潮历史公告缺少日期字段")
    rows = []
    for _, item in raw.iterrows():
        title = clean_title(_first_value(item, title_cols))
        day = pd.to_datetime(_first_value(item, date_cols), errors="coerce")
        if not title or pd.isna(day):
            continue
        url = _text(_first_value(item, url_cols))
        rows.append({
            "source_stock_code": _normalise_code(_first_value(item, code_cols)),
            "source_stock_name": clean_title(_first_value(item, name_cols)),
            "announcement_id": announcement_id_from_url(url),
            "announcement_date": day.date().isoformat(),
            "announcement_title": title,
            "announcement_url": url,
            "query_keyword": keyword,
            "fetched_at": fetched_at,
        })
    return pd.DataFrame(rows, columns=RAW_COLUMNS)


def build_event_rows(raw: pd.DataFrame, universe: pd.DataFrame,
                     fetched_at: str) -> pd.DataFrame:
    """Strictly match raw metadata and produce a strategy-independent event table."""
    if raw.empty:
        return pd.DataFrame(columns=EVENT_COLUMNS)
    adapter = raw.rename(columns={
        "source_stock_code": "代码",
        "source_stock_name": "简称",
        "announcement_title": "公告标题",
        "announcement_date": "公告时间",
        "announcement_url": "公告链接",
    })
    matched = _normalise_market_official(adapter, universe, fetched_at)
    if matched.empty:
        return pd.DataFrame(columns=EVENT_COLUMNS)
    ids_by_url = {
        str(row["announcement_url"]): str(row.get("announcement_id", ""))
        for _, row in raw.iterrows()
    }
    rows = []
    for _, item in matched.iterrows():
        url = str(item.get("announcement_url", ""))
        announcement_id = ids_by_url.get(url) or announcement_id_from_url(url)
        code = _normalise_code(item.get("bond_code", ""))
        event_type = str(item.get("official_status", "UNKNOWN"))
        match_state = str(item.get("match_state", "UNMATCHED"))
        title = str(item.get("announcement_title", ""))
        known_at = str(item.get("announcement_date", ""))
        status = "ACTIVE" if match_state == "MATCHED" and bool(code) else "REVIEW_ONLY"
        rows.append({
            "event_id": _event_id(announcement_id, code, title, known_at),
            "announcement_id": announcement_id,
            "bond_code": code,
            "bond_name": item.get("bond_name", ""),
            "source_stock_code": _normalise_code(item.get("stock_code", "")),
            "event_type": event_type,
            "event_stage": classify_stage(title, event_type),
            "action": _event_action(event_type),
            "known_at": known_at,
            "effective_date": "",
            "cash_per_bond": "",
            "cash_basis": "",
            "announcement_title": title,
            "announcement_url": url,
            "match_state": match_state,
            "match_method": item.get("match_method", ""),
            "evidence_level": "TITLE_MATCHED" if status == "ACTIVE" else "TITLE_REVIEW",
            "status": status,
            "fetched_at": fetched_at,
        })
    out = pd.DataFrame(rows, columns=EVENT_COLUMNS)
    # A single official document may not drive multiple historical bonds.  Keep
    # such rows for audit, but make them non-executable even if a legacy matcher
    # happened to label each row MATCHED.
    ids = out["announcement_id"].astype(str)
    conflicts = ids.ne("") & ids.map(out[ids.ne("")].groupby("announcement_id")["bond_code"].nunique()).fillna(0).gt(1)
    if conflicts.any():
        out.loc[conflicts, ["status", "evidence_level"]] = ["REVIEW_ONLY", "IDENTITY_CONFLICT"]
    return out.drop_duplicates("event_id", keep="last")


def _read_csv(path: Path, columns: list[str]) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=columns)
    try:
        return pd.read_csv(path, dtype=str).reindex(columns=columns).fillna("")
    except (OSError, pd.errors.ParserError):
        return pd.DataFrame(columns=columns)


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
        tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def history_integrity_payload(
    raw: pd.DataFrame,
    events: pd.DataFrame,
    *,
    raw_path: Path,
    event_path: Path,
) -> dict:
    """Fingerprint both committed artifacts after their atomic replacement."""

    raw_ids = raw["announcement_id"].astype(str).str.strip()
    event_ids = events["event_id"].astype(str).str.strip()
    keyword_counts = (
        raw["query_keyword"].astype(str).value_counts().sort_index().to_dict()
    )
    return {
        "integrity_version": HISTORY_INTEGRITY_VERSION,
        "classifier_version": HISTORY_CLASSIFIER_VERSION,
        "raw_documents": int(len(raw)),
        "matched_events": int(len(events)),
        "raw_unique_announcements": int(raw_ids[raw_ids.ne("")].nunique()),
        "event_unique_ids": int(event_ids[event_ids.ne("")].nunique()),
        "raw_sha256": _sha256(Path(raw_path)),
        "event_sha256": _sha256(Path(event_path)),
        "keyword_document_counts": {
            str(key): int(value) for key, value in keyword_counts.items()
        },
    }


def rebuild_events_from_cache(
    *,
    universe_path: Path = UNIVERSE_PATH,
    raw_path: Path = RAW_HISTORY_PATH,
    event_path: Path = EVENT_HISTORY_PATH,
    coverage_path: Path = HISTORY_COVERAGE_PATH,
) -> pd.DataFrame:
    """Reapply the current classifier to the frozen raw announcement cache."""
    universe_path = Path(universe_path)
    raw_path = Path(raw_path)
    event_path = Path(event_path)
    if not universe_path.exists():
        raise FileNotFoundError(f"缺少可转债全域：{universe_path}")
    if not raw_path.exists():
        raise FileNotFoundError(f"缺少历史公告原始缓存：{raw_path}")
    universe = pd.read_csv(
        universe_path,
        dtype={"bond_code": str, "stock_code": str},
    )
    raw = _read_csv(raw_path, RAW_COLUMNS)
    rebuilt = build_event_rows(
        raw,
        universe,
        dt.datetime.now().isoformat(timespec="seconds"),
    )
    _atomic_csv(rebuilt, event_path)
    state = _read_state(Path(coverage_path))
    state.update(history_integrity_payload(
        raw,
        rebuilt,
        raw_path=raw_path,
        event_path=event_path,
    ))
    state["checked_at"] = dt.datetime.now().isoformat(timespec="seconds")
    _atomic_json(state, Path(coverage_path))
    return rebuilt


def _read_state(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError, TypeError):
        return {}


def _merge_raw(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    out = pd.concat([old, new], ignore_index=True).reindex(columns=RAW_COLUMNS).fillna("")
    ids = out["announcement_id"].astype(str)
    fallback = (
        out["source_stock_code"].astype(str) + "|"
        + out["announcement_date"].astype(str) + "|"
        + out["announcement_title"].astype(str)
    )
    out["_key"] = ids.where(ids.ne(""), fallback)
    return out.drop_duplicates("_key", keep="last").drop(columns="_key").sort_values(
        ["announcement_date", "announcement_id"]
    )


def _merge_events(old: pd.DataFrame, new: pd.DataFrame) -> pd.DataFrame:
    out = pd.concat([old, new], ignore_index=True).reindex(columns=EVENT_COLUMNS).fillna("")
    return out.drop_duplicates("event_id", keep="last").sort_values(
        ["known_at", "bond_code", "event_id"]
    )


def _default_fetcher(keyword: str, start_date: str, end_date: str) -> pd.DataFrame:
    import akshare as ak

    for attempt in range(3):
        try:
            return ak.stock_zh_a_disclosure_report_cninfo(
                symbol="", market="沪深京", keyword=keyword, category="可转债",
                start_date=start_date, end_date=end_date,
            )
        except KeyError as exc:
            # AKShare occasionally raises a column-selection KeyError for a valid
            # CNInfo empty response.  Treat one keyword as empty; the caller still
            # fails closed when every keyword in the chunk is empty.
            if "公告标题" in str(exc) or "announcementId" in str(exc):
                return pd.DataFrame()
            raise
        except Exception as exc:  # noqa: BLE001 - transient CNInfo/JSON glitches are common
            if "JSONDecodeError" not in type(exc).__name__ or attempt == 2:
                raise
            time.sleep(1.5 * (attempt + 1))
    return pd.DataFrame()


def _normalise_keywords(values: Iterable[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(str(value).strip() for value in values if str(value).strip()))


def run(start: str = PANEL_START, end: str | None = None,
        keywords: Iterable[str] = DEFAULT_KEYWORDS,
        chunk_days: int = DEFAULT_CHUNK_DAYS,
        fetcher: Callable[[str, str, str], pd.DataFrame] | None = None,
        universe_path: Path = UNIVERSE_PATH,
        raw_path: Path = RAW_HISTORY_PATH,
        event_path: Path = EVENT_HISTORY_PATH,
        coverage_path: Path = HISTORY_COVERAGE_PATH) -> pd.DataFrame:
    """Fetch history in committed chunks; a failed chunk never advances coverage."""
    ensure_dirs()
    start_day = dt.date.fromisoformat(start)
    end_day = dt.date.fromisoformat(end) if end else dt.date.today()
    if end_day < start_day:
        raise ValueError("历史公告结束日不能早于开始日")
    if chunk_days <= 0:
        raise ValueError("chunk_days 必须为正数")
    keywords = _normalise_keywords(keywords)
    if not keywords:
        raise ValueError("至少需要一个历史公告关键词")
    universe_path = Path(universe_path)
    if not universe_path.exists():
        raise FileNotFoundError(f"缺少可转债全域：{universe_path}")
    universe = pd.read_csv(universe_path, dtype={"bond_code": str, "stock_code": str})

    raw_path, event_path, coverage_path = map(Path, (raw_path, event_path, coverage_path))
    raw_cache = _read_csv(raw_path, RAW_COLUMNS)
    event_cache = _read_csv(event_path, EVENT_COLUMNS)
    state = _read_state(coverage_path)
    valid_state = (
        state.get("query_version") == HISTORY_QUERY_VERSION
        and state.get("coverage_start") == start_day.isoformat()
        and tuple(state.get("keywords", [])) == keywords
    )
    cursor = start_day
    if valid_state:
        try:
            covered = dt.date.fromisoformat(str(state.get("covered_through")))
            if covered >= start_day:
                cursor = covered + dt.timedelta(days=1)
        except (TypeError, ValueError):
            cursor = start_day
    if cursor > end_day:
        return event_cache

    fetch = fetcher or _default_fetcher
    while cursor <= end_day:
        chunk_end = min(end_day, cursor + dt.timedelta(days=chunk_days - 1))
        fetched_at = dt.datetime.now().isoformat(timespec="seconds")
        pieces = []
        raw_count = 0
        for keyword in keywords:
            result = fetch(keyword, cursor.strftime("%Y%m%d"), chunk_end.strftime("%Y%m%d"))
            if not isinstance(result, pd.DataFrame):
                raise TypeError(f"巨潮历史关键词 {keyword!r} 未返回 DataFrame")
            raw_count += len(result)
            pieces.append(_normalise_raw(result, keyword, fetched_at))
        if raw_count == 0:
            raise RuntimeError(
                f"巨潮历史窗口 {cursor}~{chunk_end} {len(keywords)} 类事件关键词全部为空，"
                "拒绝把可疑空响应提交为完整覆盖"
            )
        fresh_raw = pd.concat(pieces, ignore_index=True) if pieces else pd.DataFrame(columns=RAW_COLUMNS)
        fresh_raw = _merge_raw(pd.DataFrame(columns=RAW_COLUMNS), fresh_raw)
        fresh_events = build_event_rows(fresh_raw, universe, fetched_at)
        raw_cache = _merge_raw(raw_cache, fresh_raw)
        event_cache = _merge_events(event_cache, fresh_events)

        _atomic_csv(raw_cache, raw_path)
        _atomic_csv(event_cache, event_path)
        next_state = {
            "coverage_start": start_day.isoformat(),
            "covered_through": chunk_end.isoformat(),
            "target_end": end_day.isoformat(),
            "checked_at": fetched_at,
            "query_version": HISTORY_QUERY_VERSION,
            "keywords": list(keywords),
            "complete": chunk_end >= end_day,
            "last_chunk_raw_rows": int(raw_count),
        }
        next_state.update(history_integrity_payload(
            raw_cache,
            event_cache,
            raw_path=raw_path,
            event_path=event_path,
        ))
        _atomic_json(next_state, coverage_path)
        print(
            f"[corporate_history] {cursor}~{chunk_end}: raw={raw_count}, "
            f"documents={len(raw_cache)}, events={len(event_cache)}"
        )
        cursor = chunk_end + dt.timedelta(days=1)
    return event_cache


def main() -> None:
    parser = argparse.ArgumentParser(description="分段回补逐时点可转债公司行为公告")
    parser.add_argument("--start", default=PANEL_START)
    parser.add_argument("--end", default=None)
    parser.add_argument("--chunk-days", type=int, default=DEFAULT_CHUNK_DAYS)
    parser.add_argument("--keywords", nargs="+", default=list(DEFAULT_KEYWORDS))
    parser.add_argument(
        "--rebuild-events-from-cache",
        action="store_true",
        help="不联网，使用当前分类器从原始公告缓存重建事件表",
    )
    args = parser.parse_args()
    if args.rebuild_events_from_cache:
        rebuilt = rebuild_events_from_cache()
        print(f"[corporate_history] rebuilt events={len(rebuilt)} from raw cache")
    else:
        run(args.start, args.end, args.keywords, args.chunk_days)


if __name__ == "__main__":
    main()
