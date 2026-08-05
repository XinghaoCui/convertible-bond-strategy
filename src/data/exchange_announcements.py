"""Direct SSE and SZSE announcement feeds for live convertible-bond risk checks."""
from __future__ import annotations

import datetime as dt
import json
import queue
import threading
import time
from collections.abc import Callable, Mapping
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

SSE_QUERY_URL = "https://query.sse.com.cn/infodisplay/queryBulletinKzzTipsNew.do"
SSE_STATIC_BASE = "https://static.sse.com.cn"
SZSE_QUERY_URL = "https://www.szse.cn/api/disc/announcement/annList"
SZSE_ATTACHMENT_BASE = "https://disc.static.szse.cn/download"

SSE_QUERY_VERSION = "sse_kzz_v1"
SZSE_QUERY_VERSION = "szse_listed_cb_v3"
SSE_PAGE_SIZE = 100
SZSE_PAGE_SIZE = 50
MAX_DATE_SPAN_DAYS = 89
SZSE_STOCK_BATCH_SIZE = 600
# "转2" covers abbreviated second-generation names such as 中装转2.  A bare
# "清偿" query is intentionally excluded: it returns thousands of unrelated
# issuer-debt notices and weakens unique-issuer matching without adding CB hits.
SZSE_SEARCH_TERMS = ("转债", "可转换", "转2")

RAW_COLUMNS = [
    "代码", "简称", "公告标题", "公告时间", "公告链接", "source",
    "source_announcement_id",
]

JsonRequester = Callable[[str, str, dict[str, object]], Mapping[str, object]]
HTTP_RESPONSE_WALL_SECONDS = 45.0
HTTP_READ_CHUNK_BYTES = 64 * 1024


def _call_with_wall_deadline(
    operation: Callable[[], object],
    *,
    wall_seconds: float = HTTP_RESPONSE_WALL_SECONDS,
) -> object:
    """Bound connection, redirects, and body reads without a writer process."""
    if wall_seconds <= 0:
        raise ValueError("wall_seconds must be positive")
    outcome: queue.Queue[tuple[bool, object]] = queue.Queue(maxsize=1)

    def run() -> None:
        try:
            outcome.put((True, operation()))
        except Exception as exc:  # noqa: BLE001 - re-raised in caller
            outcome.put((False, exc))

    threading.Thread(target=run, daemon=True).start()
    try:
        succeeded, value = outcome.get(timeout=wall_seconds)
    except queue.Empty as exc:
        raise TimeoutError(
            "official JSON request exceeded wall deadline"
        ) from exc
    if not succeeded:
        raise value
    return value


def _read_response_with_deadline(
    response: object,
    *,
    wall_seconds: float = HTTP_RESPONSE_WALL_SECONDS,
) -> bytes:
    """Read a response under a wall-clock cap, including slow trickle bodies."""
    if wall_seconds <= 0:
        raise ValueError("wall_seconds must be positive")
    deadline = time.monotonic() + wall_seconds
    chunks: list[bytes] = []
    read_chunk = getattr(response, "read1", None)
    if not callable(read_chunk):
        read_chunk = response.read
    while True:
        if time.monotonic() >= deadline:
            raise TimeoutError("official JSON response exceeded wall deadline")
        chunk = read_chunk(HTTP_READ_CHUNK_BYTES)
        if not chunk:
            return b"".join(chunks)
        chunks.append(chunk)


def _http_json(
    method: str,
    url: str,
    data: dict[str, object],
    *,
    attempts: int = 3,
    wall_seconds: float = HTTP_RESPONSE_WALL_SECONDS,
) -> Mapping[str, object]:
    """Request one official JSON endpoint with bounded retries."""
    if not isinstance(attempts, int) or isinstance(attempts, bool) or attempts < 1:
        raise ValueError("attempts must be a positive integer")
    method = method.upper()
    headers = {
        "Accept": "application/json, text/javascript, */*; q=0.01",
        "Accept-Encoding": "identity",
        "User-Agent": "Mozilla/5.0 (compatible; ConvertibleBondResearch/1.0)",
    }
    if "sse.com.cn" in url:
        headers["Referer"] = "https://www.sse.com.cn/"
    else:
        headers["Referer"] = "https://www.szse.cn/disclosure/listed/notice/index.html"

    body: bytes | None = None
    request_url = url
    if method == "GET":
        request_url = f"{url}?{urlencode(data, doseq=True)}"
    elif method == "POST":
        request_url = f"{url}?random={time.time():.16f}"
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json; charset=utf-8"
    else:
        raise ValueError(f"不支持的公告请求方法：{method}")

    last_error: Exception | None = None
    for attempt in range(attempts):
        try:
            request = Request(request_url, data=body, headers=headers, method=method)
            def request_once(
                request_to_send: Request = request,
            ) -> Mapping[str, object]:
                with urlopen(  # noqa: S310 - fixed official hosts
                    request_to_send, timeout=25
                ) as response:
                    raw = _read_response_with_deadline(
                        response, wall_seconds=wall_seconds
                    )
                    payload = json.loads(raw.decode("utf-8-sig"))
                if not isinstance(payload, dict):
                    raise ValueError("官方公告接口未返回 JSON 对象")
                return payload

            payload = _call_with_wall_deadline(
                request_once, wall_seconds=wall_seconds
            )
            return payload
        except (HTTPError, URLError, TimeoutError, OSError, ValueError) as exc:
            last_error = exc
            if attempt < attempts - 1:
                time.sleep(0.5 * (2 ** attempt))
    raise RuntimeError(f"官方公告接口连续失败：{url}") from last_error


def _date_chunks(start_date: dt.date, end_date: dt.date) -> list[tuple[dt.date, dt.date]]:
    if start_date > end_date:
        raise ValueError("公告查询开始日期晚于结束日期")
    chunks: list[tuple[dt.date, dt.date]] = []
    cursor = start_date
    while cursor <= end_date:
        chunk_end = min(cursor + dt.timedelta(days=MAX_DATE_SPAN_DAYS), end_date)
        chunks.append((cursor, chunk_end))
        cursor = chunk_end + dt.timedelta(days=1)
    return chunks


def _absolute_url(base: str, value: object) -> str:
    text = "" if value is None else str(value).strip()
    if text.startswith("https://") or text.startswith("http://"):
        return text
    if text.startswith("//"):
        return f"https:{text}"
    return f"{base}/{text.lstrip('/')}" if text else ""


def _as_list(value: object) -> list[object]:
    if isinstance(value, (list, tuple)):
        return list(value)
    if value is None:
        return []
    return [value]


def _dedupe_raw(records: list[dict[str, object]]) -> pd.DataFrame:
    if not records:
        return pd.DataFrame(columns=RAW_COLUMNS)
    frame = pd.DataFrame(records, columns=RAW_COLUMNS).fillna("")
    identity = frame["source_announcement_id"].astype(str)
    fallback = (
        frame["代码"].astype(str) + "|" + frame["公告时间"].astype(str) + "|"
        + frame["公告标题"].astype(str) + "|" + frame["公告链接"].astype(str)
    )
    frame["_identity"] = identity.where(identity.ne(""), fallback)
    return frame.drop_duplicates(["source", "代码", "_identity"], keep="last").drop(
        columns="_identity"
    )


def fetch_sse_announcements(start_date: dt.date, end_date: dt.date,
                            _universe: pd.DataFrame | None = None, *,
                            requester: JsonRequester | None = None) -> pd.DataFrame:
    """Fetch every page from SSE's dedicated convertible-bond announcement feed."""
    request_json = requester or _http_json
    records: list[dict[str, object]] = []
    request_count = 0

    for chunk_start, chunk_end in _date_chunks(start_date, end_date):
        page = 1
        seen_page_ids: set[str] = set()
        while True:
            params: dict[str, object] = {
                "isPagination": "true",
                "pageHelp.pageSize": SSE_PAGE_SIZE,
                "pageHelp.pageNo": page,
                "pageHelp.beginPage": page,
                "pageHelp.endPage": page,
                "pageHelp.cacheSize": 1,
                "beginDate": chunk_start.isoformat(),
                "endDate": chunk_end.isoformat(),
                "companyCode": "",
                "title": "",
            }
            payload = request_json("GET", SSE_QUERY_URL, params)
            request_count += 1
            page_help = payload.get("pageHelp", {})
            if not isinstance(page_help, Mapping):
                raise RuntimeError("上交所公告接口缺少 pageHelp")
            rows = payload.get("result")
            if not isinstance(rows, list):
                rows = page_help.get("data")
            if not isinstance(rows, list):
                raise RuntimeError("上交所公告接口缺少结果列表")
            try:
                total = int(page_help.get("total", len(rows)))
            except (TypeError, ValueError) as exc:
                raise RuntimeError("上交所公告接口总条数字段无效") from exc
            if total > 0 and not rows:
                raise RuntimeError("上交所公告分页在总条数非零时返回空页")

            current_ids: set[str] = set()
            for row in rows:
                if not isinstance(row, Mapping):
                    raise RuntimeError("上交所公告结果包含非对象记录")
                relative_url = row.get("URL", "")
                bulletin_id = str(row.get("ORG_BULLETIN_ID", "") or "").strip()
                file_id = str(relative_url).rsplit("/", 1)[-1]
                source_id = f"{bulletin_id}:{file_id}" if bulletin_id else file_id
                current_ids.add(source_id or json.dumps(dict(row), ensure_ascii=False, sort_keys=True))
                records.append({
                    "代码": row.get("security_Code", ""),
                    "简称": row.get("SECURITY_NAME", ""),
                    "公告标题": row.get("title", ""),
                    "公告时间": row.get("SSEDate", ""),
                    "公告链接": _absolute_url(SSE_STATIC_BASE, relative_url),
                    "source": "SSE",
                    "source_announcement_id": source_id,
                })
            if page > 1 and current_ids and current_ids.issubset(seen_page_ids):
                raise RuntimeError("上交所公告分页重复，无法证明已完整取数")
            seen_page_ids.update(current_ids)
            if page * SSE_PAGE_SIZE >= total:
                if len(seen_page_ids) < total:
                    raise RuntimeError("上交所公告实取条数少于接口总条数")
                break
            page += 1
            if page > 500:
                raise RuntimeError("上交所公告分页超过安全上限")

    frame = _dedupe_raw(records)
    frame.attrs["request_count"] = request_count
    return frame


def _szse_stock_codes(universe: pd.DataFrame) -> list[str]:
    if not isinstance(universe, pd.DataFrame):
        raise TypeError("深交所公告查询需要可转债全域表")
    if "bond_code" not in universe or "stock_code" not in universe:
        raise ValueError("可转债全域表缺少 bond_code 或 stock_code")
    bond_codes = universe["bond_code"].fillna("").astype(str).str.zfill(6)
    stock_codes = universe["stock_code"].fillna("").astype(str).str.zfill(6)
    selected = stock_codes[bond_codes.str.startswith(("123", "127", "128"))]
    return sorted({code for code in selected if code.isdigit() and len(code) == 6})


def fetch_szse_announcements(start_date: dt.date, end_date: dt.date,
                             universe: pd.DataFrame, *,
                             requester: JsonRequester | None = None) -> pd.DataFrame:
    """Fetch SZSE CB announcements by issuer universe and two title-keyword families."""
    request_json = requester or _http_json
    stock_codes = _szse_stock_codes(universe)
    if not stock_codes:
        return pd.DataFrame(columns=RAW_COLUMNS)

    records: list[dict[str, object]] = []
    request_count = 0
    batches = [
        stock_codes[index:index + SZSE_STOCK_BATCH_SIZE]
        for index in range(0, len(stock_codes), SZSE_STOCK_BATCH_SIZE)
    ]
    for chunk_start, chunk_end in _date_chunks(start_date, end_date):
        for batch in batches:
            for search_term in SZSE_SEARCH_TERMS:
                page = 1
                seen_page_ids: set[str] = set()
                while True:
                    body: dict[str, object] = {
                        "seDate": [chunk_start.isoformat(), chunk_end.isoformat()],
                        "channelCode": ["listedNotice_disc"],
                        "stock": batch,
                        "searchKey": [search_term],
                        "pageSize": SZSE_PAGE_SIZE,
                        "pageNum": page,
                    }
                    payload = request_json("POST", SZSE_QUERY_URL, body)
                    request_count += 1
                    rows = payload.get("data")
                    if not isinstance(rows, list):
                        raise RuntimeError("深交所公告接口缺少 data 结果列表")
                    try:
                        total = int(payload.get("announceCount", len(rows)))
                    except (TypeError, ValueError) as exc:
                        raise RuntimeError("深交所公告接口总条数字段无效") from exc
                    if total > 0 and not rows:
                        raise RuntimeError("深交所公告分页在总条数非零时返回空页")

                    current_ids: set[str] = set()
                    for row in rows:
                        if not isinstance(row, Mapping):
                            raise RuntimeError("深交所公告结果包含非对象记录")
                        source_id = str(row.get("annId") or row.get("id") or "").strip()
                        attach_path = row.get("attachPath", "")
                        current_ids.add(source_id or str(attach_path))
                        codes = _as_list(row.get("secCode")) or [""]
                        names = _as_list(row.get("secName"))
                        for index, code in enumerate(codes):
                            name = names[index] if index < len(names) else (names[0] if names else "")
                            records.append({
                                "代码": code,
                                "简称": name,
                                "公告标题": row.get("title", ""),
                                "公告时间": row.get("publishTime", ""),
                                "公告链接": _absolute_url(
                                    SZSE_ATTACHMENT_BASE, attach_path,
                                ),
                                "source": "SZSE",
                                "source_announcement_id": source_id,
                            })
                    if page > 1 and current_ids and current_ids.issubset(seen_page_ids):
                        raise RuntimeError("深交所公告分页重复，无法证明已完整取数")
                    seen_page_ids.update(current_ids)
                    if page * SZSE_PAGE_SIZE >= total:
                        if len(seen_page_ids) < total:
                            raise RuntimeError("深交所公告实取条数少于接口总条数")
                        break
                    page += 1
                    if page > 500:
                        raise RuntimeError("深交所公告分页超过安全上限")

    frame = _dedupe_raw(records)
    frame.attrs["request_count"] = request_count
    return frame
