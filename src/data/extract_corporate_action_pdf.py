"""Extract review-only fields from official convertible-bond PDFs.

The output is a sidecar for human review.  It deliberately does not mutate the
live guard or the paper-account corporate-action ledger.
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import re
import time
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd
import requests

from src.config import DATA_DIR, ensure_dirs
from src.data.file_lock import exclusive_artifact_lock
from src.data.fetch_corporate_action_history import (
    EVENT_HISTORY_PATH,
    classify_stage,
)
from src.data.fetch_redemption_announcements import announcement_id_from_url

PDF_EXTRACT_PATH = DATA_DIR / "redemption" / "corporate_action_pdf_extracts.csv"
PDF_EXTRACT_COLUMNS = [
    "event_id", "announcement_id", "bond_code", "announcement_date",
    "event_type", "event_stage", "announcement_title",
    "pdf_url", "pdf_sha256", "last_trade_date", "record_date", "payment_date",
    "delist_date", "cash_per_bond_gross", "cash_per_bond_personal_net",
    "put_price_per_bond", "default_recovery_per_bond",
    "cash_basis", "no_redeem_start", "no_redeem_end", "parser_version",
    "parse_status", "parse_notes", "parsed_at",
]
PARSED_FIELD_COLUMNS = [
    "pdf_sha256", "last_trade_date", "record_date", "payment_date", "delist_date",
    "cash_per_bond_gross", "cash_per_bond_personal_net",
    "put_price_per_bond", "default_recovery_per_bond", "cash_basis",
    "no_redeem_start", "no_redeem_end",
]
SUCCESS_STATUSES = frozenset({"PARSED_NEEDS_REVIEW"})
PREFERRED_DOCUMENT_STAGES = frozenset({"IMPLEMENTATION", "RESULT"})
PARSER_VERSION = "official_pdf_v5"
SUPPORTED_PARSER_VERSIONS = frozenset({
    "official_pdf_v2",
    "official_pdf_v3",
    "official_pdf_v4",
    PARSER_VERSION,
})

_SSE_CHALLENGE_POSITIONS = (
    15, 35, 29, 24, 33, 16, 1, 38, 10, 9,
    19, 31, 40, 27, 22, 23, 25, 13, 6, 11,
    39, 18, 20, 8, 14, 21, 32, 26, 2, 30,
    7, 4, 17, 5, 3, 28, 34, 37, 12, 36,
)
_SSE_CHALLENGE_MASK = "3000176000856006061501533003690027800375"
_AMOUNT_CAPTURE = r"(\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?)"

_DATE_PATTERN = (
    r"(?:\d{4}\s*年\s*\d{1,2}\s*月\s*\d{1,2}\s*日"
    r"|\d{4}[-/.]\d{1,2}[-/.]\d{1,2})"
)


def _text(value: object) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    return "" if text.lower() in {"", "nan", "none", "<na>"} else text


def _bond_code(value: object) -> str:
    match = re.search(r"(?<!\d)(\d{6})(?!\d)", _text(value))
    return match.group(1) if match else ""


def pdf_url_from_announcement(url: object, announcement_date: object,
                              announcement_id: object = "") -> str:
    """Keep direct PDFs or build CNInfo's static URL from a detail page."""
    direct_url = _text(url)
    parsed = urlparse(direct_url)
    if (
        parsed.scheme.lower() in {"http", "https"}
        and parsed.path.lower().endswith(".pdf")
    ):
        return direct_url
    ann_id = _text(announcement_id) or announcement_id_from_url(url)
    if not ann_id:
        return ""
    day = pd.to_datetime(announcement_date, errors="coerce")
    if pd.isna(day):
        return ""
    return f"https://static.cninfo.com.cn/finalpage/{day:%Y-%m-%d}/{ann_id}.PDF"


def _cn_date(value: str) -> str:
    value = value.strip()
    m = re.search(r"(\d{4})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日", value)
    if m:
        return f"{int(m.group(1)):04d}-{int(m.group(2)):02d}-{int(m.group(3)):02d}"
    m = re.search(r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})", value)
    if m:
        return f"{int(m.group(1)):04d}-{int(m.group(2)):02d}-{int(m.group(3)):02d}"
    return ""


def _first_date_after(pattern: str, text: str) -> str:
    m = re.search(pattern + rf"[^。；;\n]{{0,80}}?({_DATE_PATTERN})", text)
    return _cn_date(m.group(1)) if m else ""


def _first_date_near(pattern: str, text: str) -> str:
    direct = _first_date_after(pattern, text)
    if direct:
        return direct
    for match in re.finditer(pattern, text):
        prefix = text[max(0, match.start() - 80):match.start()]
        prefix = re.split(r"[。；;\n]", prefix)[-1]
        dates = list(re.finditer(_DATE_PATTERN, prefix))
        if dates:
            return _cn_date(dates[-1].group(0))
    return ""


def _first_amount_after(
    pattern: str,
    text: str,
    *,
    require_per_bond_unit: bool = False,
) -> str:
    suffix = (
        r"\s*元(?:人民币)?(?:（[^）\n]{0,40}）)?\s*/\s*张"
        if require_per_bond_unit
        else r"\s*元(?:人民币)?(?:（[^）\n]{0,40}）)?(?:\s*/?\s*张)?"
    )
    m = re.search(
        pattern + r"[^。；;\n]{0,120}?" + _AMOUNT_CAPTURE + suffix,
        text,
    )
    if not m:
        return ""
    return f"{float(m.group(1).replace(',', '')):.15g}"


def _personal_net_per_bond(text: str) -> str:
    """Normalise tax examples quoted per CNY 1,000 face to one bond."""
    match = re.search(
        r"(?:每千元|每1,?000元(?:面值)?)"
        r"[^。；;\n]{0,180}?"
        r"(?:实际派发(?:赎回|兑付)?金额|税后(?:赎回|兑付)?(?:金额|价格))"
        r"[^。；;\n]{0,60}?"
        + _AMOUNT_CAPTURE
        + r"\s*元",
        text,
    )
    if not match:
        return ""
    per_thousand = float(match.group(1).replace(",", ""))
    return f"{per_thousand / 10:.15g}"


def extract_fields_from_text(text: str) -> dict:
    """Parse common cash and terminal dates from an official PDF body."""
    compact = re.sub(r"\s+", "", text or "")
    gross = _first_amount_after(
        r"(?:赎回价格|到期赎回价格|兑付价格"
        r"|每张兑付金额|每张赎回金额|本息兑付价格)",
        compact,
    )
    if not gross:
        gross = _first_amount_after(
            r"(?:兑付兑息金额|兑付金额|本息兑付金额|兑付本息金额"
            r"|到期兑付金额|到期合计兑付|到期赎回金额)",
            compact,
            require_per_bond_unit=True,
        )
    personal = _personal_net_per_bond(compact)
    personal_patterns = [
        r"(?:个人投资者|自然人投资者)[^。；;\n]{0,80}?(?:税后|实际取得|实际派发)",
        r"(?:税后赎回价格|税后兑付价格)",
    ]
    if not personal:
        for pattern in personal_patterns:
            personal = _first_amount_after(pattern, compact)
            if personal:
                break
    put_price = _first_amount_after(
        r"(?:本次)?(?:回售价格|回售申报价格|回售款价格)",
        compact,
    )
    recovery = _first_amount_after(
        r"(?:(?:每张|每100元面值)[^。；;\n]{0,50}?"
        r"(?:实际)?(?:受偿金额|清偿金额|获偿金额|分配金额)"
        r"|每张[^。；;\n]{0,40}?(?:可获得|获得|应获)"
        r"(?:受偿款|清偿款))",
        compact,
    )
    if not recovery:
        recovery = _first_amount_after(
            r"(?:违约清偿金额|清偿金额|受偿金额"
            r"|违约清偿价格|清偿价格|受偿价格|实际受偿金额)",
            compact,
            require_per_bond_unit=True,
        )
    if gross:
        cash_basis = "PDF_BODY_GROSS"
    elif put_price:
        gross = put_price
        cash_basis = "PDF_BODY_PUT_PRICE"
    elif recovery:
        gross = recovery
        cash_basis = "PDF_BODY_DEFAULT_RECOVERY"
    else:
        cash_basis = ""

    no_redeem_start = no_redeem_end = ""
    m = re.search(
        rf"(?:未来|自)[^。；;\n]{{0,30}}?({_DATE_PATTERN})"
        r"[^。；;\n]{0,30}?(?:至|到)"
        rf"({_DATE_PATTERN})"
        r"[^。；;\n]{0,40}?不(?:提前)?赎回",
        compact,
    )
    if m:
        no_redeem_start, no_redeem_end = _cn_date(m.group(1)), _cn_date(m.group(2))
    return {
        "last_trade_date": _first_date_after(r"(?:最后交易日|最后一个交易日|停止交易日)", compact),
        "record_date": _first_date_after(
            r"(?:赎回登记日|回售登记日|债权登记日|权益登记日)",
            compact,
        ),
        "payment_date": _first_date_near(
            r"(?:赎回款发放日|投资者赎回资金到账日|投资者赎回款到账日"
            r"|赎回(?:款|资金)到达[^。；;\n]{0,40}?持有人资金账户日"
            r"|回售款发放日|回售资金发放日"
            r"|回售款到账日|回售资金到账日|回售款划付日"
            r"|兑付资金发放日|兑付兑息日|兑付日|付款日|支付日"
            r"|资金发放日"
            r"|清偿款支付日|受偿款发放日)",
            compact,
        ),
        "delist_date": _first_date_near(
            r"(?:摘牌日|摘牌日期|终止上市日|终止上市日期|退市日|退市日期)",
            compact,
        ),
        "cash_per_bond_gross": gross,
        "cash_per_bond_personal_net": personal,
        "put_price_per_bond": put_price,
        "default_recovery_per_bond": recovery,
        "cash_basis": cash_basis,
        "no_redeem_start": no_redeem_start,
        "no_redeem_end": no_redeem_end,
    }


def text_from_pdf_bytes(data: bytes) -> str:
    """Extract PDF text with PyMuPDF, falling back to pure-Python pypdf."""
    try:
        import fitz  # PyMuPDF
    except ImportError:
        from io import BytesIO

        from pypdf import PdfReader

        return "\n".join(
            page.extract_text() or ""
            for page in PdfReader(BytesIO(data)).pages
        )

    doc = fitz.open(stream=data, filetype="pdf")
    try:
        return "\n".join(page.get_text("text") for page in doc)
    finally:
        doc.close()


def _sse_challenge_cookie(text: str) -> str:
    match = re.search(r"var\s+arg1=['\"]([0-9A-Fa-f]{40})['\"]", text)
    if not match:
        return ""
    argument = match.group(1)
    reordered = [""] * len(_SSE_CHALLENGE_POSITIONS)
    for source_index, character in enumerate(argument, start=1):
        for target_index, position in enumerate(_SSE_CHALLENGE_POSITIONS):
            if position == source_index:
                reordered[target_index] = character
                break
    permuted = "".join(reordered)
    if len(permuted) != len(_SSE_CHALLENGE_MASK):
        return ""
    return "".join(
        f"{int(permuted[index:index + 2], 16) ^ int(_SSE_CHALLENGE_MASK[index:index + 2], 16):02x}"
        for index in range(0, len(permuted), 2)
    )


def _download_sse(url: str, timeout: int) -> bytes:
    headers = {
        "Accept": "application/pdf,*/*",
        "Referer": "https://www.sse.com.cn/",
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 Chrome/131.0 Safari/537.36"
        ),
    }
    last_error: Exception | None = None
    for attempt in range(3):
        try:
            session = requests.Session()
            response = session.get(url, headers=headers, timeout=timeout)
            response.raise_for_status()
            if b"%PDF-" in response.content[:1024]:
                return response.content
            cookie = _sse_challenge_cookie(response.text)
            if not cookie:
                raise RuntimeError("SSE PDF response is neither PDF nor known challenge")
            session.cookies.set(
                "acw_sc__v2",
                cookie,
                domain=".sse.com.cn",
                path="/",
            )
            response = session.get(url, headers=headers, timeout=timeout)
            response.raise_for_status()
            if b"%PDF-" not in response.content[:1024]:
                raise RuntimeError("SSE challenge retry did not return a PDF")
            return response.content
        except (requests.RequestException, RuntimeError) as exc:
            last_error = exc
            if attempt < 2:
                time.sleep(0.5 * (2 ** attempt))
    raise RuntimeError("SSE PDF download failed after retries") from last_error


def _download(url: str, timeout: int = 20) -> bytes:
    if urlparse(url).hostname == "static.sse.com.cn":
        return _download_sse(url, timeout)
    headers = {
        "Accept": "application/pdf,*/*",
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 Chrome/131.0 Safari/537.36"
        ),
    }
    last_error: Exception | None = None
    for attempt in range(3):
        try:
            response = requests.get(url, headers=headers, timeout=timeout)
            response.raise_for_status()
            return response.content
        except requests.RequestException as exc:
            last_error = exc
            if attempt < 2:
                time.sleep(0.5 * (2 ** attempt))
    raise RuntimeError("official PDF download failed after retries") from last_error


def parse_pdf_url(url: str) -> tuple[dict, str]:
    data = _download(url)
    if b"%PDF-" not in data[:1024]:
        raise ValueError("official document response is not a PDF")
    text = text_from_pdf_bytes(data)
    fields = extract_fields_from_text(text)
    fields["pdf_sha256"] = hashlib.sha256(data).hexdigest()
    return fields, "OK"


def _stable_event_id(event: pd.Series) -> str:
    event_id = _text(event.get("event_id", ""))
    if event_id:
        return event_id
    code = _bond_code(event.get("bond_code", ""))
    ann_id = _text(event.get("announcement_id", "")) or announcement_id_from_url(
        event.get("announcement_url", ""),
    )
    if ann_id:
        return f"cninfo_{ann_id}_{code or 'unmatched'}"
    payload = "|".join([
        code,
        _text(event.get("known_at", "") or event.get("announcement_date", "")),
        _text(event.get("announcement_title", "")),
        _text(event.get("announcement_url", "")),
    ]).encode("utf-8")
    return f"pdf_sha1_{hashlib.sha1(payload).hexdigest()[:20]}"


def _normalise_events(events: pd.DataFrame) -> pd.DataFrame:
    frame = events.copy().fillna("")
    for column in (
        "event_id", "announcement_id", "bond_code", "known_at",
        "announcement_date", "event_type", "event_stage",
        "announcement_title", "announcement_url",
    ):
        if column not in frame:
            frame[column] = ""
    frame["bond_code"] = frame["bond_code"].map(_bond_code)
    frame["event_type"] = frame["event_type"].map(_text)
    frame["announcement_title"] = frame["announcement_title"].map(_text)
    identity = (
        frame["event_id"].astype(str).str.strip().ne("")
        | frame["announcement_id"].astype(str).str.strip().ne("")
        | frame["bond_code"].astype(str).str.strip().ne("")
        | frame["announcement_title"].astype(str).str.strip().ne("")
        | frame["announcement_url"].astype(str).str.strip().ne("")
    )
    frame = frame[identity].copy()
    stages = []
    for _, event in frame.iterrows():
        stage = _text(event.get("event_stage", "")).upper()
        stages.append(
            stage or classify_stage(
                event.get("announcement_title", ""),
                _text(event.get("event_type", "")),
            )
        )
    frame["event_stage"] = stages
    frame["event_id"] = [
        _stable_event_id(event) for _, event in frame.iterrows()
    ]
    frame["_known"] = pd.to_datetime(
        frame["known_at"].where(frame["known_at"].astype(str).ne(""),
                                frame["announcement_date"]),
        errors="coerce",
    )
    frame["_input_order"] = range(len(frame))
    frame = frame.sort_values(
        ["_known", "_input_order"],
        kind="stable",
        na_position="first",
    ).drop_duplicates("event_id", keep="last")
    return frame


def select_preferred_events(events: pd.DataFrame) -> pd.DataFrame:
    """Keep useful final documents while suppressing repetitive reminders.

    For each bond and event type, keep the latest implementation and result
    document when either exists.  Otherwise retain substantive decisions and
    notices; if a group contains only reminders, keep its latest reminder.
    """
    if events.empty:
        return events.copy()
    frame = _normalise_events(events)
    frame["_group_bond"] = frame["bond_code"].where(
        frame["bond_code"].ne(""),
        "event:" + frame["event_id"],
    )
    frame["_group_type"] = frame["event_type"].where(
        frame["event_type"].ne(""),
        "unknown:" + frame["event_id"],
    )
    selected = []
    for _, group in frame.groupby(
        ["_group_bond", "_group_type"],
        sort=False,
        dropna=False,
    ):
        preferred = group[
            group["event_stage"].isin(PREFERRED_DOCUMENT_STAGES)
        ]
        if not preferred.empty:
            for stage in ("IMPLEMENTATION", "RESULT"):
                stage_rows = preferred[preferred["event_stage"].eq(stage)]
                if not stage_rows.empty:
                    selected.append(stage_rows.sort_values(
                        ["_known", "_input_order"],
                        kind="stable",
                        na_position="first",
                    ).iloc[[-1]])
            continue
        substantive = group[~group["event_stage"].eq("REMINDER")]
        selected.append(
            substantive if not substantive.empty
            else group.sort_values(
                ["_known", "_input_order"],
                kind="stable",
                na_position="first",
            ).iloc[[-1]]
        )
    out = pd.concat(selected, ignore_index=True) if selected else frame.iloc[0:0]
    public_columns = [column for column in out.columns if not column.startswith("_")]
    return out.sort_values(
        ["_known", "bond_code", "event_type", "event_id"],
        kind="stable",
        na_position="first",
    )[public_columns].reset_index(drop=True)


def _normalise_output(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.copy().fillna("")
    for column in PDF_EXTRACT_COLUMNS:
        if column not in out:
            out[column] = ""
    out = out.reindex(columns=PDF_EXTRACT_COLUMNS)
    identity = (
        out["event_id"].astype(str).str.strip().ne("")
        | out["announcement_id"].astype(str).str.strip().ne("")
        | out["pdf_url"].astype(str).str.strip().ne("")
        | out["announcement_title"].astype(str).str.strip().ne("")
    )
    out = out[identity].copy()
    if out.empty:
        return pd.DataFrame(columns=PDF_EXTRACT_COLUMNS)
    out["event_id"] = [
        _stable_event_id(row) for _, row in out.iterrows()
    ]
    out["_success"] = (
        out["parse_status"].isin(SUCCESS_STATUSES)
        & out["parser_version"].eq(PARSER_VERSION)
    )
    out["_parsed"] = pd.to_datetime(out["parsed_at"], errors="coerce")
    out["_row_order"] = range(len(out))
    out = (
        out.sort_values(
            ["event_id", "_success", "_parsed", "_row_order"],
            kind="stable",
            na_position="first",
        )
        .drop_duplicates("event_id", keep="last")
        .sort_values(
            ["announcement_date", "bond_code", "event_type", "event_id"],
            kind="stable",
            na_position="first",
        )
    )
    return out.reindex(columns=PDF_EXTRACT_COLUMNS).reset_index(drop=True)


def _read_existing(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=PDF_EXTRACT_COLUMNS)
    try:
        return _normalise_output(pd.read_csv(path, dtype=str))
    except (OSError, UnicodeError, pd.errors.ParserError) as exc:
        raise RuntimeError(f"cannot safely read existing PDF sidecar: {path}") from exc


def _atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    try:
        frame.to_csv(tmp, index=False, encoding="utf-8-sig")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def _metadata_from_event(event: pd.Series) -> dict[str, str]:
    known_at = _text(
        event.get("known_at", "") or event.get("announcement_date", ""),
    )
    ann_id = _text(event.get("announcement_id", "")) or announcement_id_from_url(
        event.get("announcement_url", ""),
    )
    return {
        "event_id": _stable_event_id(event),
        "announcement_id": ann_id,
        "bond_code": _bond_code(event.get("bond_code", "")),
        "announcement_date": known_at,
        "event_type": _text(event.get("event_type", "")),
        "event_stage": _text(event.get("event_stage", "")).upper(),
        "announcement_title": _text(event.get("announcement_title", "")),
        "pdf_url": pdf_url_from_announcement(
            event.get("announcement_url", ""),
            known_at,
            ann_id,
        ),
    }


def _backfill_metadata(row: pd.Series, metadata: dict[str, str]) -> dict:
    result = {column: _text(row.get(column, "")) for column in PDF_EXTRACT_COLUMNS}
    for column, value in metadata.items():
        if value:
            result[column] = value
    return result


def _can_reuse_success(
    prior: pd.Series,
    metadata: dict[str, str],
) -> bool:
    if _text(prior.get("parse_status", "")) not in SUCCESS_STATUSES:
        return False
    if _text(prior.get("parser_version", "")) != PARSER_VERSION:
        return False
    if not re.fullmatch(
        r"[0-9a-f]{64}",
        _text(prior.get("pdf_sha256", "")).lower(),
    ):
        return False
    for column in ("announcement_id", "bond_code", "pdf_url"):
        if _text(prior.get(column, "")) != _text(metadata.get(column, "")):
            return False
    return True


def _extract_from_events_unlocked(
    events: pd.DataFrame,
    held_only: set[str] | None = None,
    out_path: Path = PDF_EXTRACT_PATH,
    *,
    preferred_only: bool = True,
    retry_success: bool = False,
    max_docs: int | None = None,
    checkpoint_every: int = 10,
) -> pd.DataFrame:
    """Update a recoverable, review-only PDF extraction sidecar.

    Existing rows outside the supplied event batch are retained.  A successful
    event is skipped by default, while ERROR and MISSING_URL rows are retried.
    No parsed row can be promoted beyond PARSED_NEEDS_REVIEW here.
    """
    ensure_dirs()
    if max_docs is not None and max_docs < 0:
        raise ValueError("max_docs must be non-negative")
    if checkpoint_every <= 0:
        raise ValueError("checkpoint_every must be positive")
    out_path = Path(out_path)
    held_only = {
        normalised
        for code in (held_only or set())
        if (normalised := _bond_code(code))
    }
    candidates = _normalise_events(events)
    if held_only:
        candidates = candidates[candidates["bond_code"].isin(held_only)].copy()
    if preferred_only:
        candidates = select_preferred_events(candidates)
    candidate_dates = candidates["known_at"].where(
        candidates["known_at"].astype(str).ne(""),
        candidates["announcement_date"],
    )
    candidates = (
        candidates.assign(
            _extract_known=pd.to_datetime(candidate_dates, errors="coerce"),
        )
        .sort_values(
            ["_extract_known", "event_id"],
            ascending=[False, True],
            kind="stable",
            na_position="last",
        )
        .drop(columns="_extract_known")
    )

    existing = _read_existing(out_path)
    existing_by_id = {
        _text(row["event_id"]): row
        for _, row in existing.iterrows()
    }
    updates: list[dict] = []
    attempts = 0

    def checkpoint() -> None:
        nonlocal existing, updates
        if not updates:
            return
        update_frame = pd.DataFrame(updates, columns=PDF_EXTRACT_COLUMNS)
        existing = _normalise_output(
            pd.concat([existing, update_frame], ignore_index=True)
        )
        _atomic_csv(existing, out_path)
        updates = []

    for _, event in candidates.iterrows():
        did_attempt = False
        metadata = _metadata_from_event(event)
        event_id = metadata["event_id"]
        prior = existing_by_id.get(event_id)
        if (
            prior is not None
            and _can_reuse_success(prior, metadata)
            and not retry_success
        ):
            updates.append(_backfill_metadata(prior, metadata))
            continue
        fields = {key: "" for key in PDF_EXTRACT_COLUMNS}
        fields.update(metadata)
        fields["parser_version"] = PARSER_VERSION
        fields["parsed_at"] = dt.datetime.now().isoformat(timespec="seconds")
        if not metadata["pdf_url"]:
            fields["parse_status"] = "MISSING_URL"
            fields["parse_notes"] = "missing_pdf_url"
        else:
            if max_docs is not None and attempts >= max_docs:
                continue
            attempts += 1
            did_attempt = True
            try:
                parsed, status = parse_pdf_url(metadata["pdf_url"])
                for column in PARSED_FIELD_COLUMNS:
                    fields[column] = _text(parsed.get(column, ""))
                fields["parse_status"] = "PARSED_NEEDS_REVIEW"
                fields["parse_notes"] = _text(status) or "OK"
            except Exception as exc:  # noqa: BLE001 - retain retryable evidence
                fields["parse_status"] = "ERROR"
                fields["parse_notes"] = repr(exc)
        updates.append(fields)
        if did_attempt and attempts % checkpoint_every == 0:
            checkpoint()

    checkpoint()
    if not out_path.exists():
        _atomic_csv(existing, out_path)
    return existing


def extract_from_events(
    events: pd.DataFrame,
    held_only: set[str] | None = None,
    out_path: Path = PDF_EXTRACT_PATH,
    *,
    preferred_only: bool = True,
    retry_success: bool = False,
    max_docs: int | None = None,
    checkpoint_every: int = 10,
) -> pd.DataFrame:
    """Update one PDF sidecar under a single-writer artifact lock."""
    with exclusive_artifact_lock(Path(out_path)):
        return _extract_from_events_unlocked(
            events,
            held_only=held_only,
            out_path=out_path,
            preferred_only=preferred_only,
            retry_success=retry_success,
            max_docs=max_docs,
            checkpoint_every=checkpoint_every,
        )


def _held_codes() -> set[str]:
    path = DATA_DIR / "paper" / "positions_realistic.csv"
    if not path.exists():
        return set()
    frame = pd.read_csv(path, dtype={"bond_code": str})
    return set(frame["bond_code"].astype(str).str.zfill(6)) if "bond_code" in frame else set()


def main() -> None:
    parser = argparse.ArgumentParser(description="解析巨潮官方 PDF 正文字段到待审侧车表")
    parser.add_argument("--events", default=str(EVENT_HISTORY_PATH))
    parser.add_argument("--held-only", action="store_true")
    parser.add_argument("--since", default=None, help="只解析不早于 YYYY-MM-DD 的公告")
    parser.add_argument(
        "--max-docs",
        type=int,
        default=None,
        help="本次最多实际尝试多少篇，按公告日期倒序",
    )
    parser.add_argument(
        "--all-events",
        action="store_true",
        help="不做每券/事件类型优选；默认抑制重复提醒公告",
    )
    parser.add_argument(
        "--retry-success",
        action="store_true",
        help="重新解析已有成功记录；即使重试失败也不会覆盖旧成功记录",
    )
    args = parser.parse_args()
    events = pd.read_csv(args.events, dtype=str)
    if args.since:
        known = pd.to_datetime(events.get("known_at"), errors="coerce")
        events = events[known >= pd.Timestamp(args.since)].copy()
    held = _held_codes() if args.held_only else None
    out = extract_from_events(
        events,
        held_only=held,
        preferred_only=not args.all_events,
        retry_success=args.retry_success,
        max_docs=args.max_docs,
    )
    print({"rows": len(out), "path": str(PDF_EXTRACT_PATH)})


if __name__ == "__main__":
    main()
