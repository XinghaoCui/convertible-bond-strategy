"""Extract review-only fields from official CNInfo convertible-bond PDFs.

The output is a sidecar for human review.  It deliberately does not mutate the
live guard or the paper-account corporate-action ledger.
"""
from __future__ import annotations

import argparse
import datetime as dt
import re
import urllib.request
from pathlib import Path

import pandas as pd

from src.config import DATA_DIR, ensure_dirs
from src.data.fetch_corporate_action_history import EVENT_HISTORY_PATH
from src.data.fetch_redemption_announcements import announcement_id_from_url

PDF_EXTRACT_PATH = DATA_DIR / "redemption" / "corporate_action_pdf_extracts.csv"
PDF_EXTRACT_COLUMNS = [
    "event_id", "announcement_id", "bond_code", "announcement_date",
    "pdf_url", "last_trade_date", "record_date", "payment_date",
    "delist_date", "cash_per_bond_gross", "cash_per_bond_personal_net",
    "cash_basis", "no_redeem_start", "no_redeem_end", "parse_status",
    "parse_notes", "parsed_at",
]


def pdf_url_from_announcement(url: object, announcement_date: object,
                              announcement_id: object = "") -> str:
    """Build CNInfo's static PDF URL from either a detail URL or explicit id."""
    ann_id = str(announcement_id or "").strip() or announcement_id_from_url(url)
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
    m = re.search(pattern + r"[^。；;\n]{0,80}?(\d{4}\s*年\s*\d{1,2}\s*月\s*\d{1,2}\s*日|\d{4}[-/.]\d{1,2}[-/.]\d{1,2})", text)
    return _cn_date(m.group(1)) if m else ""


def _first_amount_after(pattern: str, text: str) -> str:
    m = re.search(pattern + r"[^。；;\n]{0,120}?(\d+(?:\.\d+)?)\s*元\s*/?\s*张", text)
    if not m:
        return ""
    return str(float(m.group(1)))


def extract_fields_from_text(text: str) -> dict:
    """Parse common redemption/maturity fields from PDF body text."""
    compact = re.sub(r"\s+", "", text or "")
    gross = _first_amount_after(r"(?:赎回价格|到期赎回价格|兑付价格|兑付兑息金额)", compact)
    personal = ""
    personal_patterns = [
        r"(?:个人投资者|自然人投资者)[^。；;\n]{0,80}?(?:税后|实际取得|实际派发)",
        r"(?:税后赎回价格|税后兑付价格)",
    ]
    for pattern in personal_patterns:
        personal = _first_amount_after(pattern, compact)
        if personal:
            break
    no_redeem_start = no_redeem_end = ""
    m = re.search(
        r"(?:未来|自)[^。；;\n]{0,30}?(\d{4}\s*年\s*\d{1,2}\s*月\s*\d{1,2}\s*日|\d{4}[-/.]\d{1,2}[-/.]\d{1,2})"
        r"[^。；;\n]{0,30}?(?:至|到)"
        r"(\d{4}\s*年\s*\d{1,2}\s*月\s*\d{1,2}\s*日|\d{4}[-/.]\d{1,2}[-/.]\d{1,2})"
        r"[^。；;\n]{0,40}?不(?:提前)?赎回",
        compact,
    )
    if m:
        no_redeem_start, no_redeem_end = _cn_date(m.group(1)), _cn_date(m.group(2))
    return {
        "last_trade_date": _first_date_after(r"(?:最后交易日|最后一个交易日|停止交易日)", compact),
        "record_date": _first_date_after(r"(?:赎回登记日|债权登记日|权益登记日)", compact),
        "payment_date": _first_date_after(r"(?:赎回款发放日|兑付资金发放日|兑付日|付款日)", compact),
        "delist_date": _first_date_after(r"(?:摘牌日|摘牌日期)", compact),
        "cash_per_bond_gross": gross,
        "cash_per_bond_personal_net": personal,
        "cash_basis": "PDF_BODY_GROSS" if gross else "",
        "no_redeem_start": no_redeem_start,
        "no_redeem_end": no_redeem_end,
    }


def text_from_pdf_bytes(data: bytes) -> str:
    """Extract text with PyMuPDF when available."""
    import fitz  # PyMuPDF

    doc = fitz.open(stream=data, filetype="pdf")
    try:
        return "\n".join(page.get_text("text") for page in doc)
    finally:
        doc.close()


def _download(url: str, timeout: int = 20) -> bytes:
    with urllib.request.urlopen(url, timeout=timeout) as response:  # noqa: S310 - official PDF URL
        return response.read()


def parse_pdf_url(url: str) -> tuple[dict, str]:
    data = _download(url)
    text = text_from_pdf_bytes(data)
    return extract_fields_from_text(text), "OK"


def extract_from_events(events: pd.DataFrame, held_only: set[str] | None = None,
                        out_path: Path = PDF_EXTRACT_PATH) -> pd.DataFrame:
    """Extract body fields for event rows into a NEEDS_REVIEW sidecar."""
    ensure_dirs()
    held_only = {str(code).zfill(6) for code in (held_only or set())}
    rows = []
    for _, event in events.fillna("").iterrows():
        code = str(event.get("bond_code", "")).zfill(6)
        if held_only and code not in held_only:
            continue
        ann_id = str(event.get("announcement_id", "")).strip()
        pdf_url = pdf_url_from_announcement(
            event.get("announcement_url", ""),
            event.get("known_at") or event.get("announcement_date", ""),
            ann_id,
        )
        fields = {key: "" for key in PDF_EXTRACT_COLUMNS}
        fields.update({
            "event_id": event.get("event_id", ""),
            "announcement_id": ann_id,
            "bond_code": code,
            "announcement_date": event.get("known_at", ""),
            "pdf_url": pdf_url,
            "parse_status": "MISSING_URL" if not pdf_url else "PENDING",
            "parsed_at": dt.datetime.now().isoformat(timespec="seconds"),
        })
        if not pdf_url:
            fields["parse_notes"] = "missing_pdf_url"
        else:
            try:
                parsed, status = parse_pdf_url(pdf_url)
                fields.update(parsed)
                fields["parse_status"] = "PARSED_NEEDS_REVIEW"
                fields["parse_notes"] = status
            except Exception as exc:  # noqa: BLE001 - keep row for review
                fields["parse_status"] = "ERROR"
                fields["parse_notes"] = repr(exc)
        rows.append(fields)
    out = pd.DataFrame(rows, columns=PDF_EXTRACT_COLUMNS)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    out.to_csv(tmp, index=False, encoding="utf-8-sig")
    tmp.replace(out_path)
    return out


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
    parser.add_argument("--max-docs", type=int, default=None, help="最多解析多少篇，按日期倒序")
    args = parser.parse_args()
    events = pd.read_csv(args.events, dtype=str)
    if args.since:
        known = pd.to_datetime(events.get("known_at"), errors="coerce")
        events = events[known >= pd.Timestamp(args.since)].copy()
    if args.max_docs is not None:
        events["_known"] = pd.to_datetime(events.get("known_at"), errors="coerce")
        events = events.sort_values("_known", ascending=False).head(args.max_docs).drop(columns="_known")
    held = _held_codes() if args.held_only else None
    out = extract_from_events(events, held_only=held)
    print({"rows": len(out), "path": str(PDF_EXTRACT_PATH)})


if __name__ == "__main__":
    main()
