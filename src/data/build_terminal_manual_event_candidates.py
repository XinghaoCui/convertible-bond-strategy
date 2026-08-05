"""Build review-only terminal events from a frozen official-source register."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import tempfile
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd

from src.config import DATA_DIR, REPO_ROOT
from src.data.corporate_actions import FORMAL_EXIT_TYPES
from src.data.fetch_corporate_action_history import EVENT_COLUMNS


SOURCE_PATH = (
    REPO_ROOT
    / "docs"
    / "factor_library"
    / "terminal_manual_official_sources_2026-07-31.csv"
)
OUTPUT_PATH = (
    DATA_DIR
    / "redemption"
    / "terminal_manual_official_event_candidates.csv"
)
OUTPUT_JSON_PATH = OUTPUT_PATH.with_suffix(".json")
SOURCE_COLUMNS = [
    "bond_code",
    "bond_name",
    "source_stock_code",
    "event_type",
    "event_stage",
    "known_at",
    "announcement_id",
    "announcement_title",
    "announcement_url",
    "followup_url",
    "evidence_note",
]
ALLOWED_EVENT_TYPES = frozenset({
    "OFFICIAL_DELISTING",
    "OFFICIAL_RESTRUCTURING",
}) | frozenset(FORMAL_EXIT_TYPES)
ALLOWED_HOSTS = frozenset({
    "big5.sse.com.cn",
    "disc.static.szse.cn",
    "static.sse.com.cn",
    "static.cninfo.com.cn",
    "www.neeq.com.cn",
    "www.sse.com.cn",
    "www.szse.cn",
})


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _valid_official_url(value: object) -> bool:
    parsed = urlparse(str(value).strip())
    return parsed.scheme == "https" and parsed.hostname in ALLOWED_HOSTS


def build_manual_events(sources: pd.DataFrame) -> pd.DataFrame:
    missing = set(SOURCE_COLUMNS) - set(sources.columns)
    if missing:
        raise ValueError(
            f"manual official source register missing columns: {sorted(missing)}"
        )
    rows = sources.reindex(columns=SOURCE_COLUMNS).fillna("").copy()
    rows["bond_code"] = rows["bond_code"].astype(str).str.zfill(6)
    rows["source_stock_code"] = (
        rows["source_stock_code"].astype(str).str.zfill(6)
    )
    if not rows["bond_code"].str.fullmatch(r"\d{6}").all():
        raise ValueError("manual official source register has invalid bond code")
    if rows["bond_code"].duplicated().any():
        raise ValueError("manual official source register has duplicate bond")
    if not rows["event_type"].isin(ALLOWED_EVENT_TYPES).all():
        raise ValueError("manual official source register has unsupported event")
    known = pd.to_datetime(rows["known_at"], errors="coerce")
    if known.isna().any():
        raise ValueError("manual official source register has invalid known_at")
    if rows["announcement_id"].eq("").any():
        raise ValueError("manual official source register lacks announcement ID")
    if not rows["announcement_url"].map(_valid_official_url).all():
        raise ValueError("manual official source register has non-official URL")
    followup = rows["followup_url"].eq("") | rows["followup_url"].map(
        _valid_official_url
    )
    if not followup.all():
        raise ValueError("manual official source register has invalid follow-up")

    output: list[dict[str, str]] = []
    fetched_at = dt.datetime.now().isoformat(timespec="seconds")
    for row in rows.itertuples(index=False):
        event = {column: "" for column in EVENT_COLUMNS}
        event.update({
            "event_id": (
                f"manual_official_{row.bond_code}_{row.announcement_id}"
            ),
            "announcement_id": row.announcement_id,
            "bond_code": row.bond_code,
            "bond_name": row.bond_name,
            "source_stock_code": row.source_stock_code,
            "event_type": row.event_type,
            "event_stage": row.event_stage,
            "action": "RISK_ONLY",
            "known_at": pd.Timestamp(row.known_at).date().isoformat(),
            "announcement_title": row.announcement_title,
            "announcement_url": row.announcement_url,
            "match_state": "MATCHED",
            "match_method": "MANUAL_OFFICIAL_BODY",
            "evidence_level": "OFFICIAL_BODY_REVIEW",
            "status": "REVIEW_ONLY",
            "fetched_at": fetched_at,
        })
        output.append(event)
    return pd.DataFrame(output, columns=EVENT_COLUMNS)


def _atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    os.close(fd)
    temporary = Path(name)
    try:
        frame.to_csv(temporary, index=False, encoding="utf-8-sig")
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_json(payload: dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp",
        dir=path.parent,
    )
    os.close(fd)
    temporary = Path(name)
    try:
        temporary.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def run(
    *,
    source_path: Path = SOURCE_PATH,
    output_path: Path = OUTPUT_PATH,
    json_path: Path = OUTPUT_JSON_PATH,
) -> dict[str, object]:
    source_path = Path(source_path)
    sources = pd.read_csv(
        source_path,
        dtype=str,
        keep_default_na=False,
    )
    events = build_manual_events(sources)
    _atomic_csv(events, Path(output_path))
    payload: dict[str, object] = {
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "artifact_status": "REVIEW_ONLY",
        "source_path": str(source_path.resolve()),
        "source_sha256": _sha256(source_path),
        "event_count": int(len(events)),
        "bond_codes": sorted(events["bond_code"].astype(str).tolist()),
        "output_path": str(Path(output_path).resolve()),
        "output_sha256": _sha256(Path(output_path)),
        "boundary": (
            "Official event identity only. No effective date, cash amount, "
            "exit price, strategy signal, paper action, or dashboard input."
        ),
    }
    _atomic_json(payload, Path(json_path))
    return payload


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=SOURCE_PATH)
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    parser.add_argument("--json", type=Path, default=OUTPUT_JSON_PATH)
    args = parser.parse_args()
    payload = run(
        source_path=args.source,
        output_path=args.output,
        json_path=args.json,
    )
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
