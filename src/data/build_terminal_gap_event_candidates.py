"""Build review-only event candidates from direct exchange gap evidence."""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
from pathlib import Path

import pandas as pd

from src.config import DATA_DIR
from src.data.fetch_corporate_action_history import (
    EVENT_COLUMNS,
    classify_stage,
)
from src.data.fetch_terminal_gap_official import (
    MANIFEST_PATH,
    OUTPUT_CSV as REVIEW_CSV,
    OUTPUT_JSON as REVIEW_JSON,
    UNIVERSE_PATH,
    _read_checkpoint,
    run as validate_review,
)


OUTPUT_CSV = (
    DATA_DIR / "redemption" / "terminal_gap_official_event_candidates.csv"
)
OUTPUT_JSON = (
    DATA_DIR / "redemption" / "terminal_gap_official_event_candidates.json"
)

FORMAL_TERMINAL_TYPES = frozenset({
    "OFFICIAL_REDEEM",
    "OFFICIAL_MATURITY_REDEMPTION",
    "OFFICIAL_DEFAULT",
})
EXPLICIT_MATCH_METHODS = frozenset({
    "BOND_CODE",
    "BOND_NAME",
    "BOND_CODE_NAME",
})
REQUIRED_COLUMNS = {
    "target_bond_code",
    "target_bond_name",
    "target_stock_code",
    "bond_code",
    "official_status",
    "source",
    "source_announcement_id",
    "announcement_date",
    "announcement_title",
    "announcement_url",
    "fetched_at",
    "match_state",
    "match_method",
    "review_status",
}


def _text(value: object) -> str:
    if value is None:
        return ""
    text = str(value).strip()
    return "" if text.lower() in {"", "nan", "none", "<na>"} else text


def _normalise_code(value: object) -> str:
    text = _text(value)
    match = pd.Series([text], dtype="string").str.extract(
        r"^(\d+)(?:\.0)?$",
        expand=False,
    ).iloc[0]
    return str(match).zfill(6) if pd.notna(match) else ""


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _event_id(row: pd.Series) -> str:
    source = _text(row["source"]).lower()
    source_id = _text(row["source_announcement_id"])
    bond_code = _normalise_code(row["target_bond_code"])
    if source_id:
        return f"{source}_{source_id}_{bond_code}"
    payload = "|".join([
        source,
        bond_code,
        _text(row["announcement_date"]),
        _text(row["announcement_title"]),
        _text(row["announcement_url"]),
    ]).encode("utf-8")
    return f"{source}_sha256_{hashlib.sha256(payload).hexdigest()[:24]}_{bond_code}"


def _source_identity(row: pd.Series) -> str:
    source = _text(row["source"]).upper()
    source_id = _text(row["source_announcement_id"])
    if source_id:
        return f"{source}|id:{source_id}"
    return f"{source}|url:{_text(row['announcement_url'])}"


def build_event_candidates(
    review: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Select explicit formal events without creating executable cash."""
    if not isinstance(review, pd.DataFrame):
        raise TypeError("official terminal review must be a DataFrame")
    missing = REQUIRED_COLUMNS - set(review.columns)
    if missing:
        raise ValueError(
            f"official terminal review missing columns: {sorted(missing)}"
        )
    if review.columns.duplicated().any():
        raise ValueError("official terminal review has duplicate columns")

    rows = review.copy().fillna("")
    if not rows["review_status"].eq("REVIEW_ONLY_NOT_EXECUTABLE").all():
        raise ValueError("official terminal review contains a non-review row")
    rows["target_bond_code"] = rows["target_bond_code"].map(_normalise_code)
    rows["bond_code"] = rows["bond_code"].map(_normalise_code)
    rows["source"] = rows["source"].map(_text).str.upper()
    rows["official_status"] = rows["official_status"].map(_text)
    rows["match_state"] = rows["match_state"].map(_text)
    rows["match_method"] = rows["match_method"].map(_text)

    formal = rows["official_status"].isin(FORMAL_TERMINAL_TYPES)
    explicit = (
        rows["match_state"].eq("MATCHED")
        & rows["match_method"].isin(EXPLICIT_MATCH_METHODS)
        & rows["target_bond_code"].ne("")
        & rows["target_bond_code"].eq(rows["bond_code"])
    )
    candidates = rows[formal & explicit].copy()
    candidates["_source_identity"] = candidates.apply(
        _source_identity,
        axis=1,
    )
    identity_counts = candidates.groupby("_source_identity")[
        "target_bond_code"
    ].nunique()
    conflicts = set(identity_counts[identity_counts.gt(1)].index)
    conflict_rows = candidates["_source_identity"].isin(conflicts)
    candidates = candidates[~conflict_rows].copy()

    parsed_dates = pd.to_datetime(
        candidates["announcement_date"],
        errors="coerce",
    )
    valid_source = (
        candidates["source_announcement_id"].map(_text).ne("")
        | candidates["announcement_url"].map(_text).ne("")
    )
    valid = parsed_dates.notna() & valid_source
    invalid_candidate_rows = int((~valid).sum())
    candidates = candidates[valid].copy()
    candidates["_known_at"] = parsed_dates[valid].dt.date.map(
        dt.date.isoformat
    )

    output_rows: list[dict[str, str]] = []
    for _, row in candidates.iterrows():
        event_type = _text(row["official_status"])
        title = _text(row["announcement_title"])
        output_rows.append({
            "event_id": _event_id(row),
            "announcement_id": _text(row["source_announcement_id"]),
            "bond_code": _normalise_code(row["target_bond_code"]),
            "bond_name": _text(row["target_bond_name"]),
            "source_stock_code": _normalise_code(row["target_stock_code"]),
            "event_type": event_type,
            "event_stage": classify_stage(title, event_type),
            "action": (
                "EXIT_BLOCK_BUY"
                if event_type in {
                    "OFFICIAL_REDEEM",
                    "OFFICIAL_MATURITY_REDEMPTION",
                }
                else "RISK_ONLY"
            ),
            "known_at": _text(row["_known_at"]),
            "effective_date": "",
            "cash_per_bond": "",
            "cash_basis": "",
            "announcement_title": title,
            "announcement_url": _text(row["announcement_url"]),
            "match_state": "MATCHED",
            "match_method": _text(row["match_method"]),
            "evidence_level": "EXCHANGE_TITLE_REVIEW",
            "status": "REVIEW_ONLY",
            "fetched_at": _text(row["fetched_at"]),
        })

    events = pd.DataFrame(output_rows, columns=EVENT_COLUMNS)
    if not events.empty:
        duplicate_ids = events["event_id"].duplicated(keep=False)
        if duplicate_ids.any():
            conflicting_events = (
                events.loc[duplicate_ids]
                .groupby("event_id")["bond_code"]
                .nunique()
            )
            if conflicting_events.gt(1).any():
                raise ValueError("event identity maps to multiple bonds")
        events = (
            events.drop_duplicates("event_id", keep="last")
            .sort_values(
                ["known_at", "bond_code", "event_type", "event_id"],
                kind="stable",
            )
            .reset_index(drop=True)
        )

    summary = {
        "input_rows": int(len(rows)),
        "formal_status_rows": int(formal.sum()),
        "explicit_formal_rows_before_conflict_filter": int(
            (formal & explicit).sum()
        ),
        "identity_conflict_rows_excluded": int(conflict_rows.sum()),
        "invalid_candidate_rows_excluded": invalid_candidate_rows,
        "event_rows": int(len(events)),
        "event_bond_count": (
            int(events["bond_code"].nunique()) if not events.empty else 0
        ),
        "issuer_only_formal_rows_excluded": int(
            (
                formal
                & rows["match_method"].eq("UNIQUE_ISSUER")
            ).sum()
        ),
        "same_day_formal_rows_excluded": int(
            (
                formal
                & rows["match_method"].eq("SAME_DAY_EXPLICIT")
            ).sum()
        ),
        "put_rows_excluded": int(
            rows["official_status"].eq("OFFICIAL_PUT").sum()
        ),
    }
    return events.reindex(columns=EVENT_COLUMNS), summary


def _atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    try:
        frame.to_csv(temporary, index=False, encoding="utf-8-sig")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def _atomic_json(payload: dict[str, object], path: Path) -> None:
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


def run(
    *,
    manifest_path: Path = MANIFEST_PATH,
    universe_path: Path = UNIVERSE_PATH,
    review_csv: Path = REVIEW_CSV,
    review_json: Path = REVIEW_JSON,
    output_csv: Path = OUTPUT_CSV,
    output_json: Path = OUTPUT_JSON,
) -> pd.DataFrame:
    """Validate the exchange artifact and publish a review-only event sidecar."""
    review_csv = Path(review_csv)
    review_json = Path(review_json)
    if not review_csv.exists() or not review_json.exists():
        raise FileNotFoundError("completed official terminal review is missing")
    checkpoint = _read_checkpoint(review_json)
    if not bool(checkpoint.get("complete")):
        raise RuntimeError("official terminal review checkpoint is incomplete")
    review = validate_review(
        manifest_path=manifest_path,
        universe_path=universe_path,
        output_csv=review_csv,
        output_json=review_json,
        start_date=_text(checkpoint.get("coverage_start")),
        end_date=_text(checkpoint.get("coverage_end")),
    )
    events, summary = build_event_candidates(review)
    _atomic_csv(events, output_csv)
    payload: dict[str, object] = {
        "artifact_status": "REVIEW_ONLY",
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "selection": {
            "formal_terminal_types": sorted(FORMAL_TERMINAL_TYPES),
            "explicit_match_methods": sorted(EXPLICIT_MATCH_METHODS),
            "issuer_only_matches_allowed": False,
            "put_events_treated_as_terminal": False,
        },
        "summary": summary,
        "inputs": {
            "official_review_csv": str(review_csv.resolve()),
            "official_review_csv_sha256": _file_sha256(review_csv),
            "official_review_json": str(review_json.resolve()),
            "official_review_json_sha256": _file_sha256(review_json),
        },
        "output_csv": str(Path(output_csv).resolve()),
        "output_csv_sha256": _file_sha256(output_csv),
        "boundary": (
            "Title-level exchange evidence only. Every row remains REVIEW_ONLY; "
            "no cash amount, effective date, exit price, strategy signal, paper "
            "action, or dashboard input is created."
        ),
    }
    _atomic_json(payload, output_json)
    print(
        "[terminal-gap-events] "
        f"rows={summary['event_rows']} "
        f"bonds={summary['event_bond_count']} "
        f"issuer_only_excluded={summary['issuer_only_formal_rows_excluded']}"
    )
    return events


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build review-only explicit terminal event candidates",
    )
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    parser.add_argument("--universe", type=Path, default=UNIVERSE_PATH)
    parser.add_argument("--review-csv", type=Path, default=REVIEW_CSV)
    parser.add_argument("--review-json", type=Path, default=REVIEW_JSON)
    parser.add_argument("--output-csv", type=Path, default=OUTPUT_CSV)
    parser.add_argument("--output-json", type=Path, default=OUTPUT_JSON)
    args = parser.parse_args()
    run(
        manifest_path=args.manifest,
        universe_path=args.universe,
        review_csv=args.review_csv,
        review_json=args.review_json,
        output_csv=args.output_csv,
        output_json=args.output_json,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
