"""Build point-in-time outstanding-balance observations from official sources."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import CB_DAILY_DIR, CB_UNIVERSE_DIR, DATA_DIR, ensure_dirs
from src.data.fetch_balance_history import (
    MIN_COVERAGE_GATE,
    OBSERVATION_COLUMNS,
    PARSE_VERSION,
    _atomic_csv,
    _atomic_json,
    _quarter_end_from_title,
    audit_balance_coverage,
)
from src.data.fetch_szse_conversion_history import (
    AVAILABILITY_RULE,
    NORMALIZED_PATH,
    SOURCE_VERSION,
)
from src.data.quality import is_active
from src.data.file_lock import exclusive_artifact_lock

BALANCE_DIR = DATA_DIR / "balance_history"
SZSE_OBSERVATIONS_PATH = BALANCE_DIR / "szse_balance_observations.csv"
SZSE_COVERAGE_PATH = BALANCE_DIR / "szse_balance_coverage.json"
SZSE_LEGACY_BALANCE_PATH = BALANCE_DIR / "szse_legacy_balance_daily.csv"
CNINFO_OBSERVATIONS_PATH = BALANCE_DIR / "balance_observations.csv"
CNINFO_CLEAN_OBSERVATIONS_PATH = (
    BALANCE_DIR / "balance_observations_research_eligible.csv"
)
CNINFO_EXCLUSIONS_PATH = BALANCE_DIR / "balance_observation_exclusions.csv"
CNINFO_COVERAGE_PATH = BALANCE_DIR / "cninfo_balance_coverage.json"
UNIVERSE_PATH = CB_UNIVERSE_DIR / "cb_universe_latest.csv"

SZSE_HISTORY_START = "2023-01-05"
ISSUE_RATIO_TOLERANCE = 0.0001
CONSERVATIVE_CONVERSION_LAG_DAYS = 135
CB_CODE_PREFIXES = (
    "110", "111", "113", "118", "123", "124", "125", "126", "127", "128",
)
CNINFO_AUDIT_VERSION = "cninfo_balance_audit_v2"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _directory_sha256(path: Path) -> str:
    entries = [
        (file.name, _sha256_file(file))
        for file in sorted(Path(path).glob("*.csv"))
    ]
    payload = json.dumps(
        entries, ensure_ascii=False, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def derive_szse_balance_observations(
    conversion_daily: pd.DataFrame,
    universe: pd.DataFrame,
) -> pd.DataFrame:
    """Keep unanchored conversion totals out of absolute-balance research.

    The modern SZSE table is an official conversion-flow source, but its
    cumulative field is not a complete lifetime principal ledger.  In
    particular, it cannot reconstruct conversions before the downloaded
    series, and it does not include putbacks, redemptions, or cancellations.
    Subtracting it from issue size therefore creates a plausible-looking but
    incorrect outstanding balance.

    These rows remain useful for interval reconciliation.  They are emitted as
    explicit review rows with no absolute balance so downstream point-in-time
    factor code cannot consume them by accident.  Absolute observations must
    come from an official balance snapshot or from a separately validated
    anchored flow reconstruction.
    """
    daily = conversion_daily.copy()
    uni = universe.copy()
    required = {
        "bond_code",
        "bond_name",
        "conversion_date",
        "cumulative_converted_face_yuan",
        "cumulative_conversion_ratio",
        "source_file_sha256",
    }
    missing = sorted(required.difference(daily.columns))
    if missing:
        raise ValueError(f"SZSE conversion data missing columns: {missing}")
    for column in ("bond_code", "issue_size"):
        if column not in uni.columns:
            raise ValueError(f"universe missing required column: {column}")

    daily["bond_code"] = (
        daily["bond_code"].astype(str).str.strip().str.zfill(6)
    )
    uni["bond_code"] = (
        uni["bond_code"].astype(str).str.strip().str.zfill(6)
    )
    uni = uni.drop_duplicates("bond_code", keep="last")
    daily = daily.merge(
        uni[["bond_code", "issue_size"]],
        on="bond_code",
        how="left",
        validate="many_to_one",
    )
    daily["cumulative_converted_face_yuan"] = pd.to_numeric(
        daily["cumulative_converted_face_yuan"],
        errors="coerce",
    )
    daily["cumulative_conversion_ratio"] = pd.to_numeric(
        daily["cumulative_conversion_ratio"],
        errors="coerce",
    )
    daily["issue_size_yuan"] = (
        pd.to_numeric(daily["issue_size"], errors="coerce") * 100_000_000.0
    )
    daily["issue_size_source"] = "UNIVERSE_ISSUE_SIZE"

    inferable = (
        daily["issue_size_yuan"].isna()
        & daily["cumulative_converted_face_yuan"].gt(0)
        & daily["cumulative_conversion_ratio"].gt(0)
    )
    daily.loc[inferable, "issue_size_yuan"] = (
        daily.loc[inferable, "cumulative_converted_face_yuan"]
        / daily.loc[inferable, "cumulative_conversion_ratio"]
    )
    daily.loc[
        inferable,
        "issue_size_source",
    ] = "SZSE_REPORTED_RATIO_INFERRED"

    daily["ratio_error"] = (
        daily["cumulative_converted_face_yuan"]
        / daily["issue_size_yuan"]
        - daily["cumulative_conversion_ratio"]
    ).abs()
    daily["outstanding_balance_yuan"] = float("nan")
    daily["parse_status"] = "REVIEW_UNANCHORED_CUMULATIVE_CONVERSION"
    daily.loc[
        daily["cumulative_converted_face_yuan"].isna()
        | daily["cumulative_converted_face_yuan"].lt(0),
        "parse_status",
    ] = "REVIEW_INVALID_CUMULATIVE_CONVERSION"
    daily.loc[
        daily["issue_size_yuan"].notna()
        & daily["ratio_error"].gt(ISSUE_RATIO_TOLERANCE),
        "parse_status",
    ] = "REVIEW_ISSUE_RECONCILIATION"

    dates = pd.to_datetime(daily["conversion_date"], errors="coerce")
    if dates.isna().any():
        raise ValueError("SZSE conversion data contains invalid dates")
    first_public_at = dates.dt.strftime("%Y-%m-%d") + " 23:59:59"
    source_id = (
        "SZSE_DAILY:"
        + daily["bond_code"].astype(str)
        + ":"
        + dates.dt.strftime("%Y-%m-%d")
    )
    excerpts = (
        "cumulative_converted_face_yuan="
        + daily["cumulative_converted_face_yuan"].astype(str)
        + "; cumulative_conversion_ratio="
        + daily["cumulative_conversion_ratio"].astype(str)
        + "; issue_size_source="
        + daily["issue_size_source"].astype(str)
    )
    out = pd.DataFrame({
        "source": "SZSE",
        "source_announcement_id": source_id,
        "source_stock_code": "",
        "bond_code": daily["bond_code"],
        "effective_date": dates.dt.strftime("%Y-%m-%d"),
        "first_public_at": first_public_at,
        "time_precision": "DATE_ONLY",
        "availability_rule": AVAILABILITY_RULE,
        "outstanding_balance": daily["outstanding_balance_yuan"],
        "outstanding_balance_yuan": daily["outstanding_balance_yuan"],
        "balance_unit": "CNY",
        "event_type": "CONVERSION",
        "document_type": "EXCHANGE_DAILY_CONVERSION",
        "revision_version": "1",
        "parse_status": daily["parse_status"],
        "parse_pattern": "UNANCHORED_CUMULATIVE_CONVERSION_NOT_ABSOLUTE",
        "source_excerpt": excerpts,
        "announcement_title": "深交所可转债转股统计",
        "pdf_url": (
            "https://www.szse.cn/market/bond/convertible/index.html"
        ),
        "pdf_sha256": daily["source_file_sha256"],
        "parse_version": SOURCE_VERSION,
        "issue_size_yuan": daily["issue_size_yuan"],
        "issue_size_source": daily["issue_size_source"],
        "publication_time_assumption": (
            "DATE_ONLY_ASSUMED_AFTER_CLOSE; usable next trading day"
        ),
    })
    return out[OBSERVATION_COLUMNS]


def build_daily_activity_universe(
    universe: pd.DataFrame,
    *,
    daily_dir: Path = CB_DAILY_DIR,
    legacy_balance: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict]:
    """Rebuild historical first/last trade dates from actual local price files."""
    daily_dir = Path(daily_dir)
    rows: list[dict] = []
    for path in sorted(daily_dir.glob("*.csv")):
        code = path.stem.strip().zfill(6)
        if not code.isdigit() or len(code) != 6:
            continue
        try:
            dates = pd.read_csv(path, usecols=["date"])["date"]
        except (OSError, ValueError, pd.errors.ParserError):
            continue
        dates = pd.to_datetime(dates, errors="coerce").dropna()
        if dates.empty:
            continue
        rows.append({
            "bond_code": code,
            "daily_first_trade_date": dates.min().date().isoformat(),
            "daily_last_trade_date": dates.max().date().isoformat(),
        })
    activity = pd.DataFrame(rows)
    if activity.empty:
        raise RuntimeError(f"no usable CB daily files under {daily_dir}")

    uni = universe.copy()
    uni["bond_code"] = (
        uni["bond_code"].astype(str).str.strip().str.zfill(6)
    )
    uni = uni.drop_duplicates("bond_code", keep="last")
    activity = activity.merge(
        uni,
        on="bond_code",
        how="left",
        validate="one_to_one",
    )
    active_codes = set(
        uni.loc[is_active(uni), "bond_code"].astype(str)
    )
    universe_start = pd.to_datetime(
        activity.get(
            "conv_start_date",
            pd.Series(index=activity.index, dtype=object),
        ),
        errors="coerce",
    )
    legacy_start = pd.Series(pd.NaT, index=activity.index, dtype="datetime64[ns]")
    legacy_conflict_bonds = 0
    if legacy_balance is not None and not legacy_balance.empty:
        required = {"bond_code", "conversion_start_date"}
        missing = required.difference(legacy_balance.columns)
        if missing:
            raise ValueError(
                "legacy balance missing required columns: "
                f"{sorted(missing)}"
            )
        legacy = legacy_balance.loc[
            :, ["bond_code", "conversion_start_date"]
        ].copy()
        legacy["bond_code"] = (
            legacy["bond_code"].astype(str).str.strip().str.zfill(6)
        )
        legacy["conversion_start_date"] = pd.to_datetime(
            legacy["conversion_start_date"],
            errors="coerce",
        )
        legacy = legacy.dropna(subset=["conversion_start_date"])
        unique_counts = legacy.groupby("bond_code")[
            "conversion_start_date"
        ].nunique()
        conflicting_codes = set(unique_counts[unique_counts.gt(1)].index)
        legacy_conflict_bonds = len(conflicting_codes)
        legacy = legacy.loc[~legacy["bond_code"].isin(conflicting_codes)]
        legacy_dates = (
            legacy.sort_values(["bond_code", "conversion_start_date"])
            .drop_duplicates("bond_code", keep="last")
            .set_index("bond_code")["conversion_start_date"]
        )
        if not legacy_dates.empty:
            legacy_start = pd.to_datetime(
                activity["bond_code"].map(legacy_dates),
                errors="coerce",
            )
    known_start = universe_start.fillna(legacy_start)
    first_trade = pd.to_datetime(
        activity["daily_first_trade_date"],
        errors="coerce",
    )
    proxy_start = first_trade + pd.to_timedelta(
        CONSERVATIVE_CONVERSION_LAG_DAYS,
        unit="D",
    )
    activity["conv_start_date"] = (
        known_start.fillna(proxy_start).dt.strftime("%Y-%m-%d")
    )
    activity["conv_start_date_source"] = "UNIVERSE_REPORTED"
    activity.loc[
        universe_start.isna() & legacy_start.notna(),
        "conv_start_date_source",
    ] = "SZSE_LEGACY_REPORTED"
    activity.loc[
        known_start.isna(),
        "conv_start_date_source",
    ] = f"FIRST_TRADE_PLUS_{CONSERVATIVE_CONVERSION_LAG_DAYS}D"
    activity["last_trade_date"] = activity["daily_last_trade_date"]
    activity.loc[
        activity["bond_code"].isin(active_codes),
        "last_trade_date",
    ] = ""
    quality = {
        "daily_file_bonds": int(len(activity)),
        "current_active_bonds_open_ended": int(
            activity["bond_code"].isin(active_codes).sum()
        ),
        "retired_bonds_with_observed_last_trade": int(
            activity["last_trade_date"].astype(str).ne("").sum()
        ),
        "universe_reported_conversion_start_bonds": int(
            universe_start.notna().sum()
        ),
        "legacy_reported_conversion_start_bonds": int(
            (universe_start.isna() & legacy_start.notna()).sum()
        ),
        "reported_conversion_start_bonds": int(known_start.notna().sum()),
        "proxied_conversion_start_bonds": int(known_start.isna().sum()),
        "legacy_conversion_start_conflict_bonds": legacy_conflict_bonds,
        "conversion_start_proxy_days": CONSERVATIVE_CONVERSION_LAG_DAYS,
        "activity_start_source": (
            "UNIVERSE_REPORTED where available, then exact SZSE legacy "
            "conversion-start dates, otherwise first local trade plus "
            f"{CONSERVATIVE_CONVERSION_LAG_DAYS} days. The proxy equals "
            "the minimum observed lag among the 305 locally reported starts "
            "and is conservative relative to their 166-day median."
        ),
        "activity_end_source": (
            "LAST_DAILY_PRICE_FOR_NONCURRENT_BONDS; current active bonds "
            "remain open-ended"
        ),
    }
    return activity, quality


def build_szse_balance_history(
    *,
    conversion_path: Path = NORMALIZED_PATH,
    universe_path: Path = UNIVERSE_PATH,
    observations_path: Path = SZSE_OBSERVATIONS_PATH,
    coverage_path: Path = SZSE_COVERAGE_PATH,
    cb_daily_dir: Path = CB_DAILY_DIR,
) -> tuple[pd.DataFrame, dict]:
    """Build and audit the recent SZSE-only balance history."""
    ensure_dirs()
    conversion = pd.read_csv(
        conversion_path,
        dtype={"bond_code": str},
    )
    universe = pd.read_csv(
        universe_path,
        dtype={"bond_code": str},
    )
    observations = derive_szse_balance_observations(conversion, universe)
    _atomic_csv(observations, Path(observations_path))

    activity_universe, activity_quality = build_daily_activity_universe(
        universe,
        daily_dir=cb_daily_dir,
    )
    deep_market = activity_universe.loc[
        activity_universe["bond_code"].astype(str).str.strip().str.startswith(
            ("123", "124", "127", "128")
        )
    ].copy()
    latest_date = str(conversion["conversion_date"].max())
    coverage = audit_balance_coverage(
        observations,
        deep_market,
        as_of=latest_date,
        min_coverage=MIN_COVERAGE_GATE,
        freshness_days=None,
        panel_start=SZSE_HISTORY_START,
    )
    coverage.update({
        "scope": "SZSE_ONLY_RECENT",
        "source_history_start": SZSE_HISTORY_START,
        "source_event_rows": int(len(conversion)),
        "source_unique_bonds": int(conversion["bond_code"].nunique()),
        "known_issue_size_rows": int(
            observations["issue_size_source"].eq(
                "UNIVERSE_ISSUE_SIZE"
            ).sum()
        ),
        "ratio_inferred_issue_size_rows": int(
            observations["issue_size_source"].eq(
                "SZSE_REPORTED_RATIO_INFERRED"
            ).sum()
        ),
        "activity_universe_quality": activity_quality,
        "research_boundary": (
            "This gate applies only to SZSE bonds from 2023-01-05. "
            "It does not satisfy the preregistered full-market 2018+ gate."
        ),
    })
    _atomic_json(coverage, Path(coverage_path))
    return observations, coverage


def audit_observation_integrity(
    observations: pd.DataFrame,
    universe: pd.DataFrame,
) -> dict:
    """Flag impossible balances and ambiguous revisions before factor use."""
    obs = observations.copy()
    uni = universe.copy()
    obs["bond_code"] = (
        obs["bond_code"].astype(str).str.strip().str.zfill(6)
    )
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
    parsed = obs.loc[obs["parse_status"].eq("PARSED")].copy()
    parsed = parsed.drop(columns=["issue_size_yuan"], errors="ignore")

    uni["bond_code"] = (
        uni["bond_code"].astype(str).str.strip().str.zfill(6)
    )
    uni["issue_size_yuan"] = (
        pd.to_numeric(uni.get("issue_size"), errors="coerce")
        * 100_000_000.0
    )
    parsed = parsed.merge(
        uni[["bond_code", "issue_size_yuan"]].drop_duplicates(
            "bond_code",
            keep="last",
        ),
        on="bond_code",
        how="left",
        validate="many_to_one",
    )
    invalid_code = ~parsed["bond_code"].str.fullmatch(r"\d{6}", na=False)
    invalid_effective_date = parsed["effective_date_dt"].isna()
    invalid_publication_time = parsed["first_public_at_dt"].isna()
    invalid_balance = parsed["balance"].isna() | ~np.isfinite(
        parsed["balance"]
    )
    blank_source = parsed["source"].fillna("").astype(str).str.strip().eq("")
    blank_announcement_id = (
        parsed["source_announcement_id"].fillna("").astype(str)
        .str.strip().eq("")
    )
    blank_revision = (
        parsed["revision_version"].fillna("").astype(str).str.strip().eq("")
    )
    blank_pdf_hash = (
        parsed["pdf_sha256"].fillna("").astype(str).str.strip().eq("")
    )
    blank_parse_version = (
        parsed["parse_version"].fillna("").astype(str).str.strip().eq("")
    )
    invalid_pdf_hash = ~parsed["pdf_sha256"].fillna("").astype(str).str.strip(
    ).str.fullmatch(r"[0-9a-fA-F]{64}", na=False)
    source_values = parsed["source"].fillna("").astype(str).str.strip()
    parse_versions = parsed["parse_version"].fillna("").astype(str).str.strip()
    approved_parse_version = (
        source_values.eq("SZSE_LEGACY_1277")
        & parse_versions.eq("szse_legacy_1277_quarterly_v1")
    ) | (
        ~source_values.eq("SZSE_LEGACY_1277")
        & parse_versions.eq(PARSE_VERSION)
    )
    invalid_parse_version = ~approved_parse_version
    chronology = parsed["effective_date_dt"].gt(
        parsed["first_public_at_dt"]
    )
    nonpositive = parsed["balance"].le(0)
    over_issue = (
        parsed["issue_size_yuan"].notna()
        & parsed["balance"].gt(parsed["issue_size_yuan"] * 1.001)
    )
    date_values = parsed.groupby(
        ["bond_code", "effective_date"],
        dropna=False,
    )["balance"].nunique()
    multi_value = date_values.loc[date_values.gt(1)]

    ordered = parsed.sort_values(
        ["bond_code", "effective_date_dt", "first_public_at_dt"]
    )
    ordered["previous_balance"] = ordered.groupby(
        "bond_code",
        sort=False,
    )["balance"].shift()
    ordered["balance_increase"] = (
        ordered["balance"] - ordered["previous_balance"]
    )
    material_increase = ordered["balance_increase"].gt(
        ordered["previous_balance"].abs() * 0.001
    ) & ordered["balance_increase"].gt(100.0)

    lag_days = (
        parsed["first_public_at_dt"].dt.normalize()
        - parsed["effective_date_dt"]
    ).dt.days
    correction = parsed["announcement_title"].astype(str).str.contains(
        r"更正|补充",
        regex=True,
    )
    title_quarter = parsed["announcement_title"].map(
        _quarter_end_from_title
    )
    explicit_period = pd.to_datetime(
        title_quarter,
        errors="coerce",
    ).eq(parsed["effective_date_dt"])
    unexplained_late = lag_days.gt(30) & ~correction & ~explicit_period
    checks = {
        "no_invalid_bond_code": int(invalid_code.sum()) == 0,
        "no_invalid_effective_date": int(invalid_effective_date.sum()) == 0,
        "no_invalid_publication_time": int(
            invalid_publication_time.sum()
        ) == 0,
        "no_nonfinite_balance": int(invalid_balance.sum()) == 0,
        "complete_source_identity": int(
            (blank_source | blank_announcement_id).sum()
        ) == 0,
        "complete_revision_identity": int(blank_revision.sum()) == 0,
        "complete_pdf_hash": int(blank_pdf_hash.sum()) == 0,
        "complete_parse_version": int(blank_parse_version.sum()) == 0,
        "valid_pdf_hash": int(invalid_pdf_hash.sum()) == 0,
        "approved_parse_version": int(invalid_parse_version.sum()) == 0,
        "no_nonpositive_balance": int(nonpositive.sum()) == 0,
        "no_effective_date_after_publication": int(chronology.sum()) == 0,
        "no_balance_above_known_issue_size": int(over_issue.sum()) == 0,
        "no_material_balance_increase": int(material_increase.sum()) == 0,
        "no_same_code_date_multiple_values": len(multi_value) == 0,
        "no_unexplained_publication_lag_over_30d": (
            int(unexplained_late.sum()) == 0
        ),
    }
    return {
        "parsed_rows": int(len(parsed)),
        "unique_bonds": int(parsed["bond_code"].nunique()),
        "missing_issue_size_rows": int(
            parsed["issue_size_yuan"].isna().sum()
        ),
        "invalid_bond_code_rows": int(invalid_code.sum()),
        "invalid_effective_date_rows": int(invalid_effective_date.sum()),
        "invalid_publication_time_rows": int(
            invalid_publication_time.sum()
        ),
        "nonfinite_balance_rows": int(invalid_balance.sum()),
        "blank_source_identity_rows": int(
            (blank_source | blank_announcement_id).sum()
        ),
        "blank_revision_rows": int(blank_revision.sum()),
        "blank_pdf_hash_rows": int(blank_pdf_hash.sum()),
        "blank_parse_version_rows": int(blank_parse_version.sum()),
        "invalid_pdf_hash_rows": int(invalid_pdf_hash.sum()),
        "invalid_parse_version_rows": int(invalid_parse_version.sum()),
        "nonpositive_balance_rows": int(nonpositive.sum()),
        "effective_date_after_publication_rows": int(chronology.sum()),
        "balance_above_issue_size_rows": int(over_issue.sum()),
        "material_balance_increase_rows": int(material_increase.sum()),
        "same_code_date_multiple_value_groups": int(len(multi_value)),
        "publication_lag_over_30d_rows": int(lag_days.gt(30).sum()),
        "unexplained_publication_lag_over_30d_rows": int(
            unexplained_late.sum()
        ),
        "checks": checks,
        "gate_pass": all(checks.values()),
        "material_balance_increase_samples": ordered.loc[
            material_increase,
            [
                "bond_code", "effective_date", "first_public_at",
                "previous_balance", "balance", "balance_increase",
                "source_announcement_id", "announcement_title",
            ],
        ].to_dict("records"),
        "same_code_date_multiple_value_samples": (
            multi_value.reset_index().head(20).to_dict("records")
        ),
        "unexplained_lag_samples": parsed.loc[
            unexplained_late,
            [
                "bond_code", "effective_date", "first_public_at",
                "balance", "source_announcement_id", "announcement_title",
            ],
        ].to_dict("records"),
    }


def select_research_eligible_observations(
    observations: pd.DataFrame,
    universe: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Resolve explicit revisions and fail closed on ambiguous source rows."""
    work = observations.copy().reset_index(drop=True)
    work["_row_id"] = work.index
    work["bond_code_norm"] = (
        work["bond_code"].astype(str).str.strip().str.zfill(6)
    )
    work["effective_date_dt"] = pd.to_datetime(
        work["effective_date"],
        errors="coerce",
    )
    work["first_public_at_dt"] = pd.to_datetime(
        work["first_public_at"],
        errors="coerce",
    )
    work["balance"] = pd.to_numeric(
        work["outstanding_balance_yuan"],
        errors="coerce",
    )
    uni = universe.copy()
    uni["bond_code_norm"] = (
        uni["bond_code"].astype(str).str.strip().str.zfill(6)
    )
    uni["issue_size_yuan_check"] = (
        pd.to_numeric(uni.get("issue_size"), errors="coerce")
        * 100_000_000.0
    )
    work = work.merge(
        uni[["bond_code_norm", "issue_size_yuan_check"]].drop_duplicates(
            "bond_code_norm",
            keep="last",
        ),
        on="bond_code_norm",
        how="left",
        validate="many_to_one",
    )
    reasons = pd.Series("", index=work.index, dtype=object)

    def exclude(mask: pd.Series, reason: str) -> None:
        target = mask.fillna(False) & reasons.eq("")
        reasons.loc[target] = reason

    exclude(
        ~work["parse_status"].eq("PARSED"),
        "PARSER_" + work["parse_status"].fillna("UNKNOWN").astype(str),
    )
    exclude(
        ~work["bond_code_norm"].str.fullmatch(r"\d{6}", na=False),
        "INVALID_BOND_CODE",
    )
    exclude(
        work["effective_date_dt"].isna(),
        "INVALID_EFFECTIVE_DATE",
    )
    exclude(
        work["first_public_at_dt"].isna(),
        "INVALID_PUBLICATION_TIME",
    )
    exclude(work["balance"].isna(), "INVALID_BALANCE")
    exclude(work["balance"].le(0), "NONPOSITIVE_BALANCE")
    exclude(
        work["effective_date_dt"].gt(work["first_public_at_dt"]),
        "EFFECTIVE_DATE_AFTER_PUBLICATION",
    )
    exclude(
        work["issue_size_yuan_check"].notna()
        & work["balance"].gt(work["issue_size_yuan_check"] * 1.001),
        "BALANCE_ABOVE_KNOWN_ISSUE_SIZE",
    )

    lag_days = (
        work["first_public_at_dt"].dt.normalize()
        - work["effective_date_dt"]
    ).dt.days
    title_quarter = work["announcement_title"].map(
        _quarter_end_from_title
    )
    title_quarter_dt = pd.to_datetime(title_quarter, errors="coerce")
    explicit_period = title_quarter_dt.eq(work["effective_date_dt"])
    revision_title = work["announcement_title"].astype(str).str.contains(
        r"更正|更新后|修订|补充",
        regex=True,
    )
    exclude(
        lag_days.gt(30) & ~explicit_period & ~revision_title,
        "UNEXPLAINED_PUBLICATION_LAG_OVER_30D",
    )

    selection = pd.Series("UNIQUE_SOURCE_ROW", index=work.index, dtype=object)
    candidates = work.loc[reasons.eq("")].copy()
    for _, group in candidates.groupby(
        ["bond_code_norm", "effective_date_dt"],
        dropna=False,
        sort=False,
    ):
        if len(group) <= 1:
            continue
        ordered = group.sort_values(
            ["first_public_at_dt", "source_announcement_id"]
        )
        latest_idx = ordered.index[-1]
        unique_values = ordered["balance"].nunique(dropna=False)
        if unique_values == 1:
            old_idx = ordered.index[:-1]
            reasons.loc[old_idx] = "DUPLICATE_SAME_VALUE"
            selection.loc[latest_idx] = "LATEST_DUPLICATE"
            continue
        latest = ordered.loc[latest_idx]
        latest_title = str(latest.get("announcement_title", ""))
        latest_revision = str(latest.get("revision_version", ""))
        explicit_revision = (
            latest_revision == "CORRECTED"
            or bool(re.search(r"更正|更新后|修订", latest_title))
            or (
                ordered["announcement_title"].astype(str)
                .str.contains("更新前", regex=False).any()
                and "更新后" in latest_title
            )
        )
        if explicit_revision:
            old_idx = ordered.index[:-1]
            reasons.loc[old_idx] = "SUPERSEDED_BY_EXPLICIT_REVISION"
            selection.loc[latest_idx] = "LATEST_EXPLICIT_REVISION"
        else:
            reasons.loc[ordered.index] = (
                "UNRESOLVED_SAME_DATE_CONFLICT"
            )

    candidates = work.loc[reasons.eq("")].sort_values(
        ["bond_code_norm", "effective_date_dt", "first_public_at_dt"]
    )
    for _, group in candidates.groupby("bond_code_norm", sort=False):
        previous_balance: float | None = None
        for idx, row in group.iterrows():
            balance = float(row["balance"])
            if (
                previous_balance is not None
                and balance - previous_balance
                > max(100.0, abs(previous_balance) * 0.001)
            ):
                reasons.loc[idx] = "UNEXPLAINED_MATERIAL_BALANCE_INCREASE"
                continue
            previous_balance = balance

    original_columns = list(observations.columns)
    clean_mask = reasons.eq("")
    clean = work.loc[clean_mask, original_columns].copy()
    clean["research_selection_reason"] = selection.loc[
        clean_mask
    ].to_numpy()
    exclusions = work.loc[~clean_mask, original_columns].copy()
    exclusions["research_exclusion_reason"] = reasons.loc[
        ~clean_mask
    ].to_numpy()
    exclusion_counts = (
        exclusions["research_exclusion_reason"].value_counts().sort_index()
    )
    summary = {
        "source_rows": int(len(work)),
        "research_eligible_rows": int(len(clean)),
        "excluded_rows": int(len(exclusions)),
        "unique_research_eligible_bonds": int(
            clean["bond_code"].astype(str).str.zfill(6).nunique()
        ),
        "exclusion_counts": {
            str(key): int(value)
            for key, value in exclusion_counts.items()
        },
        "explicit_revision_rows_kept": int(
            clean["research_selection_reason"].eq(
                "LATEST_EXPLICIT_REVISION"
            ).sum()
        ),
    }
    return clean, exclusions, summary


def reconcile_cninfo_with_szse(
    cninfo_observations: pd.DataFrame,
    szse_conversion: pd.DataFrame,
    *,
    tolerance_yuan: float = 100.0,
    minimum_intervals: int = 100,
) -> dict:
    """Cross-check balance decreases against official conversion increments."""
    left = cninfo_observations.loc[
        cninfo_observations["parse_status"].eq("PARSED")
    ].copy()
    left["bond_code"] = (
        left["bond_code"].astype(str).str.strip().str.zfill(6)
    )
    left["effective_date_dt"] = pd.to_datetime(
        left["effective_date"],
        errors="coerce",
    )
    left["balance"] = pd.to_numeric(
        left["outstanding_balance_yuan"],
        errors="coerce",
    )
    left = left.loc[
        left["bond_code"].str.startswith(("123", "124", "127", "128"))
        & left["effective_date_dt"].ge(pd.Timestamp(SZSE_HISTORY_START))
        & left["effective_date_dt"].notna()
        & left["balance"].notna()
    ].sort_values(["bond_code", "effective_date_dt", "first_public_at"])
    left["previous_effective_date_dt"] = left.groupby(
        "bond_code",
        sort=False,
    )["effective_date_dt"].shift()
    left["previous_balance"] = left.groupby(
        "bond_code",
        sort=False,
    )["balance"].shift()
    intervals = left.loc[
        left["previous_effective_date_dt"].notna()
        & left["previous_balance"].notna()
    ].copy()
    intervals["cninfo_balance_decrease_yuan"] = (
        intervals["previous_balance"] - intervals["balance"]
    )

    right = szse_conversion.copy()
    right["bond_code"] = (
        right["bond_code"].astype(str).str.strip().str.zfill(6)
    )
    if {
        "conversion_date",
        "cumulative_converted_face_yuan",
    }.issubset(right.columns):
        right["conversion_date_dt"] = pd.to_datetime(
            right["conversion_date"],
            errors="coerce",
        )
        right["cumulative_converted_yuan"] = pd.to_numeric(
            right["cumulative_converted_face_yuan"],
            errors="coerce",
        )
    elif {
        "effective_date",
        "issue_size_yuan",
        "outstanding_balance_yuan",
    }.issubset(right.columns):
        right["conversion_date_dt"] = pd.to_datetime(
            right["effective_date"],
            errors="coerce",
        )
        right["cumulative_converted_yuan"] = (
            pd.to_numeric(right["issue_size_yuan"], errors="coerce")
            - pd.to_numeric(
                right["outstanding_balance_yuan"],
                errors="coerce",
            )
        )
    else:
        raise ValueError(
            "SZSE input must contain normalized cumulative conversion data"
        )
    right = right.loc[
        right["conversion_date_dt"].notna()
        & right["cumulative_converted_yuan"].notna()
    ].sort_values(["bond_code", "conversion_date_dt"])

    records: list[dict] = []
    right_by_code = {
        code: group
        for code, group in right.groupby("bond_code", sort=False)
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
        previous_cumulative = float(
            previous.iloc[-1]["cumulative_converted_yuan"]
        )
        current_cumulative = float(
            current.iloc[-1]["cumulative_converted_yuan"]
        )
        converted = current_cumulative - previous_cumulative
        decrease = float(row["cninfo_balance_decrease_yuan"])
        residual = decrease - converted
        records.append({
            "bond_code": row["bond_code"],
            "previous_effective_date": (
                row["previous_effective_date_dt"].date().isoformat()
            ),
            "effective_date": row["effective_date_dt"].date().isoformat(),
            "cninfo_balance_decrease_yuan": decrease,
            "szse_converted_face_yuan": converted,
            "residual_other_reduction_yuan": residual,
            "source_announcement_id": row["source_announcement_id"],
            "announcement_title": row["announcement_title"],
        })
    matched = pd.DataFrame(records)
    if matched.empty:
        return {
            "cninfo_recent_szse_intervals": int(len(intervals)),
            "comparable_intervals": 0,
            "exact_match_intervals": 0,
            "directionally_consistent_intervals": 0,
            "directional_violation_intervals": 0,
            "other_reduction_intervals": 0,
            "tolerance_yuan": tolerance_yuan,
            "exact_match_rate": 0.0,
            "directional_consistency_rate": 0.0,
            "minimum_intervals": minimum_intervals,
            "gate_pass": False,
            "directional_violation_samples": [],
        }
    matched["absolute_residual_yuan"] = (
        matched["residual_other_reduction_yuan"].abs()
    )
    exact = matched["absolute_residual_yuan"].le(tolerance_yuan)
    directional_violation = matched[
        "residual_other_reduction_yuan"
    ].lt(-tolerance_yuan)
    directional_consistent = ~directional_violation
    other_reduction = matched[
        "residual_other_reduction_yuan"
    ].gt(tolerance_yuan)
    consistency_rate = float(directional_consistent.mean())
    gate_pass = (
        len(matched) >= minimum_intervals
        and consistency_rate >= 0.99
    )
    return {
        "cninfo_recent_szse_intervals": int(len(intervals)),
        "comparable_intervals": int(len(matched)),
        "exact_match_intervals": int(exact.sum()),
        "directionally_consistent_intervals": int(
            directional_consistent.sum()
        ),
        "directional_violation_intervals": int(
            directional_violation.sum()
        ),
        "other_reduction_intervals": int(other_reduction.sum()),
        "tolerance_yuan": tolerance_yuan,
        "exact_match_rate": float(exact.mean()),
        "directional_consistency_rate": consistency_rate,
        "median_absolute_residual_yuan": float(
            matched["absolute_residual_yuan"].median()
        ),
        "minimum_intervals": minimum_intervals,
        "gate_pass": gate_pass,
        "directional_violation_samples": matched.loc[
            directional_violation,
            [
                "bond_code", "previous_effective_date", "effective_date",
                "cninfo_balance_decrease_yuan",
                "szse_converted_face_yuan",
                "residual_other_reduction_yuan",
                "source_announcement_id", "announcement_title",
            ],
        ].sort_values(
            "residual_other_reduction_yuan",
        ).head(30).to_dict("records"),
    }


def build_cninfo_balance_audit(
    *,
    observations_path: Path = CNINFO_OBSERVATIONS_PATH,
    clean_observations_path: Path = CNINFO_CLEAN_OBSERVATIONS_PATH,
    exclusions_path: Path = CNINFO_EXCLUSIONS_PATH,
    universe_path: Path = UNIVERSE_PATH,
    szse_conversion_path: Path = NORMALIZED_PATH,
    coverage_path: Path = CNINFO_COVERAGE_PATH,
    cb_daily_dir: Path = CB_DAILY_DIR,
    szse_legacy_balance_path: Path | None = SZSE_LEGACY_BALANCE_PATH,
    as_of: str | None = None,
    _lock_held: bool = False,
) -> dict:
    """Audit the full-market quarterly source without promoting a factor."""
    if not _lock_held:
        lock_target = Path(coverage_path).parent / "cninfo_balance_pipeline"
        with exclusive_artifact_lock(lock_target):
            return build_cninfo_balance_audit(
                observations_path=observations_path,
                clean_observations_path=clean_observations_path,
                exclusions_path=exclusions_path,
                universe_path=universe_path,
                szse_conversion_path=szse_conversion_path,
                coverage_path=coverage_path,
                cb_daily_dir=cb_daily_dir,
                szse_legacy_balance_path=szse_legacy_balance_path,
                as_of=as_of,
                _lock_held=True,
            )
    observations = pd.read_csv(
        observations_path,
        dtype={"bond_code": str},
    )
    universe = pd.read_csv(
        universe_path,
        dtype={"bond_code": str},
    )
    legacy_balance = None
    if (
        szse_legacy_balance_path is not None
        and Path(szse_legacy_balance_path).exists()
    ):
        legacy_balance = pd.read_csv(
            szse_legacy_balance_path,
            dtype={"bond_code": str},
        )
    activity, activity_quality = build_daily_activity_universe(
        universe,
        daily_dir=cb_daily_dir,
        legacy_balance=legacy_balance,
    )
    clean_observations, exclusions, selection_summary = (
        select_research_eligible_observations(observations, universe)
    )
    cb_activity = activity.loc[
        activity["bond_code"].astype(str).str.startswith(CB_CODE_PREFIXES)
    ].copy()
    coverage = audit_balance_coverage(
        clean_observations,
        cb_activity,
        as_of=as_of,
        min_coverage=MIN_COVERAGE_GATE,
        freshness_days=120,
        panel_start="2018-09-04",
        audit_lag_days=15,
    )
    source_parse_rate = float(
        observations["parse_status"].eq("PARSED").mean()
    )
    research_eligible_count = int(coverage["observation_count"])
    coverage.update({
        "source_observation_count": int(len(observations)),
        "source_parsed_observation_count": int(
            observations["parse_status"].eq("PARSED").sum()
        ),
        "source_parse_rate": source_parse_rate,
        "research_eligible_observation_count": research_eligible_count,
    })
    coverage["parse_rate"] = source_parse_rate
    coverage["gate_checks"]["parse_rate"] = source_parse_rate >= 0.90
    coverage["gate_pass"] = all(coverage["gate_checks"].values())
    raw_integrity = audit_observation_integrity(observations, universe)
    integrity = audit_observation_integrity(
        clean_observations,
        universe,
    )
    reconciliation = {}
    if Path(szse_conversion_path).exists():
        szse_conversion = pd.read_csv(
            szse_conversion_path,
            dtype={"bond_code": str},
        )
        reconciliation = reconcile_cninfo_with_szse(
            clean_observations,
            szse_conversion,
        )
    result = {
        "generated_at": pd.Timestamp.now(tz="Asia/Shanghai").isoformat(),
        "audit_version": CNINFO_AUDIT_VERSION,
        "parse_version": PARSE_VERSION,
        "as_of": coverage.get("as_of"),
        "scope": "CNINFO_FULL_MARKET_QUARTERLY",
        "coverage": coverage,
        "integrity": integrity,
        "raw_integrity": raw_integrity,
        "research_selection": selection_summary,
        "szse_reconciliation": reconciliation,
        "activity_universe_quality": activity_quality,
        "research_gate_pass": (
            bool(coverage["gate_pass"])
            and bool(integrity["gate_pass"])
            and (
                not reconciliation
                or bool(reconciliation.get("gate_pass", False))
            )
        ),
        "input_fingerprint": {
            "observations_sha256": _sha256_file(Path(observations_path)),
            "universe_sha256": _sha256_file(Path(universe_path)),
            "daily_dir_sha256": _directory_sha256(Path(cb_daily_dir)),
            "szse_conversion_sha256": (
                _sha256_file(Path(szse_conversion_path))
                if Path(szse_conversion_path).exists() else ""
            ),
            "szse_legacy_balance_sha256": (
                _sha256_file(Path(szse_legacy_balance_path))
                if szse_legacy_balance_path is not None
                and Path(szse_legacy_balance_path).exists()
                else ""
            ),
        },
    }
    result["outputs_published"] = bool(result["research_gate_pass"])
    if result["outputs_published"]:
        _atomic_csv(clean_observations, Path(clean_observations_path))
        _atomic_csv(exclusions, Path(exclusions_path))
        result["output_fingerprint"] = {
            "clean_observations_sha256": _sha256_file(
                Path(clean_observations_path)
            ),
            "exclusions_sha256": _sha256_file(Path(exclusions_path)),
        }
    else:
        result["output_fingerprint"] = {}
    _atomic_json(result, Path(coverage_path))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="构造并审计逐时点剩余余额"
    )
    parser.add_argument(
        "--source",
        choices=("szse", "cninfo"),
        default="szse",
    )
    args = parser.parse_args()
    if args.source == "szse":
        _, result = build_szse_balance_history()
    else:
        result = build_cninfo_balance_audit()
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
