"""Build an audited quarterly balance-event composite across official sources."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Iterable

import pandas as pd

from src.config import CB_DAILY_DIR, CB_UNIVERSE_DIR, DATA_DIR
from src.data.audit_balance_anomalies import (
    ACTION_PATH as ANOMALY_ACTION_PATH,
    ANOMALY_AUDIT_VERSION,
    CONVERSION_PATH as ANOMALY_CONVERSION_PATH,
    OBSERVATIONS_PATH as CNINFO_CLEAN_OBSERVATIONS_PATH,
    SUMMARY_PATH as ANOMALY_AUDIT_PATH,
    SUPPLEMENTAL_EVIDENCE_PATH as ANOMALY_SUPPLEMENTAL_PATH,
)
from src.data.build_balance_history import (
    CB_CODE_PREFIXES,
    CNINFO_AUDIT_VERSION,
    CNINFO_OBSERVATIONS_PATH,
    SZSE_LEGACY_BALANCE_PATH,
    _directory_sha256 as _cninfo_directory_sha256,
    audit_observation_integrity,
    build_daily_activity_universe,
)
from src.data.fetch_balance_history import (
    MIN_COVERAGE_GATE,
    OBSERVATION_COLUMNS,
    PARSE_VERSION,
    _atomic_csv,
    _atomic_json,
    audit_balance_coverage,
)
from src.data.fetch_exchange_balance_history import (
    AUDIT_VERSION as DIRECT_AUDIT_VERSION,
    METADATA_COLUMNS as DIRECT_METADATA_COLUMNS,
    METADATA_PATH as DIRECT_METADATA_PATH,
    QUERY_STATUS_COLUMNS as DIRECT_QUERY_STATUS_COLUMNS,
    QUERY_STATUS_PATH as DIRECT_QUERY_STATUS_PATH,
    QUERY_VERSION as DIRECT_QUERY_VERSION,
    _frame_sha256 as _direct_frame_sha256,
    _historical_missing_targets,
    _load_pre_direct_coverage,
    _read_csv as _read_direct_csv,
    validated_observation_view,
)
from src.data.fetch_szse_legacy_balance import (
    AUDIT_VERSION as LEGACY_AUDIT_VERSION,
    BENCHMARK_PATH as LEGACY_BENCHMARK_PATH,
    MANIFEST_PATH as LEGACY_MANIFEST_PATH,
    SOURCE_VERSION as LEGACY_SOURCE_VERSION,
)
from src.data.fetch_szse_conversion_history import (
    NORMALIZED_PATH as SZSE_CONVERSION_PATH,
)
from src.data.file_lock import exclusive_artifact_lock

BALANCE_DIR = DATA_DIR / "balance_history"
CNINFO_FACTOR_INPUT_PATH = (
    BALANCE_DIR / "balance_observations_factor_input.csv"
)
CNINFO_COVERAGE_PATH = BALANCE_DIR / "cninfo_balance_coverage.json"
SZSE_LEGACY_AUDIT_PATH = BALANCE_DIR / "szse_legacy_balance_audit.json"
DIRECT_DIR = BALANCE_DIR / "exchange_direct"
DIRECT_OBSERVATIONS_PATH = DIRECT_DIR / "observations.csv"
DIRECT_AUDIT_PATH = DIRECT_DIR / "audit.json"
LEGACY_QUARTERLY_PATH = BALANCE_DIR / "szse_legacy_quarterly_events.csv"
LEGACY_SUPPLEMENT_PATH = BALANCE_DIR / "szse_legacy_quarterly_supplement.csv"
DIRECT_SUPPLEMENT_PATH = BALANCE_DIR / "exchange_direct_supplement.csv"
COMPOSITE_FACTOR_INPUT_PATH = (
    BALANCE_DIR / "balance_observations_factor_input_composite.csv"
)
COMPOSITE_AUDIT_PATH = BALANCE_DIR / "balance_composite_audit.json"
UNIVERSE_PATH = CB_UNIVERSE_DIR / "cb_universe_latest.csv"
COMPOSITE_AUDIT_VERSION = "balance_composite_audit_v2"

SOURCE_VERSION = "szse_legacy_1277_quarterly_v1"
SOURCE_URL = (
    "https://www.szse.cn/api/report/ShowReport?SHOWTYPE=xlsx&"
    "CATALOGID=1277&txtQueryDate="
)
RECONCILIATION_TOLERANCE_YUAN = 100.0
RECONCILIATION_MINIMUM_EXACT_RATE = 0.95
MAX_QUERY_LAG_DAYS = 15

LEGACY_REQUIRED_COLUMNS = {
    "query_date",
    "balance_effective_through",
    "available_date",
    "bond_code",
    "bond_name",
    "stock_code",
    "issue_size_yuan",
    "outstanding_balance_yuan",
    "source_file_sha256",
}


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _directory_fingerprint(path: Path) -> dict:
    files = sorted(Path(path).glob("*.csv"))
    entries = [
        (file.name, _sha256(file))
        for file in files
    ]
    payload = json.dumps(entries, ensure_ascii=False, separators=(",", ":"))
    return {
        "path": str(Path(path)),
        "file_count": len(entries),
        "sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
    }


def _quarantine_fingerprint(frame: pd.DataFrame) -> dict:
    work = frame.copy()
    if "quarantined" not in work.columns:
        return {"rows": 0, "sha256": hashlib.sha256(b"[]").hexdigest()}
    mask = work["quarantined"].astype(str).str.lower().isin({"true", "1"})
    work = work.loc[mask].fillna("").astype(str)
    columns = sorted(work.columns)
    work = work[columns].sort_values(columns, kind="mergesort")
    payload = json.dumps(
        work.to_dict("records"),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return {
        "rows": int(len(work)),
        "sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest(),
    }


def _quarantine_mask(frame: pd.DataFrame) -> pd.Series:
    if "quarantined" not in frame.columns:
        return pd.Series(False, index=frame.index, dtype=bool)
    values = frame["quarantined"].astype(str).str.strip().str.lower()
    true_values = values.isin({"true", "1"})
    explicit_false = values.isin({"false", "0"})
    return true_values | ~(true_values | explicit_false)


def _quarantine_values_are_explicit(frame: pd.DataFrame) -> bool:
    if "quarantined" not in frame.columns:
        return False
    values = frame["quarantined"].astype(str).str.strip().str.lower()
    return bool(values.isin({"true", "false", "1", "0"}).all())


def _quarantine_rows_preserved(
    original: pd.DataFrame,
    combined: pd.DataFrame,
) -> tuple[bool, dict]:
    """Prove that every pre-existing quarantined row survived byte-for-byte."""
    identity = [
        "source", "source_announcement_id", "bond_code", "effective_date",
        "revision_version",
    ]
    source_rows = original.loc[_quarantine_mask(original)].copy()
    if source_rows.empty:
        return True, {"expected_rows": 0, "matched_rows": 0}
    missing = sorted(set(identity).difference(source_rows.columns))
    if missing:
        return False, {
            "expected_rows": int(len(source_rows)),
            "matched_rows": 0,
            "error": f"missing quarantine identity columns: {missing}",
        }
    combined_work = combined.copy()
    for column in source_rows.columns:
        if column not in combined_work.columns:
            combined_work[column] = ""
    source_keys = pd.MultiIndex.from_frame(
        source_rows[identity].fillna("").astype(str)
    )
    combined_keys = pd.MultiIndex.from_frame(
        combined_work[identity].fillna("").astype(str)
    )
    matched = combined_work.loc[combined_keys.isin(source_keys), source_rows.columns]
    expected_hash = _direct_frame_sha256(source_rows[source_rows.columns])
    matched_hash = _direct_frame_sha256(matched[source_rows.columns])
    result = {
        "expected_rows": int(len(source_rows)),
        "matched_rows": int(len(matched)),
        "expected_sha256": expected_hash,
        "matched_sha256": matched_hash,
    }
    return (
        len(source_rows) == len(matched) and expected_hash == matched_hash,
        result,
    )


def _read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _safe_sha256(path: Path) -> str:
    path = Path(path)
    return _sha256(path) if path.exists() and path.is_file() else ""


def _current_output_fingerprints(paths: dict[str, Path]) -> dict[str, str]:
    return {
        name: _safe_sha256(Path(path))
        for name, path in paths.items()
    }


def _direct_current_inputs(
    *,
    universe: pd.DataFrame,
    legacy: pd.DataFrame,
    cninfo_factor_input_path: Path,
    published_legacy_supplement_path: Path,
    metadata_path: Path,
    status_path: Path,
    observations_path: Path,
    daily_dir: Path,
    as_of: str,
    panel_start: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Reconstruct exactly the target and current-file views audited upstream."""
    pre_direct = _load_pre_direct_coverage(
        Path(cninfo_factor_input_path),
        Path(published_legacy_supplement_path),
    )
    targets = _historical_missing_targets(
        universe,
        pre_direct,
        legacy,
        daily_dir=Path(daily_dir),
        as_of=as_of,
        panel_start=panel_start,
    )
    metadata = _read_direct_csv(Path(metadata_path), DIRECT_METADATA_COLUMNS)
    statuses_all = _read_direct_csv(
        Path(status_path), DIRECT_QUERY_STATUS_COLUMNS
    )
    observations = _read_direct_csv(
        Path(observations_path), OBSERVATION_COLUMNS
    )
    statuses = statuses_all.loc[
        statuses_all["query_version"].eq(DIRECT_QUERY_VERSION)
        & statuses_all["start_date"].eq(panel_start)
        & statuses_all["end_date"].eq(as_of)
    ].copy()
    target_keys = set(
        targets[["source", "stock_code"]].astype(str)
        .assign(stock_code=lambda frame: frame["stock_code"].str.zfill(6))
        .itertuples(index=False, name=None)
    )
    metadata["source_stock_code"] = (
        metadata["source_stock_code"].astype(str).str.zfill(6)
    )
    metadata_keys = pd.MultiIndex.from_frame(
        metadata[["source", "source_stock_code"]]
    )
    target_index = (
        pd.MultiIndex.from_tuples(
            sorted(target_keys), names=["source", "stock_code"]
        )
        if target_keys
        else pd.MultiIndex.from_arrays(
            [[], []], names=["source", "stock_code"]
        )
    )
    relevant_metadata = metadata.loc[
        metadata["query_version"].eq(DIRECT_QUERY_VERSION)
        & metadata_keys.isin(target_index)
    ].copy()
    fingerprints = {
        "targets_sha256": _direct_frame_sha256(targets),
        "metadata_sha256": _direct_frame_sha256(relevant_metadata),
        "query_status_sha256": _direct_frame_sha256(statuses),
        "observations_sha256": _direct_frame_sha256(observations),
    }
    return targets, relevant_metadata, statuses, observations, fingerprints


def _audit_binding_checks(
    *,
    legacy_audit: dict,
    cninfo_audit: dict,
    anomaly_audit: dict,
    direct_audit: dict,
    legacy_path: Path,
    cninfo_factor_input_path: Path,
    universe_path: Path,
    daily_dir: Path,
    cninfo_observations_path: Path,
    cninfo_clean_observations_path: Path,
    szse_conversion_path: Path,
    legacy_manifest_path: Path,
    legacy_benchmark_path: Path,
    direct_fingerprints: dict,
    direct_targets: pd.DataFrame,
    as_of: str,
    panel_start: str,
    anomaly_input_paths: Iterable[Path],
) -> tuple[dict, dict]:
    """Bind every upstream gate to its current files, versions, and dates."""
    legacy_inputs = legacy_audit.get("input_fingerprint", {})
    legacy_outputs = legacy_audit.get("output_fingerprint", {})
    cninfo_inputs = cninfo_audit.get("input_fingerprint", {})
    cninfo_outputs = cninfo_audit.get("output_fingerprint", {})
    anomaly_inputs = anomaly_audit.get("input_fingerprint", {})
    anomaly_outputs = anomaly_audit.get("output_fingerprint", {})
    direct_inputs = direct_audit.get("input_fingerprint", {})
    direct_target_issuers = int(
        direct_targets[["source", "stock_code"]].drop_duplicates().shape[0]
    )
    checks = {
        "legacy_audit_version": (
            legacy_audit.get("audit_version") == LEGACY_AUDIT_VERSION
        ),
        "legacy_source_version": (
            legacy_audit.get("source_version") == LEGACY_SOURCE_VERSION
        ),
        "legacy_source_gate": bool(legacy_audit.get("gate_pass", False)),
        "legacy_outputs_published": bool(
            legacy_audit.get("outputs_published", False)
        ),
        "legacy_date_contract": (
            str(legacy_audit.get("expected_start_date", "")) == "2018-01-02"
            and str(legacy_audit.get("expected_end_date", "")) == "2022-12-30"
        ),
        "legacy_input_fingerprints": (
            legacy_inputs.get("manifest_sha256")
            == _safe_sha256(Path(legacy_manifest_path))
            and legacy_inputs.get("benchmark_sha256")
            == _safe_sha256(Path(legacy_benchmark_path))
        ),
        "legacy_output_fingerprint": (
            legacy_outputs.get("normalized_sha256")
            == _safe_sha256(Path(legacy_path))
        ),
        "cninfo_audit_version": (
            cninfo_audit.get("audit_version") == CNINFO_AUDIT_VERSION
        ),
        "cninfo_parse_version": (
            cninfo_audit.get("parse_version") == PARSE_VERSION
        ),
        "cninfo_as_of": str(cninfo_audit.get("as_of", "")) == as_of,
        "cninfo_source_gate": bool(
            cninfo_audit.get("research_gate_pass", False)
        ),
        "cninfo_outputs_published": bool(
            cninfo_audit.get("outputs_published", False)
        ),
        "cninfo_input_fingerprints": (
            cninfo_inputs.get("observations_sha256")
            == _safe_sha256(Path(cninfo_observations_path))
            and cninfo_inputs.get("universe_sha256")
            == _safe_sha256(Path(universe_path))
            and cninfo_inputs.get("daily_dir_sha256")
            == _cninfo_directory_sha256(Path(daily_dir))
            and cninfo_inputs.get("szse_conversion_sha256")
            == _safe_sha256(Path(szse_conversion_path))
            and cninfo_inputs.get("szse_legacy_balance_sha256")
            == _safe_sha256(Path(legacy_path))
        ),
        "cninfo_output_fingerprint": (
            cninfo_outputs.get("clean_observations_sha256")
            == _safe_sha256(Path(cninfo_clean_observations_path))
        ),
        "anomaly_audit_version": (
            anomaly_audit.get("audit_version") == ANOMALY_AUDIT_VERSION
        ),
        "anomaly_data_gate": bool(
            anomaly_audit.get("data_gate_pass", False)
        ),
        "anomaly_outputs_published": bool(
            anomaly_audit.get("outputs_published", False)
        ),
        "anomaly_input_fingerprints": all(
            anomaly_inputs.get(str(Path(path)), {}).get("sha256")
            == _safe_sha256(Path(path))
            for path in anomaly_input_paths
        ),
        "anomaly_output_fingerprint": (
            anomaly_outputs.get("factor_input_sha256")
            == _safe_sha256(Path(cninfo_factor_input_path))
        ),
        "direct_audit_version": (
            direct_audit.get("audit_version") == DIRECT_AUDIT_VERSION
        ),
        "direct_query_version": (
            direct_audit.get("query_version") == DIRECT_QUERY_VERSION
        ),
        "direct_parse_version": (
            direct_audit.get("parse_version") == PARSE_VERSION
        ),
        "direct_date_contract": (
            str(direct_audit.get("start_date", "")) == panel_start
            and str(direct_audit.get("end_date", "")) == as_of
        ),
        "direct_target_contract": (
            int(direct_audit.get("target_bonds", -1)) == len(direct_targets)
            and int(direct_audit.get("target_issuers", -1))
            == direct_target_issuers
        ),
        "direct_input_fingerprints": direct_inputs == direct_fingerprints,
        "direct_exchange_source_gate": bool(
            direct_audit.get("data_gate_pass", False)
        ),
    }
    detail = {
        "legacy": {
            "audit_version": legacy_audit.get("audit_version", ""),
            "source_version": legacy_audit.get("source_version", ""),
            "expected_input_fingerprint": legacy_inputs,
        },
        "cninfo": {
            "audit_version": cninfo_audit.get("audit_version", ""),
            "parse_version": cninfo_audit.get("parse_version", ""),
            "as_of": cninfo_audit.get("as_of", ""),
            "expected_input_fingerprint": cninfo_inputs,
        },
        "anomaly": {
            "audit_version": anomaly_audit.get("audit_version", ""),
            "expected_input_fingerprint": anomaly_inputs,
            "expected_output_fingerprint": anomaly_outputs,
        },
        "direct": {
            "audit_version": direct_audit.get("audit_version", ""),
            "query_version": direct_audit.get("query_version", ""),
            "parse_version": direct_audit.get("parse_version", ""),
            "start_date": direct_audit.get("start_date", ""),
            "end_date": direct_audit.get("end_date", ""),
            "recomputed_input_fingerprint": direct_fingerprints,
            "expected_input_fingerprint": direct_inputs,
        },
    }
    return checks, detail


def _usable_codes(frame: pd.DataFrame) -> set[str]:
    work = frame.loc[~_quarantine_mask(frame)].copy()
    return set(work["bond_code"].astype(str).str.strip().str.zfill(6))


def _validate_observation_identities(frame: pd.DataFrame, label: str) -> None:
    required = {
        "source", "source_announcement_id", "bond_code", "effective_date",
        "revision_version", "outstanding_balance_yuan",
    }
    missing = sorted(required.difference(frame.columns))
    if missing:
        raise ValueError(f"{label} missing identity columns: {missing}")
    source = frame["source"].fillna("").astype(str).str.strip()
    announcement = (
        frame["source_announcement_id"].fillna("").astype(str).str.strip()
    )
    revision = frame["revision_version"].fillna("").astype(str).str.strip()
    if (
        source.eq("").any()
        or announcement.eq("").any()
        or revision.eq("").any()
    ):
        raise ValueError(f"{label} contains blank source identities")
    identity_columns = [
        "source", "source_announcement_id", "bond_code", "effective_date",
        "revision_version",
    ]
    work = frame.fillna("").astype(str)
    work["source"] = work["source"].str.strip().str.upper()
    work["source_announcement_id"] = work[
        "source_announcement_id"
    ].str.strip()
    work["bond_code"] = work["bond_code"].str.strip().str.zfill(6)
    normalized_dates = pd.to_datetime(
        work["effective_date"], errors="coerce", format="mixed"
    )
    work["effective_date"] = normalized_dates.dt.strftime("%Y-%m-%d").where(
        normalized_dates.notna(), "INVALID:" + work["effective_date"].str.strip()
    )
    work["revision_version"] = work["revision_version"].str.strip()
    numeric_balance = pd.to_numeric(
        work["outstanding_balance_yuan"], errors="coerce"
    )
    work["outstanding_balance_yuan"] = numeric_balance.map(
        lambda value: format(value, ".15g") if pd.notna(value) else "INVALID"
    )
    duplicate = work.duplicated(identity_columns, keep=False)
    if duplicate.any():
        conflicts = (
            work.loc[duplicate]
            .groupby(identity_columns, dropna=False)[
                "outstanding_balance_yuan"
            ]
            .nunique(dropna=False)
            .gt(1)
        )
        if conflicts.any():
            raise ValueError(
                f"{label} contains conflicting balances for one identity"
            )
        raise ValueError(f"{label} contains duplicate observation identities")


def derive_legacy_quarterly_events(
    legacy_daily: pd.DataFrame,
    *,
    panel_start: str = "2018-09-04",
) -> pd.DataFrame:
    """Downsample official daily snapshots to one final observation per quarter."""
    missing = sorted(LEGACY_REQUIRED_COLUMNS.difference(legacy_daily.columns))
    if missing:
        raise ValueError(f"legacy balance data missing columns: {missing}")
    work = legacy_daily.copy()
    work["bond_code"] = (
        work["bond_code"].astype(str).str.strip().str.zfill(6)
    )
    invalid_code = ~work["bond_code"].str.fullmatch(r"\d{6}", na=False)
    if invalid_code.any():
        raise ValueError("legacy balance data contains invalid bond codes")

    for column in (
        "query_date", "balance_effective_through", "available_date"
    ):
        work[column + "_dt"] = pd.to_datetime(work[column], errors="coerce")
        if work[column + "_dt"].isna().any():
            raise ValueError(f"legacy balance data contains invalid {column}")
    work["balance"] = pd.to_numeric(
        work["outstanding_balance_yuan"], errors="coerce"
    )
    work["issue_size"] = pd.to_numeric(
        work["issue_size_yuan"], errors="coerce"
    )
    invalid_balance = (
        work["balance"].isna()
        | work["balance"].le(0)
        | work["issue_size"].isna()
        | work["issue_size"].le(0)
        | work["balance"].gt(work["issue_size"] * 1.001)
    )
    if invalid_balance.any():
        raise ValueError("legacy balance data contains invalid balances")
    invalid_timing = (
        work["balance_effective_through_dt"].gt(work["query_date_dt"])
        | work["available_date_dt"].le(work["query_date_dt"])
        | (
            work["query_date_dt"] - work["balance_effective_through_dt"]
        ).dt.days.gt(MAX_QUERY_LAG_DAYS)
    )
    if invalid_timing.any():
        raise ValueError("legacy balance data violates publication timing")

    work = work.loc[
        work["balance_effective_through_dt"].ge(pd.Timestamp(panel_start))
    ].copy()
    work["quarter"] = work["balance_effective_through_dt"].dt.to_period("Q")
    work = work.sort_values(
        [
            "bond_code",
            "quarter",
            "balance_effective_through_dt",
            "query_date_dt",
        ],
        kind="mergesort",
    ).drop_duplicates(["bond_code", "quarter"], keep="last")

    query_dates = work["query_date_dt"].dt.strftime("%Y-%m-%d")
    effective_dates = work["balance_effective_through_dt"].dt.strftime(
        "%Y-%m-%d"
    )
    hashes = work["source_file_sha256"].astype(str).str.strip()
    if hashes.eq("").any():
        raise ValueError("legacy quarterly events require source hashes")
    source_ids = (
        "SZSE_LEGACY_QUARTERLY:"
        + work["bond_code"]
        + ":"
        + query_dates
        + ":"
        + hashes.str[:12]
    )
    excerpts = (
        "query_date="
        + query_dates
        + "; balance_effective_through="
        + effective_dates
        + "; available_date="
        + work["available_date_dt"].dt.strftime("%Y-%m-%d")
        + "; outstanding_balance_yuan="
        + work["balance"].astype(str)
    )
    out = pd.DataFrame({
        "source": "SZSE_LEGACY_1277",
        "source_announcement_id": source_ids,
        "source_stock_code": work["stock_code"].astype(str).str.zfill(6),
        "bond_code": work["bond_code"],
        "effective_date": effective_dates,
        "first_public_at": query_dates + " 23:59:59",
        "time_precision": "DATE_ONLY",
        "availability_rule": "NEXT_TRADING_DAY_AFTER_QUERY_DATE",
        "outstanding_balance": work["balance"],
        "outstanding_balance_yuan": work["balance"],
        "balance_unit": "CNY",
        "event_type": "CONVERSION",
        "document_type": "EXCHANGE_DAILY_BALANCE_QUARTER_END_SAMPLE",
        "revision_version": "1",
        "parse_status": "PARSED",
        "parse_pattern": "SZSE_LEGACY_OFFICIAL_OUTSTANDING_FACE",
        "source_excerpt": excerpts,
        "announcement_title": "深交所可转债逐日余额（季度末抽样）",
        "pdf_url": SOURCE_URL + query_dates,
        "pdf_sha256": hashes,
        "parse_version": SOURCE_VERSION,
        "issue_size_yuan": work["issue_size"],
        "issue_size_source": "SZSE_LEGACY_OFFICIAL_ISSUE_FACE",
        "publication_time_assumption": (
            "DATE_ONLY_ASSUMED_AFTER_CLOSE; usable next trading day"
        ),
    })
    if out["source_announcement_id"].duplicated().any():
        raise ValueError("legacy quarterly source IDs are not unique")
    return out[OBSERVATION_COLUMNS].reset_index(drop=True)


def reconcile_quarterly_sources(
    legacy_quarterly: pd.DataFrame,
    cninfo_events: pd.DataFrame,
    *,
    tolerance_yuan: float = RECONCILIATION_TOLERANCE_YUAN,
    minimum_pairs: int = 100,
    minimum_exact_rate: float = RECONCILIATION_MINIMUM_EXACT_RATE,
) -> dict:
    """Compare the latest official balance in each bond-quarter."""
    frames = []
    for source, frame in (
        ("legacy", legacy_quarterly),
        ("cninfo", cninfo_events),
    ):
        work = frame.copy()
        work["bond_code"] = (
            work["bond_code"].astype(str).str.strip().str.zfill(6)
        )
        work["effective_date_dt"] = pd.to_datetime(
            work["effective_date"], errors="coerce"
        )
        work["first_public_at_dt"] = pd.to_datetime(
            work["first_public_at"], errors="coerce"
        )
        work["balance"] = pd.to_numeric(
            work["outstanding_balance_yuan"], errors="coerce"
        )
        work = work.loc[
            work["effective_date_dt"].notna()
            & work["first_public_at_dt"].notna()
            & work["balance"].gt(0)
        ].copy()
        work["quarter"] = work["effective_date_dt"].dt.to_period("Q")
        work = work.sort_values(
            ["bond_code", "quarter", "effective_date_dt", "first_public_at_dt"]
        ).drop_duplicates(["bond_code", "quarter"], keep="last")
        frames.append(work[[
            "bond_code", "quarter", "effective_date_dt", "balance",
            "source_announcement_id",
        ]].add_suffix("_" + source))

    matched = frames[0].merge(
        frames[1],
        left_on=["bond_code_legacy", "quarter_legacy"],
        right_on=["bond_code_cninfo", "quarter_cninfo"],
        how="inner",
        validate="one_to_one",
    )
    if matched.empty:
        exact_rate = 0.0
        median_abs = float("nan")
        mismatch_samples: list[dict] = []
    else:
        matched["absolute_difference_yuan"] = (
            matched["balance_legacy"] - matched["balance_cninfo"]
        ).abs()
        exact = matched["absolute_difference_yuan"].le(tolerance_yuan)
        exact_rate = float(exact.mean())
        median_abs = float(matched["absolute_difference_yuan"].median())
        mismatch_samples = matched.loc[
            ~exact,
            [
                "bond_code_legacy", "quarter_legacy",
                "effective_date_dt_legacy", "effective_date_dt_cninfo",
                "balance_legacy", "balance_cninfo",
                "absolute_difference_yuan",
                "source_announcement_id_legacy",
                "source_announcement_id_cninfo",
            ],
        ].sort_values(
            "absolute_difference_yuan", ascending=False
        ).head(30).astype(str).to_dict("records")
    gate_pass = (
        len(matched) >= minimum_pairs
        and exact_rate >= minimum_exact_rate
        and (pd.isna(median_abs) or median_abs <= tolerance_yuan)
    )
    return {
        "comparable_bond_quarters": int(len(matched)),
        "comparable_bonds": int(
            matched["bond_code_legacy"].nunique()
        ) if not matched.empty else 0,
        "tolerance_yuan": tolerance_yuan,
        "exact_match_count": int(
            matched.get(
                "absolute_difference_yuan",
                pd.Series(dtype=float),
            ).le(tolerance_yuan).sum()
        ),
        "exact_match_rate": exact_rate,
        "median_absolute_difference_yuan": median_abs,
        "minimum_pairs": minimum_pairs,
        "minimum_exact_rate": minimum_exact_rate,
        "mismatch_samples": mismatch_samples,
        "gate_pass": gate_pass,
    }


def assemble_composite_factor_input(
    cninfo_factor_input: pd.DataFrame,
    legacy_quarterly: pd.DataFrame,
    historical_codes: Iterable[str],
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Add only historical bonds with no CNINFO event, preserving quarantines."""
    cninfo = cninfo_factor_input.copy()
    legacy = legacy_quarterly.copy()
    cninfo["bond_code"] = (
        cninfo["bond_code"].astype(str).str.strip().str.zfill(6)
    )
    legacy["bond_code"] = (
        legacy["bond_code"].astype(str).str.strip().str.zfill(6)
    )
    historical = {str(code).strip().zfill(6) for code in historical_codes}
    cninfo_codes = set(cninfo["bond_code"])
    cninfo_usable_codes = _usable_codes(cninfo)
    supplement_codes = (
        set(legacy["bond_code"]).intersection(historical)
        - cninfo_usable_codes
    )
    supplement = legacy.loc[
        legacy["bond_code"].isin(supplement_codes)
    ].copy()
    supplement["research_selection_reason"] = (
        "SZSE_LEGACY_QUARTERLY_SUPPLEMENT_NO_CNINFO_HISTORY"
    )
    if "quarantined" not in supplement.columns:
        supplement["quarantined"] = False
    if "quarantine_reason" not in supplement.columns:
        supplement["quarantine_reason"] = ""
    if "quarantine_related_interval_ids" not in supplement.columns:
        supplement["quarantine_related_interval_ids"] = ""

    for column in cninfo.columns:
        if column not in supplement.columns:
            supplement[column] = ""
    for column in supplement.columns:
        if column not in cninfo.columns:
            cninfo[column] = ""
    supplement = supplement[cninfo.columns]
    composite = pd.concat([cninfo, supplement], ignore_index=True)
    _validate_observation_identities(composite, "composite factor input")
    usable_overlap = cninfo_usable_codes.intersection(
        set(supplement["bond_code"])
    )
    if usable_overlap:
        raise ValueError("legacy supplement overlaps CNINFO bond histories")
    composite = composite.sort_values(
        ["bond_code", "effective_date", "first_public_at"],
        kind="mergesort",
    ).reset_index(drop=True)
    summary = {
        "cninfo_rows": int(len(cninfo)),
        "cninfo_bonds": int(len(cninfo_codes)),
        "legacy_supplement_rows": int(len(supplement)),
        "legacy_supplement_bonds": int(len(supplement_codes)),
        "composite_rows": int(len(composite)),
        "composite_bonds": int(composite["bond_code"].nunique()),
        "quarantined_rows_preserved": int(
            pd.Series(composite["quarantined"])
            .astype(str).str.lower().isin({"true", "1"}).sum()
        ),
        "source_disjoint": not usable_overlap,
        "quarantined_cninfo_overlap_codes": sorted(
            cninfo_codes.intersection(set(supplement["bond_code"]))
        ),
    }
    return supplement.reset_index(drop=True), composite, summary


def append_direct_exchange_supplement(
    base_composite: pd.DataFrame,
    direct_observations: pd.DataFrame,
    historical_codes: Iterable[str],
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Append only parsed, code-matched official events for still-missing bonds."""
    base = base_composite.copy()
    direct = direct_observations.copy()
    required = set(OBSERVATION_COLUMNS)
    missing = sorted(required.difference(direct.columns))
    if missing:
        raise ValueError(f"direct exchange observations missing columns: {missing}")
    for frame in (base, direct):
        frame["bond_code"] = (
            frame["bond_code"].astype(str).str.strip().str.zfill(6)
        )
    historical = {str(code).strip().zfill(6) for code in historical_codes}
    existing_codes = set(base["bond_code"])
    existing_usable_codes = _usable_codes(base)
    parsed = direct.loc[
        direct["parse_status"].eq("PARSED")
        & direct["source"].isin({"SSE", "SZSE"})
        & direct["bond_code"].str.startswith(CB_CODE_PREFIXES)
        & direct["bond_code"].isin(historical)
    ].copy()
    supplement_codes = set(parsed["bond_code"]) - existing_usable_codes
    supplement = parsed.loc[
        parsed["bond_code"].isin(supplement_codes)
    ].copy()
    supplement["research_selection_reason"] = (
        "DIRECT_EXCHANGE_PARSED_SUPPLEMENT_NO_EXISTING_HISTORY"
    )
    if "quarantined" not in supplement.columns:
        supplement["quarantined"] = False
    if "quarantine_reason" not in supplement.columns:
        supplement["quarantine_reason"] = ""
    if "quarantine_related_interval_ids" not in supplement.columns:
        supplement["quarantine_related_interval_ids"] = ""

    for column in base.columns:
        if column not in supplement.columns:
            supplement[column] = ""
    supplement = supplement[base.columns]
    combined = pd.concat([base, supplement], ignore_index=True)
    _validate_observation_identities(combined, "direct exchange composite")
    usable_overlap = existing_usable_codes.intersection(
        set(supplement["bond_code"])
    )
    if usable_overlap:
        raise ValueError(
            "direct exchange supplement overlaps existing bond histories"
        )
    combined = combined.sort_values(
        ["bond_code", "effective_date", "first_public_at"],
        kind="mergesort",
    ).reset_index(drop=True)
    status_counts = {
        str(key): int(value)
        for key, value in direct["parse_status"].value_counts().items()
    }
    summary = {
        "direct_observation_rows": int(len(direct)),
        "direct_parse_status_counts": status_counts,
        "direct_parsed_historical_bonds": int(parsed["bond_code"].nunique()),
        "direct_supplement_rows": int(len(supplement)),
        "direct_supplement_bonds": int(len(supplement_codes)),
        "direct_supplement_codes": sorted(supplement_codes),
        "direct_source_disjoint": not usable_overlap,
        "quarantined_base_overlap_codes": sorted(
            existing_codes.intersection(set(supplement["bond_code"]))
        ),
        "composite_rows_after_direct": int(len(combined)),
        "composite_bonds_after_direct": int(combined["bond_code"].nunique()),
    }
    return supplement.reset_index(drop=True), combined, summary


def _historical_activity_codes(
    activity: pd.DataFrame,
    *,
    as_of: str,
    panel_start: str,
) -> set[str]:
    work = activity.copy()
    start = pd.to_datetime(work["conv_start_date"], errors="coerce")
    end = pd.to_datetime(work["last_trade_date"], errors="coerce")
    mask = (
        start.notna()
        & start.le(pd.Timestamp(as_of))
        & (end.isna() | end.ge(pd.Timestamp(panel_start)))
    )
    codes = work.loc[mask, "bond_code"].astype(str).str.zfill(6)
    return set(codes[codes.str.startswith(CB_CODE_PREFIXES)])


def audit_activity_denominator(
    universe: pd.DataFrame,
    *,
    daily_dir: Path,
    as_of: str,
) -> dict:
    """Keep missing price files in an independent market-list denominator."""
    work = universe.copy()
    work["bond_code"] = (
        work["bond_code"].astype(str).str.strip().str.zfill(6)
    )
    work = work.loc[
        work["bond_code"].str.startswith(CB_CODE_PREFIXES)
    ].drop_duplicates("bond_code", keep="last")
    list_dates = pd.to_datetime(
        work.get("list_date", pd.Series(index=work.index, dtype=object)),
        errors="coerce",
    )
    conversion_dates = pd.to_datetime(
        work.get(
            "conv_start_date", pd.Series(index=work.index, dtype=object)
        ),
        errors="coerce",
    )
    cutoff = pd.Timestamp(as_of)
    first_known_market_date = pd.concat(
        [list_dates, conversion_dates], axis=1
    ).min(axis=1)
    # Unknown dates must not make a listed market security disappear from the
    # independent denominator.  Only an explicitly future first market date
    # can exclude it from the as-of population.
    should_have_traded = (
        first_known_market_date.isna()
        | first_known_market_date.le(cutoff)
    )
    expected_codes = set(work.loc[should_have_traded, "bond_code"])
    daily_codes = {
        file.stem.strip().zfill(6)
        for file in Path(daily_dir).glob("*.csv")
        if file.stem.strip().isdigit()
    }
    missing_codes = sorted(expected_codes - daily_codes)
    invalid_codes: list[str] = []
    for code in sorted(expected_codes.intersection(daily_codes)):
        path = Path(daily_dir) / f"{code}.csv"
        try:
            sample = pd.read_csv(
                path,
                usecols=lambda column: column in {"date", "close"},
            )
            if not {"date", "close"}.issubset(sample.columns):
                invalid_codes.append(code)
                continue
            dates = pd.to_datetime(sample.get("date"), errors="coerce")
            closes = pd.to_numeric(sample.get("close"), errors="coerce")
            usable = (
                dates.notna()
                & dates.le(cutoff)
                & closes.notna()
                & closes.gt(0)
            )
            if not usable.any():
                invalid_codes.append(code)
        except (OSError, ValueError, pd.errors.ParserError):
            invalid_codes.append(code)
    return {
        "as_of": as_of,
        "market_list_bonds": int(len(work)),
        "expected_historical_daily_bonds": int(len(expected_codes)),
        "daily_file_bonds": int(len(daily_codes)),
        "missing_historical_daily_file_count": int(len(missing_codes)),
        "missing_historical_daily_file_codes": missing_codes,
        "invalid_historical_daily_file_count": int(len(invalid_codes)),
        "invalid_historical_daily_file_codes": invalid_codes,
        "gate_pass": len(missing_codes) == 0 and len(invalid_codes) == 0,
    }


def build_balance_composite(
    *,
    legacy_path: Path = SZSE_LEGACY_BALANCE_PATH,
    cninfo_factor_input_path: Path = CNINFO_FACTOR_INPUT_PATH,
    universe_path: Path = UNIVERSE_PATH,
    legacy_audit_path: Path = SZSE_LEGACY_AUDIT_PATH,
    cninfo_coverage_path: Path = CNINFO_COVERAGE_PATH,
    direct_observations_path: Path = DIRECT_OBSERVATIONS_PATH,
    direct_metadata_path: Path = DIRECT_METADATA_PATH,
    direct_status_path: Path = DIRECT_QUERY_STATUS_PATH,
    direct_audit_path: Path = DIRECT_AUDIT_PATH,
    anomaly_audit_path: Path = ANOMALY_AUDIT_PATH,
    cninfo_observations_path: Path = CNINFO_OBSERVATIONS_PATH,
    cninfo_clean_observations_path: Path = CNINFO_CLEAN_OBSERVATIONS_PATH,
    szse_conversion_path: Path = SZSE_CONVERSION_PATH,
    legacy_manifest_path: Path = LEGACY_MANIFEST_PATH,
    legacy_benchmark_path: Path = LEGACY_BENCHMARK_PATH,
    anomaly_action_path: Path = ANOMALY_ACTION_PATH,
    anomaly_supplemental_path: Path = ANOMALY_SUPPLEMENTAL_PATH,
    quarterly_path: Path = LEGACY_QUARTERLY_PATH,
    supplement_path: Path = LEGACY_SUPPLEMENT_PATH,
    direct_supplement_path: Path = DIRECT_SUPPLEMENT_PATH,
    composite_path: Path = COMPOSITE_FACTOR_INPUT_PATH,
    audit_path: Path = COMPOSITE_AUDIT_PATH,
    daily_dir: Path = CB_DAILY_DIR,
    as_of: str = "2026-08-03",
    panel_start: str = "2018-09-04",
    _lock_held: bool = False,
) -> dict:
    """Build, audit, and persist the research-only composite factor input."""
    if not _lock_held:
        lock_target = Path(audit_path).parent / "balance_composite_pipeline"
        with exclusive_artifact_lock(lock_target):
            return build_balance_composite(
                legacy_path=legacy_path,
                cninfo_factor_input_path=cninfo_factor_input_path,
                universe_path=universe_path,
                legacy_audit_path=legacy_audit_path,
                cninfo_coverage_path=cninfo_coverage_path,
                direct_observations_path=direct_observations_path,
                direct_metadata_path=direct_metadata_path,
                direct_status_path=direct_status_path,
                direct_audit_path=direct_audit_path,
                anomaly_audit_path=anomaly_audit_path,
                cninfo_observations_path=cninfo_observations_path,
                cninfo_clean_observations_path=cninfo_clean_observations_path,
                szse_conversion_path=szse_conversion_path,
                legacy_manifest_path=legacy_manifest_path,
                legacy_benchmark_path=legacy_benchmark_path,
                anomaly_action_path=anomaly_action_path,
                anomaly_supplemental_path=anomaly_supplemental_path,
                quarterly_path=quarterly_path,
                supplement_path=supplement_path,
                direct_supplement_path=direct_supplement_path,
                composite_path=composite_path,
                audit_path=audit_path,
                daily_dir=daily_dir,
                as_of=as_of,
                panel_start=panel_start,
                _lock_held=True,
            )
    legacy_path = Path(legacy_path)
    cninfo_factor_input_path = Path(cninfo_factor_input_path)
    universe_path = Path(universe_path)
    output_paths = {
        "legacy_quarterly": Path(quarterly_path),
        "legacy_supplement": Path(supplement_path),
        "direct_supplement": Path(direct_supplement_path),
        "composite": Path(composite_path),
    }
    source_paths = [
        legacy_path,
        cninfo_factor_input_path,
        universe_path,
        Path(legacy_audit_path),
        Path(cninfo_coverage_path),
        Path(anomaly_audit_path),
        Path(direct_observations_path),
        Path(direct_metadata_path),
        Path(direct_status_path),
        Path(direct_audit_path),
        Path(cninfo_observations_path),
        Path(cninfo_clean_observations_path),
        Path(szse_conversion_path),
        Path(legacy_manifest_path),
        Path(legacy_benchmark_path),
        Path(anomaly_action_path),
        Path(anomaly_supplemental_path),
    ]
    base_fingerprint = {
        str(path): _safe_sha256(path) for path in source_paths
    }
    base_fingerprint["daily_dir_manifest"] = _directory_fingerprint(
        Path(daily_dir)
    )
    preserved_outputs = _current_output_fingerprints(output_paths)
    generated_at = pd.Timestamp.now(tz="Asia/Shanghai").isoformat()
    try:
        legacy = pd.read_csv(legacy_path, dtype={"bond_code": str})
        cninfo = pd.read_csv(
            cninfo_factor_input_path, dtype={"bond_code": str}
        )
        universe = pd.read_csv(universe_path, dtype={"bond_code": str})
        legacy_audit = _read_json(Path(legacy_audit_path))
        cninfo_audit = _read_json(Path(cninfo_coverage_path))
        anomaly_audit = _read_json(Path(anomaly_audit_path))
        direct_audit = _read_json(Path(direct_audit_path))

        legacy_quarterly = derive_legacy_quarterly_events(
            legacy, panel_start=panel_start
        )
        activity, activity_quality = build_daily_activity_universe(
            universe,
            daily_dir=Path(daily_dir),
            legacy_balance=legacy,
        )
        denominator = audit_activity_denominator(
            universe, daily_dir=Path(daily_dir), as_of=as_of
        )
        cb_activity = activity.loc[
            activity["bond_code"].astype(str).str.startswith(CB_CODE_PREFIXES)
        ].copy()
        historical_codes = _historical_activity_codes(
            cb_activity, as_of=as_of, panel_start=panel_start
        )
        supplement, base_composite, assembly = (
            assemble_composite_factor_input(
                cninfo, legacy_quarterly, historical_codes
            )
        )

        (
            direct_targets,
            relevant_metadata,
            direct_statuses,
            raw_direct_observations,
            direct_fingerprints,
        ) = _direct_current_inputs(
            universe=universe,
            legacy=legacy,
            cninfo_factor_input_path=cninfo_factor_input_path,
            published_legacy_supplement_path=Path(supplement_path),
            metadata_path=Path(direct_metadata_path),
            status_path=Path(direct_status_path),
            observations_path=Path(direct_observations_path),
            daily_dir=Path(daily_dir),
            as_of=as_of,
            panel_start=panel_start,
        )
        validated_direct, direct_linkage = validated_observation_view(
            relevant_metadata, raw_direct_observations
        )
        direct_supplement, composite, direct_assembly = (
            append_direct_exchange_supplement(
                base_composite, validated_direct, historical_codes
            )
        )
        assembly.update(direct_assembly)
        assembly["composite_rows"] = int(len(composite))
        assembly["composite_bonds"] = int(
            composite["bond_code"].nunique()
        )

        cninfo_usable = cninfo.loc[~_quarantine_mask(cninfo)].copy()
        reconciliation = reconcile_quarterly_sources(
            legacy_quarterly, cninfo_usable
        )
        supplement_integrity = audit_observation_integrity(
            supplement.loc[~_quarantine_mask(supplement)], universe
        )
        direct_supplement_integrity = audit_observation_integrity(
            direct_supplement.loc[
                ~_quarantine_mask(direct_supplement)
            ],
            universe,
        )
        usable = composite.loc[~_quarantine_mask(composite)].copy()
        composite_integrity = audit_observation_integrity(usable, universe)
        coverage = audit_balance_coverage(
            usable,
            cb_activity,
            as_of=as_of,
            min_coverage=MIN_COVERAGE_GATE,
            freshness_days=120,
            panel_start=panel_start,
            audit_lag_days=15,
        )
        quarantine_preserved, quarantine_detail = (
            _quarantine_rows_preserved(cninfo, composite)
        )
        binding_checks, binding_detail = _audit_binding_checks(
            legacy_audit=legacy_audit,
            cninfo_audit=cninfo_audit,
            anomaly_audit=anomaly_audit,
            direct_audit=direct_audit,
            legacy_path=legacy_path,
            cninfo_factor_input_path=cninfo_factor_input_path,
            universe_path=universe_path,
            daily_dir=Path(daily_dir),
            cninfo_observations_path=Path(cninfo_observations_path),
            cninfo_clean_observations_path=Path(
                cninfo_clean_observations_path
            ),
            szse_conversion_path=Path(szse_conversion_path),
            legacy_manifest_path=Path(legacy_manifest_path),
            legacy_benchmark_path=Path(legacy_benchmark_path),
            direct_fingerprints=direct_fingerprints,
            direct_targets=direct_targets,
            as_of=as_of,
            panel_start=panel_start,
            anomaly_input_paths=[
                Path(cninfo_clean_observations_path),
                Path(szse_conversion_path),
                Path(anomaly_action_path),
                Path(anomaly_supplemental_path),
                Path(legacy_manifest_path),
                Path(legacy_audit_path),
                Path(cninfo_coverage_path),
            ],
        )
        published_supplement = pd.read_csv(
            Path(supplement_path), dtype=str
        ).fillna("")
        supplement_matches_direct_anchor = (
            _direct_frame_sha256(published_supplement)
            == _direct_frame_sha256(supplement.fillna("").astype(str))
        )
        checks = {
            **binding_checks,
            "published_legacy_supplement_matches_candidate": (
                supplement_matches_direct_anchor
            ),
            "quarterly_source_reconciliation": bool(
                reconciliation.get("gate_pass", False)
            ),
            "supplement_integrity": bool(
                supplement_integrity.get("gate_pass", False)
            ),
            "direct_supplement_integrity": bool(
                direct_supplement_integrity.get("gate_pass", False)
            ),
            "composite_integrity": bool(
                composite_integrity.get("gate_pass", False)
            ),
            "composite_coverage": bool(coverage.get("gate_pass", False)),
            "activity_denominator_complete": bool(
                denominator.get("gate_pass", False)
            ),
            "source_disjoint": bool(assembly["source_disjoint"]),
            "direct_source_disjoint": bool(
                assembly["direct_source_disjoint"]
            ),
            "direct_observation_linkage_valid": (
                direct_linkage["invalid_linked_observation_rows"] == 0
            ),
            "existing_quarantine_preserved": quarantine_preserved,
            "cninfo_quarantine_explicit": (
                _quarantine_values_are_explicit(cninfo)
            ),
            "composite_quarantine_explicit": (
                _quarantine_values_are_explicit(composite)
            ),
        }
        candidate_fingerprint = {
            "legacy_quarterly_sha256": _direct_frame_sha256(
                legacy_quarterly
            ),
            "legacy_supplement_sha256": _direct_frame_sha256(supplement),
            "direct_supplement_sha256": _direct_frame_sha256(
                direct_supplement
            ),
            "composite_sha256": _direct_frame_sha256(composite),
        }
        run_payload = json.dumps(
            {
                "audit_version": COMPOSITE_AUDIT_VERSION,
                "input": base_fingerprint,
                "candidate": candidate_fingerprint,
            },
            ensure_ascii=False,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        result = {
            "generated_at": generated_at,
            "run_id": hashlib.sha256(run_payload).hexdigest()[:20],
            "audit_version": COMPOSITE_AUDIT_VERSION,
            "scope": (
                "CNINFO_ANOMALY_GATED_PLUS_SZSE_LEGACY_QUARTERLY_"
                "PLUS_DIRECT_EXCHANGE_MISSING_BONDS"
            ),
            "as_of": as_of,
            "panel_start": panel_start,
            "assembly": assembly,
            "coverage": coverage,
            "activity_denominator": denominator,
            "supplement_integrity": supplement_integrity,
            "direct_supplement_integrity": direct_supplement_integrity,
            "composite_integrity": composite_integrity,
            "quarterly_source_reconciliation": reconciliation,
            "activity_universe_quality": activity_quality,
            "direct_observation_linkage": direct_linkage,
            "upstream_audit_binding": binding_detail,
            "quarantine_preservation": quarantine_detail,
            "checks": checks,
            "data_gate_pass": all(checks.values()),
            "input_fingerprint": base_fingerprint,
            "candidate_fingerprint": candidate_fingerprint,
            "outputs_published": False,
            "dynamic_balance_factor_status": "尚未验证",
        }
        if result["data_gate_pass"]:
            _atomic_csv(legacy_quarterly, Path(quarterly_path))
            _atomic_csv(supplement, Path(supplement_path))
            _atomic_csv(direct_supplement, Path(direct_supplement_path))
            _atomic_csv(composite, Path(composite_path))
            result["outputs_published"] = True
            result["output_fingerprint"] = _current_output_fingerprints(
                output_paths
            )
            result["data_status"] = (
                "COMPOSITE_READY_PENDING_SIGNAL_AVAILABILITY"
            )
        else:
            result["output_fingerprint"] = {}
            result["preserved_output_fingerprint"] = preserved_outputs
            result["data_status"] = "WAIT_DATA"
    except Exception as exc:  # noqa: BLE001 - publish a closed failure audit
        result = {
            "generated_at": generated_at,
            "audit_version": COMPOSITE_AUDIT_VERSION,
            "as_of": as_of,
            "panel_start": panel_start,
            "data_gate_pass": False,
            "outputs_published": False,
            "data_status": "WAIT_DATA",
            "dynamic_balance_factor_status": "尚未验证",
            "fatal_error": f"{type(exc).__name__}: {exc}"[:2000],
            "input_fingerprint": base_fingerprint,
            "preserved_output_fingerprint": preserved_outputs,
        }
    _atomic_json(result, Path(audit_path))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(
        description="构造官方季度余额多源研究输入"
    )
    parser.add_argument("--as-of", default="2026-08-03")
    args = parser.parse_args()
    result = build_balance_composite(as_of=args.as_of)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if not result.get("data_gate_pass", False):
        raise SystemExit(2)


if __name__ == "__main__":
    main()
