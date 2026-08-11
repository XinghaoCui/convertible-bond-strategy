"""Read and validate strategy-independent corporate-action history."""
from __future__ import annotations

import datetime as dt
import functools
import hashlib
import json
import re
from pathlib import Path
from urllib.parse import urlparse

import pandas as pd

from src.config import DATA_DIR
from src.data.file_lock import exclusive_artifact_lock
from src.data.fetch_corporate_action_history import (
    EVENT_COLUMNS,
    EVENT_HISTORY_PATH,
    HISTORY_CLASSIFIER_VERSION,
    HISTORY_COVERAGE_PATH,
    HISTORY_INTEGRITY_VERSION,
    HISTORY_QUERY_VERSION,
    RAW_HISTORY_PATH,
)

FORMAL_EXIT_TYPES = {"OFFICIAL_REDEEM", "OFFICIAL_MATURITY_REDEMPTION"}
REDEMPTION_GUARD_PATH = DATA_DIR / "redemption" / "redemption_guard_latest.csv"
VERIFIED_CASH_EVENT_PATH = (
    DATA_DIR / "redemption" / "terminal_verified_cash_events.csv"
)
VERIFIED_CASH_MANIFEST_PATH = (
    DATA_DIR / "redemption" / "terminal_verified_cash_events.json"
)
VERIFIED_CASH_SCHEMA_VERSION = "terminal_verified_cash_v2"
VERIFIED_CASH_EVIDENCE_LEVEL = "PDF_BODY_VERIFIED"
VERIFIED_CASH_BASIS = "OFFICIAL_PDF_PERSONAL_NET_PER_BOND"
VERIFIED_CASH_MATCH_METHOD = (
    "HUMAN_VERIFIED_PDF_FINGERPRINT_PAYMENT_DATE"
)
VERIFIED_CASH_EVENT_PREFIX = "verified_cash:"
VERIFIED_CASH_EVENT_STAGES = frozenset({
    "IMPLEMENTATION",
    "REMINDER",
    "RESULT",
})
VERIFIED_CASH_PDF_HOSTS = frozenset({
    "disc.static.szse.cn",
    "static.cninfo.com.cn",
    "static.sse.com.cn",
})
ACCOUNT_DEPENDENT_RECOVERY_PATH = (
    DATA_DIR / "redemption" / "terminal_account_dependent_recovery.csv"
)
ACCOUNT_DEPENDENT_RECOVERY_MANIFEST_PATH = (
    DATA_DIR / "redemption" / "terminal_account_dependent_recovery.json"
)


def is_official_verified_cash_pdf_url(value: object) -> bool:
    """Accept only HTTPS PDF evidence hosted by the official exchanges."""
    try:
        parsed = urlparse(str(value).strip())
    except (TypeError, ValueError):
        return False
    return (
        parsed.scheme.lower() == "https"
        and (parsed.hostname or "").lower() in VERIFIED_CASH_PDF_HOSTS
        and parsed.path.lower().endswith(".pdf")
    )


def _with_verified_cash_read_lock(function):
    @functools.wraps(function)
    def wrapped(*args, **kwargs):
        event_path = Path(kwargs["event_path"])
        with exclusive_artifact_lock(event_path):
            return function(*args, **kwargs)

    return wrapped


def _read_state(path: Path) -> dict:
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError) as exc:
        raise RuntimeError("缺少历史公司行为连续覆盖状态") from exc
    if not isinstance(value, dict):
        raise RuntimeError("历史公司行为覆盖状态格式错误")
    return value


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _source_descriptor_path(source: object, *, label: str) -> Path:
    if not isinstance(source, dict):
        raise RuntimeError(f"verified terminal cash manifest has no {label}")
    path_text = str(source.get("path", "")).strip()
    expected = str(source.get("sha256", "")).strip().lower()
    if not path_text or not re.fullmatch(r"[0-9a-f]{64}", expected):
        raise RuntimeError(
            f"verified terminal cash manifest has invalid {label} fingerprint"
        )
    path = Path(path_text)
    if not path.exists():
        raise RuntimeError(
            f"verified terminal cash source is missing: {label}; regenerate promotion"
        )
    return path


def _validate_terminal_audit_contract(
    terminal_manifest_path: Path,
    terminal_manifest_json_path: Path,
    promoted_identity: object,
) -> dict:
    try:
        audit = json.loads(
            Path(terminal_manifest_json_path).read_text(encoding="utf-8")
        )
    except (OSError, TypeError, ValueError) as exc:
        raise RuntimeError("terminal evidence audit JSON is invalid") from exc
    if not isinstance(audit, dict):
        raise RuntimeError("terminal evidence audit JSON is invalid")
    terminal_hash = _sha256(terminal_manifest_path)
    if str(audit.get("manifest_csv_sha256", "")).lower() != terminal_hash:
        raise RuntimeError("terminal evidence CSV/JSON hash mismatch")
    recorded_path = str(audit.get("manifest_csv", "")).strip()
    if not recorded_path or Path(recorded_path).resolve() != Path(
        terminal_manifest_path
    ).resolve():
        raise RuntimeError("terminal evidence audit points to another CSV")
    semantic = str(audit.get("manifest_semantic_sha256", "")).lower()
    if not re.fullmatch(r"[0-9a-f]{64}", semantic):
        raise RuntimeError("terminal evidence semantic hash is invalid")
    if audit.get("official_universe_binding_status") != "BOUND":
        raise RuntimeError("terminal evidence audit is not identity-bound")
    if int(audit.get("coverage_blocker_count", -1)) != 0:
        raise RuntimeError("terminal evidence audit has coverage blockers")
    cutoff = pd.to_datetime(audit.get("market_cutoff"), errors="coerce")
    if pd.isna(cutoff):
        raise RuntimeError("terminal evidence audit cutoff is invalid")
    audit_inputs = audit.get("inputs")
    audit_identity = (
        audit_inputs.get("official_listing_identity")
        if isinstance(audit_inputs, dict)
        else None
    )
    if not isinstance(audit_identity, dict) or not isinstance(
        promoted_identity, dict
    ):
        raise RuntimeError("verified terminal cash has no identity contract")
    identity_fields = (
        "path",
        "sha256",
        "manifest_path",
        "manifest_sha256",
        "identity_set_sha256",
        "row_count",
        "complete_through",
        "source_status",
    )
    if any(
        str(audit_identity.get(field, ""))
        != str(promoted_identity.get(field, ""))
        for field in identity_fields
    ):
        raise RuntimeError("verified terminal cash identity contract changed")
    identity_path = _validate_source_hash(
        {
            "path": audit_identity.get("path"),
            "sha256": audit_identity.get("sha256"),
        },
        label="official identity CSV",
    )
    identity_manifest_path = _validate_source_hash(
        {
            "path": audit_identity.get("manifest_path"),
            "sha256": audit_identity.get("manifest_sha256"),
        },
        label="official identity manifest",
    )
    try:
        identity_manifest = json.loads(
            identity_manifest_path.read_text(encoding="utf-8")
        )
    except (OSError, TypeError, ValueError) as exc:
        raise RuntimeError("official identity manifest is invalid") from exc
    if not isinstance(identity_manifest, dict):
        raise RuntimeError("official identity manifest is invalid")
    if identity_manifest.get("status") != "PASSED":
        raise RuntimeError("official identity manifest is not PASSED")
    if identity_manifest.get("source_family") != "SSE_SZSE_OFFICIAL":
        raise RuntimeError("official identity source is not official")
    if identity_manifest.get("parser_version") != "official_cb_listing_identity_v2":
        raise RuntimeError("official identity parser version is not approved")
    if identity_manifest.get("exclusive_run_lock") is not True or identity_manifest.get(
        "strict_pagination_and_count_checks"
    ) is not True:
        raise RuntimeError("official identity build contract is incomplete")
    if identity_manifest.get("csv_sha256") != _sha256(identity_path):
        raise RuntimeError("official identity manifest CSV hash mismatch")
    complete_through = pd.to_datetime(
        audit_identity.get("complete_through"), errors="coerce"
    )
    if pd.isna(complete_through) or cutoff.normalize() > complete_through.normalize():
        raise RuntimeError("official identity does not cover terminal cutoff")
    identity = pd.read_csv(identity_path, dtype={"bond_code": str})
    if "bond_code" not in identity.columns:
        raise RuntimeError("official identity CSV has no bond_code")
    codes = identity["bond_code"].astype(str).str.zfill(6)
    if codes.duplicated().any() or not codes.str.fullmatch(r"\d{6}").all():
        raise RuntimeError("official identity CSV has invalid bond codes")
    set_hash = hashlib.sha256(
        "\n".join(sorted(set(codes))).encode("ascii")
    ).hexdigest()
    expected_count = int(audit.get("official_identity_count", -1))
    if expected_count != len(identity) or expected_count != int(
        audit_identity.get("row_count", -1)
    ):
        raise RuntimeError("official identity count changed")
    for field in (
        "verified_row_count",
        "target_identity_count",
        "official_identity_count",
    ):
        if identity_manifest.get(field) != expected_count:
            raise RuntimeError("official identity manifest count changed")
    if identity_manifest.get("identity_set_sha256") != set_hash:
        raise RuntimeError("official identity manifest set changed")
    if set_hash != str(audit.get("official_identity_set_sha256", "")).lower():
        raise RuntimeError("terminal audit identity set changed")
    if set_hash != str(audit_identity.get("identity_set_sha256", "")).lower():
        raise RuntimeError("official identity set changed")
    return audit


def _validate_source_hash(source: object, *, label: str) -> Path:
    path = _source_descriptor_path(source, label=label)
    expected = str(source["sha256"]).strip().lower()
    if _sha256(path) != expected:
        raise RuntimeError(
            f"verified terminal cash source changed: {label}; regenerate promotion"
        )
    return path


@_with_verified_cash_read_lock
def _load_verified_cash_events(
    *,
    base_events: pd.DataFrame,
    base_path: Path,
    event_path: Path,
    manifest_path: Path,
) -> pd.DataFrame:
    event_path = Path(event_path)
    manifest_path = Path(manifest_path)
    if not event_path.exists() and not manifest_path.exists():
        return pd.DataFrame(columns=EVENT_COLUMNS)
    if not event_path.exists() or not manifest_path.exists():
        raise RuntimeError(
            "verified terminal cash sidecar is incomplete; regenerate promotion"
        )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, TypeError, ValueError) as exc:
        raise RuntimeError("verified terminal cash manifest is invalid") from exc
    if not isinstance(manifest, dict):
        raise RuntimeError("verified terminal cash manifest is invalid")
    if manifest.get("schema_version") != VERIFIED_CASH_SCHEMA_VERSION:
        raise RuntimeError("verified terminal cash schema version is stale")

    expected_output_hash = str(manifest.get("output_sha256", "")).lower()
    if (
        not re.fullmatch(r"[0-9a-f]{64}", expected_output_hash)
        or _sha256(event_path) != expected_output_hash
    ):
        raise RuntimeError("verified terminal cash sidecar hash mismatch")
    inputs = manifest.get("inputs")
    if not isinstance(inputs, dict):
        raise RuntimeError("verified terminal cash manifest has no inputs")
    history_source_path = _validate_source_hash(
        inputs.get("corporate_action_history"), label="history"
    )
    _validate_source_hash(
        inputs.get("corporate_action_coverage"), label="history coverage"
    )
    _validate_source_hash(
        inputs.get("raw_corporate_action_history"), label="raw history"
    )
    review_queue_path = _validate_source_hash(
        inputs.get("review_queue"), label="review queue"
    )
    terminal_manifest_path = _validate_source_hash(
        inputs.get("terminal_manifest"), label="terminal manifest"
    )
    terminal_manifest_json_path = _validate_source_hash(
        inputs.get("terminal_manifest_json"),
        label="terminal manifest JSON",
    )
    _validate_terminal_audit_contract(
        terminal_manifest_path,
        terminal_manifest_json_path,
        inputs.get("official_listing_identity"),
    )
    pdf_sources = inputs.get("pdf_extract_files")
    if not isinstance(pdf_sources, list) or not pdf_sources:
        raise RuntimeError("verified terminal cash manifest has no PDF sources")
    pdf_paths: list[Path] = []
    for index, source in enumerate(pdf_sources):
        pdf_paths.append(
            _validate_source_hash(source, label=f"PDF source {index + 1}")
        )
    official_pdf_sources = inputs.get("official_pdf_files")
    if not isinstance(official_pdf_sources, list):
        raise RuntimeError(
            "verified terminal cash manifest has no official PDF files"
        )
    official_pdf_paths: dict[str, Path] = {}
    cache_root: Path | None = None
    for index, source in enumerate(official_pdf_sources):
        path = _validate_source_hash(
            source,
            label=f"official PDF file {index + 1}",
        )
        digest = _sha256(path)
        if path.name.lower() != f"{digest}.pdf" or path.parent.name != digest[:2]:
            raise RuntimeError(
                "verified official PDF is not stored under its content hash"
            )
        current_root = path.parent.parent.resolve()
        if cache_root is None:
            cache_root = current_root
        elif current_root != cache_root:
            raise RuntimeError("verified official PDF cache roots disagree")
        if digest in official_pdf_paths:
            raise RuntimeError("verified official PDF manifest has duplicates")
        official_pdf_paths[digest] = path
    resolution_source = inputs.get("terminal_cash_date_resolutions")
    resolution_manifest_source = inputs.get(
        "terminal_cash_date_resolution_manifest"
    )
    if bool(resolution_source) != bool(resolution_manifest_source):
        raise RuntimeError(
            "verified terminal cash resolution inputs are incomplete"
        )
    resolution_path: Path | None = None
    resolution_manifest_path: Path | None = None
    if resolution_source and resolution_manifest_source:
        resolution_path = _validate_source_hash(
            resolution_source,
            label="terminal cash date resolutions",
        )
        resolution_manifest_path = _validate_source_hash(
            resolution_manifest_source,
            label="terminal cash date resolution manifest",
        )

    if history_source_path.resolve() != Path(base_path).resolve():
        raise RuntimeError("verified terminal cash history path mismatch")

    stored_integrity = manifest.get("review_queue_source_integrity")
    if not isinstance(stored_integrity, dict) or not stored_integrity.get("complete"):
        raise RuntimeError(
            "verified terminal cash manifest has no complete source integrity audit"
        )
    integrity_hash_fields = (
        "expected_candidate_set_sha256",
        "actual_candidate_set_sha256",
        "target_set_sha256",
    )
    if any(
        not re.fullmatch(
            r"[0-9a-f]{64}",
            str(stored_integrity.get(field, "")).strip().lower(),
        )
        for field in integrity_hash_fields
    ):
        raise RuntimeError(
            "verified terminal cash source integrity fingerprint is stale"
        )

    # The terminal manifest legitimately changes after promotion when a bond
    # moves to EXECUTABLE_CASH_EVIDENCE_PRESENT. Rebuild its stable candidate
    # basis instead of requiring the old whole-file hash to remain unchanged.
    from src.data.audit_terminal_evidence import (
        _has_executable_cash,
        _review_queue_source_integrity,
    )
    from src.data.audit_terminal_pdf_consistency import audit_pdf_consistency
    from src.data.build_terminal_review_queue import (
        MANIFEST_REQUIRED_COLUMNS,
        QUEUE_COLUMNS,
        _deduplicate_pdf_sources,
    )
    from src.data.extract_corporate_action_pdf import PDF_EXTRACT_COLUMNS
    from src.data.terminal_cash_date_resolutions import (
        RESOLUTION_COLUMNS,
        load_resolutions,
    )

    terminal_manifest = pd.read_csv(
        terminal_manifest_path, dtype=str, keep_default_na=False
    )
    missing_terminal = set(MANIFEST_REQUIRED_COLUMNS) - set(
        terminal_manifest.columns
    )
    if missing_terminal:
        raise RuntimeError(
            "terminal evidence manifest missing columns: "
            f"{sorted(missing_terminal)}"
        )
    review_queue = pd.read_csv(
        review_queue_path, dtype=str, keep_default_na=False
    )
    missing_queue = set(QUEUE_COLUMNS) - set(review_queue.columns)
    if missing_queue:
        raise RuntimeError(
            f"terminal review queue missing columns: {sorted(missing_queue)}"
        )
    review_queue = review_queue.reindex(columns=QUEUE_COLUMNS).fillna("")
    pdf_frames = []
    for path in pdf_paths:
        frame = pd.read_csv(path, dtype=str, keep_default_na=False)
        if "event_id" not in frame.columns:
            raise RuntimeError(
                "terminal PDF source missing event_id column"
            )
        pdf_frames.append(
            frame.reindex(columns=PDF_EXTRACT_COLUMNS).fillna("")
        )
    pdf_extracts = _deduplicate_pdf_sources(
        pd.concat(pdf_frames, ignore_index=True).fillna("")
    )
    current_integrity = _review_queue_source_integrity(
        terminal_manifest,
        pdf_extracts,
        review_queue,
    )
    if not current_integrity.get("complete"):
        raise RuntimeError(
            "verified terminal cash sources no longer match the review queue"
        )
    if any(
        str(current_integrity.get(field, "")).lower()
        != str(stored_integrity.get(field, "")).lower()
        for field in integrity_hash_fields
    ):
        raise RuntimeError(
            "verified terminal cash candidate source set changed; regenerate promotion"
        )

    rows = pd.read_csv(event_path, dtype=str, keep_default_na=False)
    missing = set(EVENT_COLUMNS) - set(rows.columns)
    if missing:
        raise RuntimeError(
            f"verified terminal cash sidecar missing columns: {sorted(missing)}"
        )
    rows = rows.reindex(columns=EVENT_COLUMNS).fillna("")
    if int(manifest.get("event_count", -1)) != len(rows):
        raise RuntimeError("verified terminal cash row count mismatch")
    if int(manifest.get("bond_count", -1)) != rows["bond_code"].nunique():
        raise RuntimeError("verified terminal cash bond count mismatch")
    rows["bond_code"] = rows["bond_code"].astype(str).str.zfill(6)
    event_pdf_hashes = set(rows["source_pdf_sha256"].astype(str).str.lower())
    if event_pdf_hashes != set(official_pdf_paths):
        raise RuntimeError(
            "verified terminal cash events do not match official PDF files"
        )
    cash = pd.to_numeric(rows["cash_per_bond"], errors="coerce")
    known = pd.to_datetime(
        rows["known_at"], errors="coerce", format="mixed", utc=True
    )
    effective = pd.to_datetime(
        rows["effective_date"], errors="coerce", format="mixed", utc=True
    )
    reviewed = pd.to_datetime(
        rows["reviewed_at"], errors="coerce", format="mixed", utc=True
    )
    stages = rows["event_stage"]
    # Date-only announcements cannot prove that same-day cash information was
    # public before the account needed it.  Every promoted stage must predate
    # the payment date.
    causal_dates = known.lt(effective)
    valid = (
        rows["event_id"].str.startswith(VERIFIED_CASH_EVENT_PREFIX)
        & rows["event_id"].str.len().gt(len(VERIFIED_CASH_EVENT_PREFIX))
        & rows["announcement_id"].ne("")
        & rows["bond_code"].str.fullmatch(r"\d{6}")
        & rows["event_type"].isin(FORMAL_EXIT_TYPES)
        & stages.isin(VERIFIED_CASH_EVENT_STAGES)
        & rows["action"].eq("CASH_SETTLE")
        & rows["cash_basis"].eq(VERIFIED_CASH_BASIS)
        & rows["evidence_level"].eq(VERIFIED_CASH_EVIDENCE_LEVEL)
        & rows["match_method"].eq(VERIFIED_CASH_MATCH_METHOD)
        & rows["match_state"].eq("MATCHED")
        & rows["status"].eq("ACTIVE")
        & cash.notna()
        & cash.between(80, 200)
        & known.notna()
        & effective.notna()
        & causal_dates
        & rows["source_pdf_sha256"].str.lower().str.fullmatch(r"[0-9a-f]{64}")
        & rows["review_fingerprint"].str.lower().str.fullmatch(r"[0-9a-f]{64}")
        & rows["reviewer"].ne("")
        & reviewed.notna()
        & rows["announcement_url"].map(
            is_official_verified_cash_pdf_url
        ).astype(bool)
    )
    if not valid.all():
        raise RuntimeError("verified terminal cash sidecar contains invalid rows")
    if (
        rows["event_id"].duplicated().any()
        or rows["bond_code"].duplicated().any()
        or rows["announcement_id"].duplicated().any()
        or rows["source_pdf_sha256"].duplicated().any()
    ):
        raise RuntimeError("verified terminal cash sidecar has duplicate identities")
    if set(rows["event_id"]) & set(base_events["event_id"].astype(str)):
        raise RuntimeError("verified terminal cash event identities collide with history")
    verified_codes = set(
        review_queue.loc[
            review_queue["review_status"].eq("VERIFIED")
            & review_queue["candidate_kind"].isin({
                "FORMAL_REDEMPTION",
                "IDENTITY_FORMAL_REDEMPTION",
            }),
            "bond_code",
        ].astype(str).str.zfill(6)
    )
    if set(rows["bond_code"]) != verified_codes:
        raise RuntimeError(
            "verified terminal cash bond set does not match current verified reviews"
        )
    resolutions = (
        load_resolutions(
            resolution_path,
            resolution_manifest_path,
            required=True,
        )
        if resolution_path is not None and resolution_manifest_path is not None
        else pd.DataFrame(columns=RESOLUTION_COLUMNS)
    )
    consistency = audit_pdf_consistency(review_queue, resolutions)
    if not all(
        _has_executable_cash(
            row.to_frame().T,
            review_queue,
            consistency,
            queue_source_complete=True,
        )
        for _, row in rows.iterrows()
    ):
        raise RuntimeError(
            "verified terminal cash sidecar is not bound to current reviewed evidence"
        )
    return rows


def load_account_dependent_recovery(
    path: Path = ACCOUNT_DEPENDENT_RECOVERY_PATH,
    manifest_path: Path = ACCOUNT_DEPENDENT_RECOVERY_MANIFEST_PATH,
) -> pd.DataFrame:
    """Load hashed account-dependent recovery evidence for conditional use.

    The returned rows are not universal cash events. The backtest engine may
    settle one only after converting its actual position to a complete creditor
    claim and proving that claim is inside the official all-cash tier.
    """
    from src.data.build_terminal_account_dependent_recovery import (
        OUTPUT_COLUMNS,
        SCHEMA_VERSION,
        SOURCE_PATH,
        validate_output,
    )

    path = Path(path)
    manifest_path = Path(manifest_path)
    if not path.exists() or not manifest_path.exists():
        raise FileNotFoundError(
            "缺少账户依赖型重整清偿侧车或其完整性清单"
        )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, TypeError, ValueError) as exc:
        raise RuntimeError("账户依赖型重整清偿清单格式错误") from exc
    if not isinstance(manifest, dict):
        raise RuntimeError("账户依赖型重整清偿清单格式错误")
    if manifest.get("schema_version") != SCHEMA_VERSION:
        raise RuntimeError("账户依赖型重整清偿侧车版本过期，需重新构建")
    expected_output_hash = str(manifest.get("output_sha256", "")).lower()
    if (
        not re.fullmatch(r"[0-9a-f]{64}", expected_output_hash)
        or _sha256(path) != expected_output_hash
    ):
        raise RuntimeError("账户依赖型重整清偿侧车哈希不一致")
    source_path = Path(str(manifest.get("source_path", "")))
    expected_source_hash = str(manifest.get("source_sha256", "")).lower()
    if (
        source_path.resolve() != Path(SOURCE_PATH).resolve()
        or not source_path.exists()
        or not re.fullmatch(r"[0-9a-f]{64}", expected_source_hash)
        or _sha256(source_path) != expected_source_hash
    ):
        raise RuntimeError("账户依赖型重整清偿来源发生变化，需重新构建")

    rows = pd.read_csv(path, dtype=str, keep_default_na=False)
    missing = set(OUTPUT_COLUMNS) - set(rows.columns)
    if missing:
        raise RuntimeError(
            f"账户依赖型重整清偿侧车缺列：{sorted(missing)}"
        )
    try:
        rows = validate_output(rows.reindex(columns=OUTPUT_COLUMNS))
    except ValueError as exc:
        raise RuntimeError("账户依赖型重整清偿侧车未通过校验") from exc
    if int(manifest.get("record_count", -1)) != len(rows):
        raise RuntimeError("账户依赖型重整清偿侧车行数不一致")
    return rows


def _validate_integrity(
    events: pd.DataFrame,
    state: dict,
    *,
    event_path: Path,
    raw_path: Path,
) -> None:
    if state.get("integrity_version") != HISTORY_INTEGRITY_VERSION:
        raise RuntimeError("历史公司行为覆盖状态缺少当前完整性版本")
    if state.get("classifier_version") != HISTORY_CLASSIFIER_VERSION:
        raise RuntimeError("历史公司行为事件分类器版本已过期，需从原始缓存重建")
    required = {
        "raw_documents",
        "matched_events",
        "raw_sha256",
        "event_sha256",
    }
    missing = required - set(state)
    if missing:
        raise RuntimeError(
            f"历史公司行为覆盖状态缺少完整性字段：{sorted(missing)}"
        )
    if not raw_path.exists():
        raise RuntimeError("历史公司行为原始公告缓存缺失")
    if int(state["matched_events"]) != len(events):
        raise RuntimeError("历史公司行为事件行数与覆盖状态不一致")
    if str(state["event_sha256"]) != _sha256(event_path):
        raise RuntimeError("历史公司行为事件文件哈希与覆盖状态不一致")
    if str(state["raw_sha256"]) != _sha256(raw_path):
        raise RuntimeError("历史公司行为原始文件哈希与覆盖状态不一致")


def load_history(path: Path = EVENT_HISTORY_PATH, *, require_complete: bool = False,
                 start: str | dt.date | pd.Timestamp | None = None,
                 through: str | dt.date | pd.Timestamp | None = None,
                 coverage_path: Path = HISTORY_COVERAGE_PATH,
                 raw_path: Path = RAW_HISTORY_PATH,
                 include_verified_cash: bool = True,
                 verified_cash_path: Path | None = None,
                 verified_cash_manifest_path: Path | None = None) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"缺少历史公司行为事件表：{path}")
    events = pd.read_csv(path, dtype=str).reindex(columns=EVENT_COLUMNS).fillna("")
    events["bond_code"] = events["bond_code"].astype(str).str.zfill(6)
    if require_complete:
        state = _read_state(Path(coverage_path))
        if (state.get("query_version") != HISTORY_QUERY_VERSION
                or state.get("complete") is not True):
            raise RuntimeError("历史公司行为公告尚未完整回补，拒绝启动事件回测")
        try:
            coverage_start = dt.date.fromisoformat(str(state["coverage_start"]))
            covered_through = dt.date.fromisoformat(str(state["covered_through"]))
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError("历史公司行为覆盖区间无效") from exc
        if coverage_start > covered_through:
            raise RuntimeError("历史公司行为覆盖区间倒置")
        if start is not None:
            target_start = pd.Timestamp(start).date()
            if coverage_start > target_start:
                raise RuntimeError(
                    f"历史公司行为从 {coverage_start} 才开始，未覆盖回测起点 {target_start}"
                )
        if through is not None:
            target = pd.Timestamp(through).date()
            if covered_through < target:
                raise RuntimeError(
                    f"历史公司行为只覆盖到 {covered_through}，未覆盖回测末日 {target}"
                )
        _validate_integrity(
            events,
            state,
            event_path=path,
            raw_path=Path(raw_path),
        )
    if include_verified_cash:
        use_default_sidecar = path.resolve() == EVENT_HISTORY_PATH.resolve()
        sidecar_path = (
            Path(verified_cash_path)
            if verified_cash_path is not None
            else VERIFIED_CASH_EVENT_PATH if use_default_sidecar else None
        )
        sidecar_manifest = (
            Path(verified_cash_manifest_path)
            if verified_cash_manifest_path is not None
            else VERIFIED_CASH_MANIFEST_PATH if use_default_sidecar else None
        )
        if sidecar_path is not None and sidecar_manifest is not None:
            verified = _load_verified_cash_events(
                base_events=events,
                base_path=path,
                event_path=sidecar_path,
                manifest_path=sidecar_manifest,
            )
            if not verified.empty:
                events = pd.concat([events, verified], ignore_index=True).reindex(
                    columns=EVENT_COLUMNS
                )
    return events


def load_verified_last_trade_dates(
    path: Path = REDEMPTION_GUARD_PATH,
) -> dict[str, pd.Timestamp]:
    """Load only official last-trading dates; unverified snapshot fields are ignored."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"缺少官方强赎核验快照：{path}")
    raw = pd.read_csv(path, dtype={"bond_code": str})
    required = {"bond_code", "last_trade_date", "verification_state"}
    missing = required - set(raw.columns)
    if missing:
        raise RuntimeError(f"强赎核验快照缺列：{sorted(missing)}")
    dates = pd.to_datetime(raw["last_trade_date"], errors="coerce")
    official = raw["verification_state"].astype(str).eq("OFFICIAL") & dates.notna()
    return {
        str(code).zfill(6): pd.Timestamp(day).normalize()
        for code, day in zip(raw.loc[official, "bond_code"], dates[official])
    }


def executable_actions(events: pd.DataFrame) -> pd.DataFrame:
    """Return strict formal exits; ambiguous or multi-bond documents stay audit-only."""
    if events.empty:
        return pd.DataFrame(columns=EVENT_COLUMNS)
    out = events.copy().reindex(columns=EVENT_COLUMNS).fillna("")
    out["bond_code"] = out["bond_code"].astype(str).str.zfill(6)
    out["known_at"] = pd.to_datetime(out["known_at"], errors="coerce")
    valid = (
        out["status"].eq("ACTIVE")
        & out["match_state"].eq("MATCHED")
        & out["action"].eq("EXIT_BLOCK_BUY")
        & out["event_type"].isin(FORMAL_EXIT_TYPES)
        & out["event_stage"].ne("RESULT")
        & out["bond_code"].str.fullmatch(r"\d{6}")
        & out["known_at"].notna()
    )
    out = out[valid].copy()
    if out.empty:
        return out
    # One official document cannot be executable for multiple bond identities.
    ids = out["announcement_id"].astype(str)
    conflicted_ids = set(
        out[ids.ne("")].groupby("announcement_id")["bond_code"].nunique()
        .loc[lambda s: s.gt(1)].index
    )
    out = out[~out["announcement_id"].isin(conflicted_ids)]
    # The first formal decision is the point-in-time exit signal; later reminders
    # are evidence updates, not new trades.
    out = out.sort_values(["known_at", "event_id"]).drop_duplicates(
        "bond_code", keep="first"
    )
    out["known_at"] = out["known_at"].dt.normalize()
    return out


def apply_permanent_blocks(eligible: pd.DataFrame,
                           actions: pd.DataFrame) -> pd.DataFrame:
    """Block formal redemption/maturity names from their public date onward."""
    out = eligible.copy()
    for _, event in executable_actions(actions).iterrows():
        code = str(event["bond_code"])
        if code in out.columns:
            out.loc[out.index >= pd.Timestamp(event["known_at"]), code] = False
    return out


def coverage_summary(events: pd.DataFrame | None = None,
                     coverage_path: Path = HISTORY_COVERAGE_PATH) -> dict:
    state = _read_state(Path(coverage_path))
    out = {
        "coverage_start": state.get("coverage_start"),
        "covered_through": state.get("covered_through"),
        "complete": state.get("complete") is True,
        "query_version": state.get("query_version"),
        "keywords": state.get("keywords", []),
    }
    if events is not None:
        strict = executable_actions(events)
        out.update({
            "event_rows": int(len(events)),
            "formal_exit_bonds": int(strict["bond_code"].nunique()) if len(strict) else 0,
            "review_rows": int(events["status"].ne("ACTIVE").sum()) if "status" in events else 0,
        })
    return out
