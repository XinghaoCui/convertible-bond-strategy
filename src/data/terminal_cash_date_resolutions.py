"""Build and load hash-bound resolutions for official terminal-date defects."""
from __future__ import annotations

from dataclasses import dataclass
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
import unicodedata
from urllib.parse import urlparse

import pandas as pd

from src.config import DATA_DIR
from src.data.extract_corporate_action_pdf import _download, text_from_pdf_bytes
from src.data.file_lock import exclusive_artifact_lock


PARSER_VERSION = "terminal_cash_date_resolution_v1"
SCHEMA_VERSION = "terminal_cash_date_resolutions_v1"
VERIFICATION_STATE = "VERIFIED_TERMINAL_PAYMENT_DATE_RESOLUTION"
RESOLUTION_PATH = DATA_DIR / "redemption" / "terminal_cash_date_resolutions.csv"
RESOLUTION_MANIFEST_PATH = (
    DATA_DIR / "redemption" / "terminal_cash_date_resolutions.json"
)
ALLOWED_PDF_HOSTS = frozenset({
    "static.cninfo.com.cn",
    "static.sse.com.cn",
    "disc.static.szse.cn",
})

RESOLUTION_COLUMNS = [
    "resolution_id",
    "bond_code",
    "resolution_field",
    "resolved_value",
    "accepted_event_id",
    "accepted_pdf_url",
    "accepted_pdf_sha256",
    "accepted_observed_value",
    "accepted_text_sha256",
    "conflicting_event_id",
    "conflicting_pdf_url",
    "conflicting_pdf_sha256",
    "conflicting_observed_value",
    "conflicting_text_sha256",
    "resolution_reason",
    "parser_version",
    "verification_state",
]


@dataclass(frozen=True)
class ResolutionSpec:
    resolution_id: str
    bond_code: str
    resolved_value: str
    accepted_event_id: str
    accepted_pdf_url: str
    accepted_pdf_sha256: str
    accepted_observed_value: str
    accepted_text_sha256: str
    accepted_required_fragments: tuple[str, ...]
    conflicting_event_id: str
    conflicting_pdf_url: str
    conflicting_pdf_sha256: str
    conflicting_observed_value: str
    conflicting_text_sha256: str
    conflicting_required_fragments: tuple[str, ...]
    resolution_reason: str


SPECS = (
    ResolutionSpec(
        resolution_id="TERMINAL_PAYMENT_DATE_INTERNAL_TYPO_113020_V1",
        bond_code="113020",
        resolved_value="2020-11-27",
        accepted_event_id=(
            "sse_1000000001123752:601233_20201126_1.pdf_113020"
        ),
        accepted_pdf_url=(
            "https://static.sse.com.cn/disclosure/listedinfo/announcement/c/"
            "2020-11-26/601233_20201126_1.pdf"
        ),
        accepted_pdf_sha256=(
            "f316ff8ce4cc5fa1704cf88be342b9e43bd5f239ff774dd5c02c1f9bdae9afe5"
        ),
        accepted_observed_value="2020-11-27",
        accepted_text_sha256=(
            "3a8b9b1c13850d1f8a7d3d3ac7a452c5da25c717c3d1b4987efedf9fbb083fa9"
        ),
        accepted_required_fragments=(
            "赎回登记日:2020年11月26日",
            "赎回价格:100.022元/张",
            "赎回款发放日:2020年11月27日",
            "委托中登上海分公司通过其资金清算系统",
        ),
        conflicting_event_id=(
            "sse_1000000001115476:601233_20201128_1.pdf_113020"
        ),
        conflicting_pdf_url=(
            "https://static.sse.com.cn/disclosure/listedinfo/announcement/c/"
            "2020-11-28/601233_20201128_1.pdf"
        ),
        conflicting_pdf_sha256=(
            "8a74beb13c14577dddb90cbd8392b366e888bb80e092ac03dc66b511950a6a55"
        ),
        conflicting_observed_value="2020-12-27",
        conflicting_text_sha256=(
            "05f505a76c9c3072d49bb31839a99b1609eaba781f952ee4c6b912ec3db63f9f"
        ),
        conflicting_required_fragments=(
            "赎回款发放日:2020年12月27日",
            "赎回款发放日:2020年11月27日",
            "根据中登上海分公司提供的数据",
            "赎回款发放日为2020年11月27日",
            "自2020年11月27日起",
        ),
        resolution_reason=(
            "The result notice summary prints 2020-12-27, but its detailed "
            "terms, CSDC-supplied settlement result and delisting statement "
            "all say 2020-11-27, matching the pre-payment implementation notice."
        ),
    ),
)


def _sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def _sha256_file(path: Path) -> str:
    return _sha256_bytes(Path(path).read_bytes())


def _normalise_text(value: str) -> str:
    return unicodedata.normalize("NFKC", value or "").replace("\u3000", " ")


def _compact(value: str) -> str:
    return re.sub(r"\s+", "", _normalise_text(value))


def _official_pdf_url(value: str) -> bool:
    parsed = urlparse(str(value).strip())
    return (
        parsed.scheme == "https"
        and (parsed.hostname or "").lower() in ALLOWED_PDF_HOSTS
        and parsed.path.lower().endswith(".pdf")
    )


def _validated_pdf(
    url: str,
    expected_pdf_sha256: str,
    expected_text_sha256: str,
    required_fragments: tuple[str, ...],
    *,
    downloader,
) -> tuple[str, str]:
    if not _official_pdf_url(url):
        raise RuntimeError("terminal date resolution source is not an official PDF")
    data = downloader(url)
    if b"%PDF-" not in data[:1024]:
        raise RuntimeError("terminal date resolution response is not a PDF")
    pdf_sha256 = _sha256_bytes(data)
    if pdf_sha256 != expected_pdf_sha256:
        raise RuntimeError("terminal date resolution PDF hash mismatch")
    compact = _compact(text_from_pdf_bytes(data))
    text_sha256 = _sha256_bytes(compact.encode("utf-8"))
    if text_sha256 != expected_text_sha256:
        raise RuntimeError("terminal date resolution text hash mismatch")
    missing = [fragment for fragment in required_fragments if _compact(fragment) not in compact]
    if missing:
        raise RuntimeError(
            "terminal date resolution evidence fragment missing: "
            + "|".join(missing)
        )
    return pdf_sha256, text_sha256


def build_resolution_frame(*, downloader=_download) -> pd.DataFrame:
    rows: list[dict[str, str]] = []
    for spec in SPECS:
        accepted_pdf, accepted_text = _validated_pdf(
            spec.accepted_pdf_url,
            spec.accepted_pdf_sha256,
            spec.accepted_text_sha256,
            spec.accepted_required_fragments,
            downloader=downloader,
        )
        conflicting_pdf, conflicting_text = _validated_pdf(
            spec.conflicting_pdf_url,
            spec.conflicting_pdf_sha256,
            spec.conflicting_text_sha256,
            spec.conflicting_required_fragments,
            downloader=downloader,
        )
        rows.append({
            "resolution_id": spec.resolution_id,
            "bond_code": spec.bond_code,
            "resolution_field": "payment_date",
            "resolved_value": spec.resolved_value,
            "accepted_event_id": spec.accepted_event_id,
            "accepted_pdf_url": spec.accepted_pdf_url,
            "accepted_pdf_sha256": accepted_pdf,
            "accepted_observed_value": spec.accepted_observed_value,
            "accepted_text_sha256": accepted_text,
            "conflicting_event_id": spec.conflicting_event_id,
            "conflicting_pdf_url": spec.conflicting_pdf_url,
            "conflicting_pdf_sha256": conflicting_pdf,
            "conflicting_observed_value": spec.conflicting_observed_value,
            "conflicting_text_sha256": conflicting_text,
            "resolution_reason": spec.resolution_reason,
            "parser_version": PARSER_VERSION,
            "verification_state": VERIFICATION_STATE,
        })
    return validate_resolution_frame(pd.DataFrame(rows, columns=RESOLUTION_COLUMNS))


def validate_resolution_frame(frame: pd.DataFrame) -> pd.DataFrame:
    missing = set(RESOLUTION_COLUMNS) - set(frame.columns)
    if missing:
        raise RuntimeError(
            f"terminal date resolution columns missing: {sorted(missing)}"
        )
    rows = frame.reindex(columns=RESOLUTION_COLUMNS).fillna("").astype(str)
    if rows["resolution_id"].duplicated().any() or rows["bond_code"].duplicated().any():
        raise RuntimeError("terminal date resolutions contain duplicate identities")
    if set(rows["bond_code"]) != {spec.bond_code for spec in SPECS}:
        raise RuntimeError("terminal date resolution frozen bond set changed")
    expected_by_code = {spec.bond_code: spec for spec in SPECS}
    for _, row in rows.iterrows():
        spec = expected_by_code[row["bond_code"]]
        expected = {
            "resolution_id": spec.resolution_id,
            "resolution_field": "payment_date",
            "resolved_value": spec.resolved_value,
            "accepted_event_id": spec.accepted_event_id,
            "accepted_pdf_url": spec.accepted_pdf_url,
            "accepted_pdf_sha256": spec.accepted_pdf_sha256,
            "accepted_observed_value": spec.accepted_observed_value,
            "accepted_text_sha256": spec.accepted_text_sha256,
            "conflicting_event_id": spec.conflicting_event_id,
            "conflicting_pdf_url": spec.conflicting_pdf_url,
            "conflicting_pdf_sha256": spec.conflicting_pdf_sha256,
            "conflicting_observed_value": spec.conflicting_observed_value,
            "conflicting_text_sha256": spec.conflicting_text_sha256,
            "resolution_reason": spec.resolution_reason,
            "parser_version": PARSER_VERSION,
            "verification_state": VERIFICATION_STATE,
        }
        changed = [key for key, value in expected.items() if row[key] != value]
        if changed:
            raise RuntimeError(
                f"terminal date resolution contract changed for {row['bond_code']}: {changed}"
            )
    return rows.sort_values("bond_code").reset_index(drop=True)


def _atomic_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8-sig", newline="", suffix=".csv",
        dir=path.parent, delete=False,
    ) as handle:
        temporary = Path(handle.name)
        frame.to_csv(handle, index=False)
    os.replace(temporary, path)


def _atomic_json(payload: dict[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", suffix=".json", dir=path.parent,
        delete=False,
    ) as handle:
        temporary = Path(handle.name)
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    os.replace(temporary, path)


def run(
    *,
    output_path: Path = RESOLUTION_PATH,
    manifest_path: Path = RESOLUTION_MANIFEST_PATH,
    downloader=_download,
    generated_at: str | None = None,
) -> dict[str, object]:
    output_path = Path(output_path)
    manifest_path = Path(manifest_path)
    with exclusive_artifact_lock(output_path):
        frame = build_resolution_frame(downloader=downloader)
        _atomic_csv(frame, output_path)
        payload: dict[str, object] = {
            "schema_version": SCHEMA_VERSION,
            "parser_version": PARSER_VERSION,
            "status": "PASSED",
            "generated_at": generated_at or dt.datetime.now().astimezone().isoformat(timespec="seconds"),
            "row_count": int(len(frame)),
            "bond_count": int(frame["bond_code"].nunique()),
            "output_path": str(output_path.resolve()),
            "output_sha256": _sha256_file(output_path),
            "resolution_ids": sorted(frame["resolution_id"].tolist()),
            "boundary": (
                "A resolution applies only when both official event identities, URLs, "
                "PDF hashes, parsed values and the frozen evidence text contract match."
            ),
        }
        _atomic_json(payload, manifest_path)
    return payload


def load_resolutions(
    path: Path = RESOLUTION_PATH,
    manifest_path: Path = RESOLUTION_MANIFEST_PATH,
    *,
    required: bool = False,
) -> pd.DataFrame:
    path = Path(path)
    manifest_path = Path(manifest_path)
    with exclusive_artifact_lock(path):
        if not path.exists() and not manifest_path.exists() and not required:
            return pd.DataFrame(columns=RESOLUTION_COLUMNS)
        if not path.exists() or not manifest_path.exists():
            raise RuntimeError("terminal date resolution artifacts are incomplete")
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, TypeError, ValueError) as exc:
            raise RuntimeError("terminal date resolution manifest is invalid") from exc
        if not isinstance(manifest, dict):
            raise RuntimeError("terminal date resolution manifest is invalid")
        if (
            manifest.get("schema_version") != SCHEMA_VERSION
            or manifest.get("parser_version") != PARSER_VERSION
            or manifest.get("status") != "PASSED"
        ):
            raise RuntimeError("terminal date resolution manifest contract is stale")
        if manifest.get("output_sha256") != _sha256_file(path):
            raise RuntimeError("terminal date resolution output hash mismatch")
        frame = validate_resolution_frame(
            pd.read_csv(path, dtype=str, keep_default_na=False)
        )
        if int(manifest.get("row_count", -1)) != len(frame):
            raise RuntimeError("terminal date resolution row count mismatch")
        if int(manifest.get("bond_count", -1)) != frame["bond_code"].nunique():
            raise RuntimeError("terminal date resolution bond count mismatch")
        resolution_ids = manifest.get("resolution_ids")
        if not isinstance(resolution_ids, list) or not all(
            isinstance(value, str) for value in resolution_ids
        ):
            raise RuntimeError("terminal date resolution identity set is invalid")
        if sorted(resolution_ids) != sorted(frame["resolution_id"]):
            raise RuntimeError("terminal date resolution identity set mismatch")
    return frame


def main() -> int:
    payload = run()
    print(json.dumps(payload, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
