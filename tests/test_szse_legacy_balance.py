from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd

from src.data.fetch_szse_legacy_balance import (
    AVAILABILITY_RULE,
    MANIFEST_COLUMNS,
    _canonical_payload,
    _payload_rows,
    _request_date,
    _verified_snapshot,
    build_normalized,
    fetch_history,
    normalize_payload,
)


def _payload(rows: list[dict]) -> list[dict]:
    return [{
        "metadata": {
            "catalogid": "1277_detail",
            "recordcount": len(rows),
        },
        "data": rows,
    }]


def _row(**overrides) -> dict:
    row = {
        "kzdm": "123002",
        "kzjc": "国祯转债",
        "ssrq": "2017-12-25",
        "fxl": "5,970,000",
        "kzsl": "2,521,489",
        "kzbl": "42.24",
        "kzqsrq": "2018-05-30",
        "kzzzrq": "2023-11-24",
        "kzzqdm": "300388",
        "kzjg": "8.24",
        "jgsxrq": "2022-12-29",
    }
    row.update(overrides)
    return row


def _write_benchmark(root: Path, dates: list[str]) -> Path:
    path = root / "benchmark.csv"
    pd.DataFrame({"date": dates}).to_csv(path, index=False)
    return path


def _manifest_record(
    raw_dir: Path,
    *,
    query_date: str,
    payload: object,
    status: str = "OK",
    error: str = "",
    sha256: str | None = None,
    row_count: int | None = None,
) -> tuple[dict, Path]:
    digest = hashlib.sha256(_canonical_payload(payload)).hexdigest()
    path = raw_dir / f"{query_date}_{digest[:12]}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps({
            "source": "SZSE",
            "source_version": "szse_legacy_1277_detail_v1",
            "query_date": query_date,
            "fetched_at": "2026-07-29T09:00:00+08:00",
            "response": payload,
        }, ensure_ascii=False),
        encoding="utf-8",
    )
    record = {column: "" for column in MANIFEST_COLUMNS}
    record.update({
        "query_date": query_date,
        "fetched_at": "2026-07-29T09:00:00+08:00",
        "row_count": str(
            len(payload[0]["data"])
            if row_count is None else row_count
        ),
        "sha256": digest if sha256 is None else sha256,
        "raw_path": str(path),
        "status": status,
        "error": error,
    })
    return record, path


def _failed_record(query_date: str, error: str) -> dict:
    record = {column: "" for column in MANIFEST_COLUMNS}
    record.update({
        "query_date": query_date,
        "fetched_at": "2026-07-29T09:00:00+08:00",
        "status": "FAILED",
        "error": error,
    })
    return record


def _build_paths(root: Path) -> dict[str, Path]:
    return {
        "normalized_path": root / "normalized.csv",
        "exclusions_path": root / "exclusions.csv",
        "audit_path": root / "audit.json",
    }


class SzseLegacyPayloadTest(unittest.TestCase):
    def test_normalizes_units_and_point_in_time_dates(self):
        clean, excluded = normalize_payload(
            _payload([_row()]),
            query_date="2022-12-30",
            previous_trading_date="2022-12-29",
            next_trading_date="2023-01-03",
            source_sha256="abc",
        )

        self.assertTrue(excluded.empty)
        row = clean.iloc[0]
        self.assertEqual(row["bond_code"], "123002")
        self.assertEqual(float(row["issue_size_yuan"]), 597_000_000)
        self.assertEqual(
            float(row["outstanding_balance_yuan"]),
            252_148_900,
        )
        self.assertEqual(row["balance_effective_through"], "2022-12-29")
        self.assertEqual(row["available_date"], "2023-01-03")
        self.assertEqual(row["availability_rule"], AVAILABILITY_RULE)

    def test_duplicate_prefers_row_with_valid_stock_code(self):
        clean, excluded = normalize_payload(
            _payload([
                _row(kzzqdm="", kzsl="1,000"),
                _row(kzzqdm="300388", kzsl="2,000"),
            ]),
            query_date="2022-12-30",
            previous_trading_date="2022-12-29",
            next_trading_date="2023-01-03",
            source_sha256="abc",
        )

        self.assertEqual(len(clean), 1)
        self.assertEqual(float(clean.iloc[0]["outstanding_face_100"]), 2_000)
        self.assertEqual(
            excluded.iloc[0]["exclusion_reason"],
            "DUPLICATE_NON_STOCK_RECORD",
        )

    def test_unresolved_duplicate_is_fully_excluded(self):
        clean, excluded = normalize_payload(
            _payload([
                _row(kzzqdm="300388", kzsl="1,000"),
                _row(kzzqdm="300999", kzsl="2,000"),
            ]),
            query_date="2022-12-30",
            previous_trading_date="2022-12-29",
            next_trading_date="2023-01-03",
            source_sha256="abc",
        )

        self.assertTrue(clean.empty)
        self.assertEqual(
            set(excluded["exclusion_reason"]),
            {"UNRESOLVED_DUPLICATE"},
        )

    def test_metadata_count_mismatch_fails_closed(self):
        payload = _payload([_row()])
        payload[0]["metadata"]["recordcount"] = 2

        with self.assertRaisesRegex(ValueError, "recordcount"):
            _payload_rows(payload)

    def test_empty_payload_shapes_fail_closed(self):
        cases = [
            [],
            [{}],
            [{"data": None}],
            [{"data": []}],
        ]
        for payload in cases:
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(ValueError, "empty|data"):
                    _payload_rows(payload)


class SzseLegacyFetchAuditTest(unittest.TestCase):
    def test_http_empty_response_is_retried_then_rejected(self):
        response = Mock()
        response.raise_for_status.return_value = None
        response.json.return_value = []

        with (
            patch("requests.get", return_value=response) as request,
            patch(
                "src.data.fetch_szse_legacy_balance.time.sleep"
            ),
        ):
            with self.assertRaisesRegex(ValueError, "payload is empty"):
                _request_date("2022-12-29", sleep_sec=0)

        self.assertEqual(request.call_count, 4)

    def test_fetch_never_records_mocked_empty_payload_as_ok(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            benchmark = _write_benchmark(root, ["2022-12-29"])
            manifest_path = root / "manifest.csv"

            with patch(
                "src.data.fetch_szse_legacy_balance._request_date",
                return_value=[],
            ):
                manifest = fetch_history(
                    start="2022-12-29",
                    end="2022-12-29",
                    workers=1,
                    sleep_sec=0,
                    raw_dir=root / "raw",
                    manifest_path=manifest_path,
                    benchmark_path=benchmark,
                )

            self.assertEqual(manifest.iloc[0]["status"], "FAILED")
            self.assertIn("payload is empty", manifest.iloc[0]["error"])

    def test_resume_revalidates_file_json_and_content_hash(self):
        payload = _payload([_row()])
        digest = hashlib.sha256(_canonical_payload(payload)).hexdigest()
        cases = ("missing_file", "invalid_json", "hash_mismatch")

        for case in cases:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as temp:
                root = Path(temp)
                raw_dir = root / "raw"
                raw_dir.mkdir()
                benchmark = _write_benchmark(root, ["2022-12-29"])
                manifest_path = root / "manifest.csv"
                record, raw_path = _manifest_record(
                    raw_dir,
                    query_date="2022-12-29",
                    payload=payload,
                    sha256=(
                        "0" * 64 if case == "hash_mismatch" else digest
                    ),
                )
                if case == "missing_file":
                    raw_path.unlink()
                elif case == "invalid_json":
                    raw_path.write_text("{", encoding="utf-8")
                pd.DataFrame(
                    [record],
                    columns=MANIFEST_COLUMNS,
                ).to_csv(manifest_path, index=False)

                with patch(
                    "src.data.fetch_szse_legacy_balance._request_date",
                    return_value=payload,
                ) as request:
                    manifest = fetch_history(
                        start="2022-12-29",
                        end="2022-12-29",
                        workers=1,
                        sleep_sec=0,
                        raw_dir=raw_dir,
                        manifest_path=manifest_path,
                        benchmark_path=benchmark,
                    )

                self.assertEqual(request.call_count, 1)
                final = manifest.iloc[0]
                self.assertEqual(final["status"], "OK")
                self.assertIn(
                    "RECOVERED_INVALID_CACHE",
                    final["error"],
                )
                _verified_snapshot(final.to_dict())
                if case == "invalid_json":
                    self.assertEqual(
                        raw_path.read_text(encoding="utf-8"),
                        "{",
                    )
                    self.assertNotEqual(
                        Path(final["raw_path"]),
                        raw_path,
                    )

    def test_valid_resume_snapshot_is_not_refetched(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            raw_dir = root / "raw"
            benchmark = _write_benchmark(root, ["2022-12-29"])
            manifest_path = root / "manifest.csv"
            record, _ = _manifest_record(
                raw_dir,
                query_date="2022-12-29",
                payload=_payload([_row()]),
            )
            pd.DataFrame(
                [record],
                columns=MANIFEST_COLUMNS,
            ).to_csv(manifest_path, index=False)

            with patch(
                "src.data.fetch_szse_legacy_balance._request_date",
                side_effect=AssertionError("valid cache was refetched"),
            ):
                manifest = fetch_history(
                    start="2022-12-29",
                    end="2022-12-29",
                    workers=1,
                    sleep_sec=0,
                    raw_dir=raw_dir,
                    manifest_path=manifest_path,
                    benchmark_path=benchmark,
                )

            self.assertEqual(manifest.iloc[0]["status"], "OK")


class SzseLegacyBuildGateTest(unittest.TestCase):
    def _build(
        self,
        root: Path,
        records: list[dict],
        benchmark_dates: list[str],
        *,
        expected_start: str,
        expected_end: str,
    ) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
        manifest_path = root / "manifest.csv"
        pd.DataFrame(
            records,
            columns=MANIFEST_COLUMNS,
        ).to_csv(manifest_path, index=False)
        benchmark_path = _write_benchmark(root, benchmark_dates)
        return build_normalized(
            manifest_path=manifest_path,
            benchmark_path=benchmark_path,
            expected_start=expected_start,
            expected_end=expected_end,
            **_build_paths(root),
        )

    def test_failed_endpoints_remain_in_fixed_coverage_denominator(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            middle, _ = _manifest_record(
                root / "raw",
                query_date="2022-12-29",
                payload=_payload([_row()]),
            )
            _, _, audit = self._build(
                root,
                [
                    _failed_record("2022-12-28", "HTTP 500"),
                    middle,
                    _failed_record("2022-12-30", "HTTP 500"),
                ],
                [
                    "2022-12-27",
                    "2022-12-28",
                    "2022-12-29",
                    "2022-12-30",
                    "2023-01-03",
                ],
                expected_start="2022-12-28",
                expected_end="2022-12-30",
            )

            self.assertEqual(audit["expected_snapshot_count"], 3)
            self.assertEqual(audit["snapshot_count"], 1)
            self.assertEqual(audit["missing_snapshot_count"], 2)
            self.assertAlmostEqual(
                audit["snapshot_coverage_ratio"],
                1 / 3,
            )
            self.assertFalse(audit["gate_pass"])
            self.assertEqual(
                set(audit["missing_snapshot_dates"]),
                {"2022-12-28", "2022-12-30"},
            )

    def test_truncated_calendar_cannot_shrink_coverage_denominator(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            record, _ = _manifest_record(
                root / "raw",
                query_date="2022-12-29",
                payload=_payload([_row()]),
            )
            manifest_path = root / "manifest.csv"
            pd.DataFrame(
                [record],
                columns=MANIFEST_COLUMNS,
            ).to_csv(manifest_path, index=False)
            benchmark_path = _write_benchmark(root, ["2022-12-29"])

            with self.assertRaisesRegex(
                RuntimeError,
                "does not cover the full requested range",
            ):
                build_normalized(
                    manifest_path=manifest_path,
                    benchmark_path=benchmark_path,
                    expected_start="2022-12-28",
                    expected_end="2022-12-29",
                    **_build_paths(root),
                )

    def test_missing_calendar_context_is_not_silently_covered(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            record, _ = _manifest_record(
                root / "raw",
                query_date="2022-12-29",
                payload=_payload([_row()]),
            )
            normalized, _, audit = self._build(
                root,
                [record],
                ["2022-12-29"],
                expected_start="2022-12-29",
                expected_end="2022-12-29",
            )

            self.assertTrue(normalized.empty)
            self.assertEqual(audit["snapshot_count"], 0)
            self.assertFalse(audit["gate_pass"])
            self.assertIn(
                "MISSING_PREVIOUS_OR_NEXT_TRADING_DAY_CONTEXT",
                audit["snapshot_failures"][0]["reason"],
            )

    def test_snapshot_with_no_usable_rows_is_not_covered(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            record, _ = _manifest_record(
                root / "raw",
                query_date="2022-12-29",
                payload=_payload([_row(kzdm="")]),
            )
            normalized, exclusions, audit = self._build(
                root,
                [record],
                ["2022-12-28", "2022-12-29", "2022-12-30"],
                expected_start="2022-12-29",
                expected_end="2022-12-29",
            )

            self.assertTrue(normalized.empty)
            self.assertEqual(len(exclusions), 1)
            self.assertEqual(audit["snapshot_count"], 0)
            self.assertFalse(audit["gate_pass"])
            self.assertEqual(
                audit["snapshot_failures"][0]["reason"],
                "NO_USABLE_NORMALIZED_ROWS",
            )

    def test_manifest_ok_empty_archive_is_not_covered(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            raw_dir = root / "raw"
            raw_dir.mkdir()
            query_date = "2022-12-29"
            payload: list = []
            digest = hashlib.sha256(
                _canonical_payload(payload)
            ).hexdigest()
            raw_path = raw_dir / f"{query_date}_{digest[:12]}.json"
            raw_path.write_text(
                json.dumps({
                    "query_date": query_date,
                    "response": payload,
                }),
                encoding="utf-8",
            )
            record = {column: "" for column in MANIFEST_COLUMNS}
            record.update({
                "query_date": query_date,
                "row_count": "0",
                "sha256": digest,
                "raw_path": str(raw_path),
                "status": "OK",
            })
            normalized, _, audit = self._build(
                root,
                [record],
                ["2022-12-28", "2022-12-29", "2022-12-30"],
                expected_start=query_date,
                expected_end=query_date,
            )

            self.assertTrue(normalized.empty)
            self.assertEqual(audit["snapshot_count"], 0)
            self.assertFalse(audit["gate_pass"])
            self.assertIn(
                "CACHE_VALIDATION_FAILED",
                audit["snapshot_failures"][0]["reason"],
            )

    def test_missing_balance_ratio_fails_data_gate(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            record, _ = _manifest_record(
                root / "raw",
                query_date="2022-12-29",
                payload=_payload([_row(kzbl="")]),
            )
            normalized, _, audit = self._build(
                root,
                [record],
                ["2022-12-28", "2022-12-29", "2022-12-30"],
                expected_start="2022-12-29",
                expected_end="2022-12-29",
            )

            self.assertEqual(len(normalized), 1)
            self.assertEqual(audit["snapshot_count"], 1)
            self.assertEqual(
                audit["missing_outstanding_ratio_rows"],
                1,
            )
            self.assertFalse(
                audit["checks"]["no_missing_outstanding_ratio"]
            )
            self.assertFalse(audit["gate_pass"])


if __name__ == "__main__":
    unittest.main()
