from __future__ import annotations

import datetime as dt
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src.data.fetch_terminal_gap_official import (
    FORBIDDEN_OUTPUT_COLUMNS,
    OUTPUT_COLUMNS,
    QUERY_VERSION,
    _fetch_in_parallel,
    _read_manifest,
    _resolve_window,
    _select_bond_codes,
    _szse_query_universe,
    run,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _raw(
    source: str,
    security_code: str,
    bond_name: str,
    *,
    request_count: int = 1,
    announcement_id: str | None = None,
) -> pd.DataFrame:
    source_id = announcement_id or f"{source}-1"
    frame = pd.DataFrame([{
        "代码": security_code,
        "简称": bond_name,
        "公告标题": f"关于实施{bond_name}赎回暨摘牌的公告",
        "公告时间": "2024-01-12",
        "公告链接": f"https://example.test/{source_id}.pdf",
        "source": source,
        "source_announcement_id": source_id,
    }])
    frame.attrs["request_count"] = request_count
    return frame


class TerminalGapOfficialTest(unittest.TestCase):
    @staticmethod
    def _write_inputs(root: Path, *, both_markets: bool = True) -> tuple[Path, Path]:
        manifest_rows = [{
            "bond_code": "110001",
            "last_price_date": "2024-01-10",
            "gap_class": "NO_OFFICIAL_EVENT_MATCH",
            "priority": "1",
        }]
        universe_rows = [{
            "bond_code": "110001",
            "bond_name": "沪债",
            "stock_code": "600001",
            "stock_name": "沪公司",
        }]
        if both_markets:
            manifest_rows.extend([
                {
                    "bond_code": "123001",
                    "last_price_date": "2024-01-11",
                    "gap_class": "IDENTITY_REVIEW_REQUIRED",
                    "priority": "1",
                },
                {
                    "bond_code": "110002",
                    "last_price_date": "2024-01-09",
                    "gap_class": "FORMAL_EXIT_BODY_CASH_REQUIRED",
                    "priority": "2",
                },
            ])
            universe_rows.extend([
                {
                    "bond_code": "123001",
                    "bond_name": "深债",
                    "stock_code": "300001",
                    "stock_name": "深公司",
                },
                {
                    "bond_code": "110002",
                    "bond_name": "排除债",
                    "stock_code": "600002",
                    "stock_name": "排除公司",
                },
            ])
        manifest = root / "terminal_evidence_gap_manifest.csv"
        universe = root / "cb_universe_latest.csv"
        pd.DataFrame(manifest_rows).to_csv(manifest, index=False)
        pd.DataFrame(universe_rows).to_csv(universe, index=False)
        return manifest, universe

    @staticmethod
    def _outputs(root: Path) -> tuple[Path, Path]:
        return root / "review.csv", root / "review.json"

    def test_default_window_reaches_today_for_long_running_recovery(self) -> None:
        targets = pd.DataFrame({
            "last_price_date": ["2020-01-02", "2024-01-10"],
        })

        start, end = _resolve_window(targets, None, None)

        self.assertEqual(start, dt.date(2019, 1, 1))
        self.assertEqual(end, dt.date.today())

    def test_non_identical_duplicate_manifest_rows_fail_closed(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "manifest.csv"
            pd.DataFrame([
                {
                    "bond_code": "110001",
                    "last_price_date": "2019-01-01",
                    "gap_class": "NO_OFFICIAL_EVENT_MATCH",
                },
                {
                    "bond_code": "110001",
                    "last_price_date": "2024-01-01",
                    "gap_class": "NO_OFFICIAL_EVENT_MATCH",
                },
            ]).to_csv(path, index=False)

            with self.assertRaisesRegex(
                ValueError,
                "non-identical duplicates",
            ):
                _read_manifest(path, ("NO_OFFICIAL_EVENT_MATCH",))

    def test_explicit_bond_batch_is_exact_and_fail_closed(self) -> None:
        manifest = pd.DataFrame({
            "bond_code": ["110001", "123001"],
            "gap_class": ["FORMAL_EXIT_BODY_CASH_REQUIRED"] * 2,
        })

        selected = _select_bond_codes(manifest, ["123001"])
        self.assertEqual(selected["bond_code"].tolist(), ["123001"])
        with self.assertRaisesRegex(RuntimeError, "absent"):
            _select_bond_codes(manifest, ["128999"])

    def test_parallel_fetch_covers_every_chunk_and_sums_requests(self) -> None:
        calls: list[tuple[dt.date, dt.date]] = []

        def fetcher(start, end, _targets):
            calls.append((start, end))
            frame = pd.DataFrame({"chunk_start": [start.isoformat()]})
            frame.attrs["request_count"] = 2
            return frame

        result = _fetch_in_parallel(
            fetcher,
            dt.date(2024, 1, 1),
            dt.date(2024, 6, 30),
            pd.DataFrame({"bond_code": ["110001"]}),
            max_workers=2,
        )

        self.assertEqual(len(calls), 3)
        self.assertEqual(result.attrs["request_count"], 6)
        self.assertEqual(
            result["chunk_start"].tolist(),
            ["2024-01-01", "2024-03-31", "2024-06-29"],
        )

    def test_default_scope_source_coverage_and_review_only_output(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest, universe = self._write_inputs(root)
            output_csv, output_json = self._outputs(root)
            received: dict[str, list[str]] = {}

            def sse_fetcher(start, end, targets):
                self.assertEqual(start, dt.date(2024, 1, 1))
                self.assertEqual(end, dt.date(2024, 2, 1))
                received["SSE"] = targets["bond_code"].tolist()
                return _raw("SSE", "110001", "沪债", request_count=2)

            def szse_fetcher(_start, _end, targets):
                received["SZSE"] = targets["bond_code"].tolist()
                self.assertEqual(targets["stock_code"].tolist(), ["300001"])
                return _raw("SZSE", "300001", "深债", request_count=3)

            result = run(
                manifest,
                universe,
                output_csv,
                output_json,
                start_date="2024-01-01",
                end_date="2024-02-01",
                fetched_at="2026-07-31T10:00:00",
                source_fetchers={"SSE": sse_fetcher, "SZSE": szse_fetcher},
            )
            checkpoint = json.loads(output_json.read_text(encoding="utf-8"))
            persisted = pd.read_csv(
                output_csv,
                dtype=str,
                keep_default_na=False,
                encoding="utf-8-sig",
            )
            persisted_sha256 = _sha256(output_csv)

        self.assertEqual(received, {"SSE": ["110001"], "SZSE": ["123001"]})
        self.assertEqual(set(result["target_bond_code"]), {"110001", "123001"})
        self.assertNotIn("110002", set(result["target_bond_code"]))
        self.assertEqual(list(persisted.columns), OUTPUT_COLUMNS)
        self.assertFalse(set(persisted.columns) & FORBIDDEN_OUTPUT_COLUMNS)
        self.assertTrue(
            persisted["review_status"].eq("REVIEW_ONLY_NOT_EXECUTABLE").all()
        )
        self.assertTrue(
            persisted["review_relevance"].eq("TERMINAL_CANDIDATE").all()
        )
        self.assertTrue(checkpoint["complete"])
        self.assertEqual(checkpoint["query_version"], QUERY_VERSION)
        self.assertEqual(checkpoint["target_bond_count"], 2)
        self.assertEqual(checkpoint["request_count"], 5)
        self.assertEqual(checkpoint["raw_row_count"], 2)
        self.assertEqual(checkpoint["normalised_row_count"], 2)
        self.assertEqual(checkpoint["row_count"], 2)
        self.assertEqual(checkpoint["output_csv_sha256"], persisted_sha256)
        self.assertEqual(
            checkpoint["source_coverage"]["SSE"]["request_count"],
            2,
        )
        self.assertEqual(
            checkpoint["source_coverage"]["SZSE"]["target_issuer_count"],
            1,
        )
        self.assertTrue(
            persisted["record_sha256"].str.fullmatch(r"[0-9a-f]{64}").all()
        )
        self.assertTrue(
            persisted["source_response_sha256"].str.fullmatch(r"[0-9a-f]{64}").all()
        )

    def test_legacy_szse_target_is_adapted_only_for_issuer_query(self) -> None:
        targets = pd.DataFrame([{
            "bond_code": "125001",
            "stock_code": "000001",
            "bond_name": "旧深债",
            "stock_name": "旧深公司",
        }])
        query = _szse_query_universe(targets)

        self.assertEqual(query.iloc[0]["target_bond_code"], "125001")
        self.assertEqual(query.iloc[0]["bond_code"], "123001")
        self.assertEqual(query.iloc[0]["stock_code"], "000001")
        self.assertEqual(targets.iloc[0]["bond_code"], "125001")

    def test_successful_source_checkpoint_is_resumed_after_other_source_fails(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest, universe = self._write_inputs(root)
            output_csv, output_json = self._outputs(root)
            calls = {"SSE": 0, "SZSE": 0}

            def first_sse(*_args):
                calls["SSE"] += 1
                return _raw("SSE", "110001", "沪债", request_count=2)

            def failing_szse(*_args):
                calls["SZSE"] += 1
                raise RuntimeError("SZSE unavailable")

            with self.assertRaisesRegex(RuntimeError, "SZSE unavailable"):
                run(
                    manifest,
                    universe,
                    output_csv,
                    output_json,
                    start_date="2024-01-01",
                    end_date="2024-02-01",
                    fetched_at="2026-07-31T10:00:00",
                    source_fetchers={
                        "SSE": first_sse,
                        "SZSE": failing_szse,
                    },
                )

            partial = json.loads(output_json.read_text(encoding="utf-8"))
            self.assertFalse(partial["complete"])
            self.assertEqual(
                partial["source_coverage"]["SSE"]["status"],
                "COMPLETE",
            )
            self.assertEqual(
                partial["source_coverage"]["SZSE"]["status"],
                "PENDING",
            )
            self.assertEqual(len(pd.read_csv(output_csv)), 1)

            def should_not_repeat_sse(*_args):
                self.fail("completed SSE source was fetched again")

            def second_szse(*_args):
                calls["SZSE"] += 1
                return _raw("SZSE", "300001", "深债", request_count=4)

            result = run(
                manifest,
                universe,
                output_csv,
                output_json,
                start_date="2024-01-01",
                end_date="2024-02-01",
                fetched_at="2026-07-31T11:00:00",
                source_fetchers={
                    "SSE": should_not_repeat_sse,
                    "SZSE": second_szse,
                },
            )
            complete = json.loads(output_json.read_text(encoding="utf-8"))
            completed_sha256 = _sha256(output_csv)

        self.assertEqual(calls, {"SSE": 1, "SZSE": 2})
        self.assertEqual(len(result), 2)
        self.assertTrue(result.attrs["resumed"])
        self.assertTrue(complete["complete"])
        self.assertEqual(complete["request_count"], 6)
        self.assertEqual(complete["output_csv_sha256"], completed_sha256)

    def test_empty_response_fails_closed_without_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest, universe = self._write_inputs(root, both_markets=False)
            output_csv, output_json = self._outputs(root)

            def empty_fetcher(*_args):
                frame = pd.DataFrame(columns=[
                    "代码",
                    "公告标题",
                    "公告时间",
                    "公告链接",
                    "source",
                    "source_announcement_id",
                ])
                frame.attrs["request_count"] = 1
                return frame

            with self.assertRaisesRegex(RuntimeError, "empty response"):
                run(
                    manifest,
                    universe,
                    output_csv,
                    output_json,
                    start_date="2024-01-01",
                    end_date="2024-02-01",
                    source_fetchers={"SSE": empty_fetcher},
                )
            self.assertFalse(output_csv.exists())
            self.assertFalse(output_json.exists())

    def test_structural_anomaly_fails_closed_without_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest, universe = self._write_inputs(root, both_markets=False)
            output_csv, output_json = self._outputs(root)

            def malformed_fetcher(*_args):
                frame = pd.DataFrame([{
                    "代码": "110001",
                    "公告标题": "关于实施沪债赎回暨摘牌的公告",
                    "公告链接": "https://example.test/bad.pdf",
                    "source": "SSE",
                    "source_announcement_id": "bad-1",
                }])
                frame.attrs["request_count"] = 1
                return frame

            with self.assertRaisesRegex(RuntimeError, "missing the date field"):
                run(
                    manifest,
                    universe,
                    output_csv,
                    output_json,
                    start_date="2024-01-01",
                    end_date="2024-02-01",
                    source_fetchers={"SSE": malformed_fetcher},
                )
            self.assertFalse(output_csv.exists())
            self.assertFalse(output_json.exists())

    def test_tampered_csv_is_rejected_before_any_refetch(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest, universe = self._write_inputs(root, both_markets=False)
            output_csv, output_json = self._outputs(root)
            calls = 0

            def fetcher(*_args):
                nonlocal calls
                calls += 1
                return _raw("SSE", "110001", "沪债")

            run(
                manifest,
                universe,
                output_csv,
                output_json,
                start_date="2024-01-01",
                end_date="2024-02-01",
                source_fetchers={"SSE": fetcher},
            )
            output_csv.write_bytes(output_csv.read_bytes() + b"\n")

            with self.assertRaisesRegex(RuntimeError, "SHA256"):
                run(
                    manifest,
                    universe,
                    output_csv,
                    output_json,
                    start_date="2024-01-01",
                    end_date="2024-02-01",
                    source_fetchers={"SSE": fetcher},
                )
            self.assertEqual(calls, 1)

    def test_changed_manifest_invalidates_checkpoint(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest, universe = self._write_inputs(root, both_markets=False)
            output_csv, output_json = self._outputs(root)
            fetcher = lambda *_: _raw("SSE", "110001", "沪债")

            run(
                manifest,
                universe,
                output_csv,
                output_json,
                start_date="2024-01-01",
                end_date="2024-02-01",
                source_fetchers={"SSE": fetcher},
            )
            changed = pd.read_csv(manifest, dtype=str)
            changed.loc[0, "last_price_date"] = "2024-01-09"
            changed.to_csv(manifest, index=False)

            with self.assertRaisesRegex(RuntimeError, "fingerprint mismatch"):
                run(
                    manifest,
                    universe,
                    output_csv,
                    output_json,
                    start_date="2024-01-01",
                    end_date="2024-02-01",
                    source_fetchers={"SSE": fetcher},
                )

    def test_unrelated_manifest_audit_column_does_not_refetch(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest, universe = self._write_inputs(root, both_markets=False)
            output_csv, output_json = self._outputs(root)
            calls = 0

            def fetcher(*_args):
                nonlocal calls
                calls += 1
                return _raw("SSE", "110001", "沪债")

            first = run(
                manifest,
                universe,
                output_csv,
                output_json,
                start_date="2024-01-01",
                end_date="2024-02-01",
                source_fetchers={"SSE": fetcher},
            )
            changed = pd.read_csv(manifest, dtype=str)
            changed["pdf_review_count"] = "2"
            changed.to_csv(manifest, index=False)
            second = run(
                manifest,
                universe,
                output_csv,
                output_json,
                start_date="2024-01-01",
                end_date="2024-02-01",
                source_fetchers={"SSE": fetcher},
            )

            self.assertEqual(calls, 1)
            pd.testing.assert_frame_equal(first, second)

    def test_gap_class_upgrade_with_same_target_does_not_refetch(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest, universe = self._write_inputs(root, both_markets=False)
            output_csv, output_json = self._outputs(root)
            calls = 0

            def fetcher(*_args):
                nonlocal calls
                calls += 1
                return _raw("SSE", "110001", "沪债")

            first = run(
                manifest,
                universe,
                output_csv,
                output_json,
                start_date="2024-01-01",
                end_date="2024-02-01",
                source_fetchers={"SSE": fetcher},
            )
            changed = pd.read_csv(manifest, dtype=str)
            changed.loc[0, "gap_class"] = "IDENTITY_REVIEW_REQUIRED"
            changed.to_csv(manifest, index=False)
            second = run(
                manifest,
                universe,
                output_csv,
                output_json,
                start_date="2024-01-01",
                end_date="2024-02-01",
                source_fetchers={"SSE": fetcher},
            )

            self.assertEqual(calls, 1)
            pd.testing.assert_frame_equal(first, second)

    def test_atomic_csv_failure_preserves_previous_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest, universe = self._write_inputs(root, both_markets=False)
            output_csv, output_json = self._outputs(root)

            run(
                manifest,
                universe,
                output_csv,
                output_json,
                start_date="2024-01-01",
                end_date="2024-02-01",
                source_fetchers={
                    "SSE": lambda *_: _raw(
                        "SSE",
                        "110001",
                        "沪债",
                        announcement_id="old",
                    ),
                },
            )
            old_csv = output_csv.read_bytes()
            old_json = output_json.read_bytes()

            with patch.object(Path, "replace", side_effect=OSError("replace failed")):
                with self.assertRaisesRegex(OSError, "replace failed"):
                    run(
                        manifest,
                        universe,
                        output_csv,
                        output_json,
                        start_date="2024-01-01",
                        end_date="2024-02-01",
                        force=True,
                        source_fetchers={
                            "SSE": lambda *_: _raw(
                                "SSE",
                                "110001",
                                "沪债",
                                announcement_id="new",
                            ),
                        },
                    )

            self.assertEqual(output_csv.read_bytes(), old_csv)
            self.assertEqual(output_json.read_bytes(), old_json)
            self.assertFalse(output_csv.with_suffix(".csv.tmp").exists())
            self.assertFalse(output_json.with_suffix(".json.tmp").exists())


if __name__ == "__main__":
    unittest.main()
