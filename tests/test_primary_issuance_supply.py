from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.data.audit_primary_issuance_supply import (
    GAP_COLUMNS,
    _normalise_amount,
    audit_primary_issuance_supply,
)


def _identity() -> pd.DataFrame:
    return pd.DataFrame([
        {
            "exchange": "SSE", "bond_code": "110001", "bond_name": "甲转债",
            "announcement_id": "a1", "announcement_date": "2020-01-02",
            "official_url": "https://static.sse.com.cn/a1.pdf", "pdf_sha256": "a" * 64,
            "parsed_list_date": "2020-01-06", "verification_state": "VERIFIED_LISTING_IDENTITY",
        },
        {
            "exchange": "SZSE", "bond_code": "123002", "bond_name": "乙转债",
            "announcement_id": "a2", "announcement_date": "2023-01-03",
            "official_url": "https://disc.static.szse.cn/a2.pdf", "pdf_sha256": "b" * 64,
            "parsed_list_date": "2023-01-05", "verification_state": "VERIFIED_LISTING_IDENTITY",
        },
        {
            "exchange": "SSE", "bond_code": "113003", "bond_name": "丙转债",
            "announcement_id": "a3", "announcement_date": "2025-01-02",
            "official_url": "https://static.sse.com.cn/a3.pdf", "pdf_sha256": "c" * 64,
            "parsed_list_date": "2025-01-06", "verification_state": "VERIFIED_LISTING_IDENTITY",
        },
    ])


def _write_pair(directory: Path, frame: pd.DataFrame) -> tuple[Path, Path]:
    csv_path = directory / "identity.csv"
    manifest_path = directory / "identity.json"
    frame.to_csv(csv_path, index=False)
    code_set = "\n".join(sorted(frame["bond_code"].astype(str)))
    manifest = {
        "status": "PASSED", "source_family": "SSE_SZSE_OFFICIAL",
        "parser_version": "official_cb_listing_identity_v2", "exclusive_run_lock": True,
        "strict_pagination_and_count_checks": True, "complete_through": "2026-08-05",
        "failed_window_count": 0, "malformed_announcement_count": 0,
        "parse_failure_count": 0, "listing_date_conflict_count": 0,
        "missing_official_codes": [], "official_codes_missing_target": [],
        "unresolved_duplicate_identity_codes": [], "unresolved_listing_date_resolution_codes": [],
        "verified_row_count": len(frame), "target_identity_count": len(frame),
        "official_identity_count": len(frame),
        "identity_set_sha256": hashlib.sha256(code_set.encode("ascii")).hexdigest(),
        "csv_sha256": hashlib.sha256(csv_path.read_bytes()).hexdigest(),
    }
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    return csv_path, manifest_path


def _evidence(frame: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame([
        {
            "bond_code": row.bond_code, "announcement_id": row.announcement_id,
            "official_url": row.official_url, "pdf_sha256": row.pdf_sha256,
            "reported_amount": "10", "reported_unit": "HUNDRED_MILLION_CNY",
            "known_at": row.announcement_date,
        }
        for row in frame.itertuples()
    ])


class PrimaryIssuanceSupplyAuditTest(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.identity = _identity()
        self.identity_path, self.manifest_path = _write_pair(self.root, self.identity)

    def tearDown(self) -> None:
        self.temp.cleanup()

    def _audit(self, evidence: pd.DataFrame | None = None) -> dict:
        return audit_primary_issuance_supply(
            identity_path=self.identity_path,
            identity_manifest_path=self.manifest_path,
            issuance_evidence=evidence,
        )

    def test_missing_dedicated_issue_size_table_blocks_every_bond(self) -> None:
        result = self._audit()
        self.assertFalse(result["data_gate_pass"])
        self.assertEqual(result["data_status"], "BLOCKED_DATA_GATE")
        self.assertEqual(result["gap_count"], 3)
        self.assertEqual(set(result["gaps"].columns), set(GAP_COLUMNS))
        self.assertEqual(result["gap_reason_counts"], {"MISSING_OFFICIAL_ISSUE_SIZE_SOURCE": 3})
        self.assertTrue(result["checks"]["returns_not_read"])

    def test_exact_official_identity_unit_normalisation_and_stage_coverage(self) -> None:
        result = self._audit(_evidence(self.identity))
        self.assertFalse(result["data_gate_pass"])
        self.assertTrue(result["checks"]["issuance_evidence_complete"])
        self.assertFalse(result["checks"]["live_universe_membership_complete"])
        self.assertEqual(result["issue_size_evidence_count"], 3)
        amounts = result["accepted_issuance_evidence"]["initial_issue_amount_cny"].tolist()
        self.assertEqual(amounts, [1_000_000_000.0] * 3)
        self.assertTrue(all(stage["gate_pass"] for stage in result["phase_coverage"].values()))

    def test_hash_manifest_and_unresolved_conflict_fail_closed(self) -> None:
        payload = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        payload["listing_date_conflict_count"] = 1
        self.manifest_path.write_text(json.dumps(payload), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "listing_date_conflict_count"):
            self._audit(_evidence(self.identity))

    def test_late_known_at_does_not_enter_supply_sample(self) -> None:
        evidence = _evidence(self.identity)
        evidence.loc[0, "known_at"] = "2020-01-07"
        result = self._audit(evidence)
        self.assertFalse(result["data_gate_pass"])
        self.assertEqual(result["gaps"].iloc[0]["gap_reason"], "ISSUE_SIZE_KNOWN_AFTER_LISTING")

    def test_conflicting_duplicate_evidence_blocks_instead_of_overwrite(self) -> None:
        evidence = _evidence(self.identity)
        duplicate = evidence.iloc[[0]].copy()
        duplicate.loc[:, "reported_amount"] = "11"
        result = self._audit(pd.concat([evidence, duplicate], ignore_index=True))
        first = result["gaps"].loc[result["gaps"]["bond_code"].eq("110001")].iloc[0]
        self.assertEqual(first["gap_reason"], "CONFLICTING_ISSUANCE_EVIDENCE")

    def test_other_official_document_is_not_silently_joined(self) -> None:
        evidence = _evidence(self.identity)
        evidence.loc[0, "pdf_sha256"] = "f" * 64
        result = self._audit(evidence)
        first = result["gaps"].loc[result["gaps"]["bond_code"].eq("110001")].iloc[0]
        self.assertEqual(first["gap_reason"], "ISSUE_SIZE_SOURCE_IDENTITY_CONFLICT")

    def test_invalid_unit_blocks_without_guessing(self) -> None:
        evidence = _evidence(self.identity)
        evidence.loc[1, "reported_unit"] = "MILLION_USD"
        result = self._audit(evidence)
        self.assertIn("INVALID_ISSUE_SIZE_REPORTED_AMOUNT_UNIT_IS_UNSUPPORTED", set(result["gaps"]["gap_reason"]))

    def test_evidence_for_code_outside_official_identity_fails_closed(self) -> None:
        evidence = _evidence(self.identity)
        extra = evidence.iloc[[0]].copy()
        extra.loc[:, "bond_code"] = "118999"
        with self.assertRaisesRegex(ValueError, "outside official identity"):
            self._audit(pd.concat([evidence, extra], ignore_index=True))

    def test_implausibly_small_amount_is_blocked(self) -> None:
        evidence = _evidence(self.identity)
        evidence.loc[0, "reported_amount"] = "1"
        evidence.loc[0, "reported_unit"] = "CNY"
        result = self._audit(evidence)
        gap = result["gaps"].loc[
            result["gaps"]["bond_code"].eq("110001")
        ].iloc[0]
        self.assertIn("OUTSIDE_PLAUSIBLE_BOUNDS", gap["gap_reason"])

    def test_amount_normalisation_accepts_only_declared_units(self) -> None:
        self.assertEqual(
            _normalise_amount("1.25", "HUNDRED_MILLION_CNY"),
            125_000_000.0,
        )
        self.assertEqual(
            _normalise_amount("250", "TEN_THOUSAND_CNY"),
            2_500_000.0,
        )
        with self.assertRaisesRegex(ValueError, "unit"):
            _normalise_amount("1", "million")

    def test_real_identity_evidence_context_is_not_used_as_issue_size_source(self) -> None:
        root = Path(__file__).resolve().parents[1]
        identity = root / "data" / "reference" / "official_cb_listing_identity_history.csv"
        manifest = root / "data" / "reference" / "official_cb_listing_identity_history.json"
        if not identity.exists() or not manifest.exists():
            self.skipTest("desktop official identity reference data is unavailable")
        result = audit_primary_issuance_supply(
            identity_path=identity,
            identity_manifest_path=manifest,
        )
        self.assertFalse(result["data_gate_pass"])
        self.assertEqual(result["gap_count"], 979)
        self.assertEqual(result["gap_reason_counts"], {"MISSING_OFFICIAL_ISSUE_SIZE_SOURCE": 979})


if __name__ == "__main__":
    unittest.main()
