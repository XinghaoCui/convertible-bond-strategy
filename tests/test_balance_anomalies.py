from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.data.audit_balance_anomalies import (
    _download_one,
    audit_retry_promotion,
    build_factor_input_with_quarantine,
    classify_intervals,
    detect_compensating_conflicts,
    extract_action_principal_amount,
    extract_document_evidence,
    validate_retry_record,
)
from src.data.fetch_szse_legacy_balance import _canonical_payload


def _interval(
    *,
    interval_id: str = "123001|2024-03-31|2024-06-30",
    code: str = "123001",
    previous_date: str = "2024-03-31",
    current_date: str = "2024-06-30",
    residual: float = 1_000.0,
    previous_announcement: str = "old",
    announcement: str = "new",
) -> dict:
    return {
        "interval_id": interval_id,
        "bond_code": code,
        "previous_effective_date": previous_date,
        "effective_date": current_date,
        "previous_balance_yuan": 10_000_000.0,
        "outstanding_balance_yuan": 9_999_000.0,
        "cninfo_balance_decrease_yuan": 1_000.0,
        "szse_converted_face_yuan": 0.0,
        "residual_other_reduction_yuan": residual,
        "absolute_residual_yuan": abs(residual),
        "previous_source_announcement_id": previous_announcement,
        "source_announcement_id": announcement,
        "previous_first_public_at": "2024-04-02T00:00:00",
        "first_public_at": "2024-07-02T00:00:00",
        "next_first_public_at": "2024-10-08T00:00:00",
        "announcement_title": "季度转股公告",
        "source_excerpt": "",
        "pdf_url": "",
        "pdf_sha256": "",
        "compensating_pair_id": "",
        "compensating_pair_role": "",
        "quarantined_observation_id": "",
        "quarantined_observation_effective_date": "",
        "quarantined_observation_first_public_at": "",
        "replacement_first_public_at": "",
    }


class BalanceAnomalyClassificationTest(unittest.TestCase):
    @staticmethod
    def _action_evidence(
        interval_id: str,
        announcement_id: str,
        amount_yuan: float,
    ) -> dict:
        return {
            "evidence_id": (
                f"{interval_id}|ACTION_PDF|{announcement_id}|PUTBACK"
            ),
            "interval_id": interval_id,
            "bond_code": "123001",
            "event_category": "PUTBACK",
            "evidence_source": "ACTION_PDF",
            "evidence_level": "QUANTIFIED_EVENT_AMOUNT",
            "amount_match": False,
            "evidence_amount_yuan": amount_yuan,
            "matched_unit": "张",
            "source_announcement_id": announcement_id,
            "evidence_date": "2024-06-20",
            "evidence_title": "回售结果公告",
            "source_url": "",
            "local_path": "",
            "source_sha256": "abc",
            "fetch_status": "LOCAL",
            "fetch_error": "",
            "evidence_excerpt": "回售有效申报数量",
        }

    def test_quantified_putback_is_explained(self):
        interval = pd.DataFrame([_interval(residual=12_300.0)])
        evidence = extract_document_evidence(
            interval_id=interval.iloc[0]["interval_id"],
            bond_code="123001",
            residual_yuan=12_300.0,
            text="本期因回售减少123张可转债。",
            evidence_source="BALANCE_PDF",
            source_announcement_id="new",
            evidence_date="2024-07-02",
            evidence_title="季度转股公告",
            source_url="",
            local_path="",
            source_sha256="abc",
        )

        result = classify_intervals(interval, evidence)

        self.assertEqual(
            result.iloc[0]["classification"],
            "EXPLAINED_PUTBACK_AMOUNT_MATCH",
        )
        self.assertFalse(bool(result.iloc[0]["quarantine"]))

    def test_multiple_putback_results_are_aggregated(self):
        interval = pd.DataFrame([_interval(residual=23_000.0)])
        first = extract_action_principal_amount(
            "本次回售有效申报数量：75张。",
            "PUTBACK",
        )
        second = extract_action_principal_amount(
            "本次回售有效申报数量为155张。",
            "PUTBACK",
        )
        evidence = pd.DataFrame([
            self._action_evidence(
                interval.iloc[0]["interval_id"],
                "event-1",
                first,
            ),
            self._action_evidence(
                interval.iloc[0]["interval_id"],
                "event-2",
                second,
            ),
        ])

        result = classify_intervals(interval, evidence)

        self.assertEqual(first, 7_500.0)
        self.assertEqual(second, 15_500.0)
        self.assertEqual(
            result.iloc[0]["classification"],
            "EXPLAINED_PUTBACK_AMOUNT_MATCH",
        )
        self.assertIn(
            "AGGREGATED_AMOUNT_MATCH",
            result.iloc[0]["evidence_levels"],
        )
        self.assertFalse(bool(result.iloc[0]["quarantine"]))

    def test_partial_putback_aggregate_remains_quarantined(self):
        interval = pd.DataFrame([_interval(residual=23_100.0)])
        evidence = pd.DataFrame([
            self._action_evidence(
                interval.iloc[0]["interval_id"],
                "event-1",
                7_500.0,
            ),
            self._action_evidence(
                interval.iloc[0]["interval_id"],
                "event-2",
                15_000.0,
            ),
        ])

        result = classify_intervals(interval, evidence)

        self.assertTrue(
            result.iloc[0]["classification"].startswith(
                "EVENT_EVIDENCE_UNQUANTIFIED"
            )
        )
        self.assertTrue(bool(result.iloc[0]["quarantine"]))

    def test_title_only_event_is_quarantined(self):
        interval = pd.DataFrame([_interval(residual=12_300.0)])
        evidence = pd.DataFrame([{
            "evidence_id": "e",
            "interval_id": interval.iloc[0]["interval_id"],
            "bond_code": "123001",
            "event_category": "PUTBACK",
            "evidence_source": "ACTION_TITLE",
            "evidence_level": "TITLE_MATCHED_RESULT_OR_IMPLEMENTATION",
            "amount_match": False,
            "evidence_amount_yuan": pd.NA,
            "matched_unit": "",
            "source_announcement_id": "event",
            "evidence_date": "2024-06-20",
            "evidence_title": "回售结果公告",
            "source_url": "",
            "local_path": "",
            "source_sha256": "",
            "fetch_status": "NOT_FETCHED",
            "fetch_error": "",
            "evidence_excerpt": "回售结果公告",
        }])

        result = classify_intervals(interval, evidence)

        self.assertTrue(
            result.iloc[0]["classification"].startswith(
                "EVENT_EVIDENCE_UNQUANTIFIED"
            )
        )
        self.assertTrue(bool(result.iloc[0]["quarantine"]))

    def test_unexplained_reduction_is_quarantined(self):
        interval = pd.DataFrame([_interval(residual=12_300.0)])

        result = classify_intervals(
            interval,
            pd.DataFrame(),
        )

        self.assertEqual(
            result.iloc[0]["classification"],
            "UNEXPLAINED_OTHER_REDUCTION",
        )
        self.assertTrue(bool(result.iloc[0]["quarantine"]))

    def test_numeric_tolerance_is_not_quarantined(self):
        interval = pd.DataFrame([_interval(residual=100.0)])

        result = classify_intervals(
            interval,
            pd.DataFrame(),
        )

        self.assertEqual(
            result.iloc[0]["classification"],
            "NUMERIC_TOLERANCE",
        )
        self.assertFalse(bool(result.iloc[0]["quarantine"]))

    def test_reduction_cancellation_phrase_matches_exact_bond_count(self):
        interval = pd.DataFrame([_interval(residual=1_000.0)])
        evidence = extract_document_evidence(
            interval_id=interval.iloc[0]["interval_id"],
            bond_code="123001",
            residual_yuan=1_000.0,
            text="本季度因减资提前清偿，注销文科转债10张。",
            evidence_source="BALANCE_PDF",
            source_announcement_id="new",
            evidence_date="2025-01-03",
            evidence_title="季度转股公告",
            source_url="",
            local_path="",
            source_sha256="abc",
        )

        result = classify_intervals(interval, evidence)

        self.assertEqual(
            result.iloc[0]["classification"],
            "EXPLAINED_CANCELLATION_AMOUNT_MATCH",
        )
        self.assertFalse(bool(result.iloc[0]["quarantine"]))

    def test_directional_conflict_is_always_quarantined(self):
        interval = pd.DataFrame([_interval(residual=-1_000.0)])

        result = classify_intervals(
            interval,
            pd.DataFrame(),
        )

        self.assertEqual(
            result.iloc[0]["classification"],
            "DIRECTIONAL_CONFLICT",
        )
        self.assertTrue(bool(result.iloc[0]["quarantine"]))

    def test_compensating_pair_identifies_shared_bad_observation(self):
        positive = _interval(
            interval_id="128044|2023-06-30|2023-09-28",
            code="128044",
            previous_date="2023-06-30",
            current_date="2023-09-28",
            residual=601_900.0,
            previous_announcement="q2",
            announcement="bad_q3",
        )
        negative = _interval(
            interval_id="128044|2023-09-28|2023-12-29",
            code="128044",
            previous_date="2023-09-28",
            current_date="2023-12-29",
            residual=-601_900.0,
            previous_announcement="bad_q3",
            announcement="q4",
        )
        negative["previous_first_public_at"] = (
            positive["first_public_at"]
        )
        negative["first_public_at"] = "2024-01-04T00:00:00"

        paired = detect_compensating_conflicts(
            pd.DataFrame([positive, negative])
        )
        result = classify_intervals(paired, pd.DataFrame())

        self.assertEqual(
            set(result["quarantined_observation_id"]),
            {"bad_q3"},
        )
        self.assertEqual(
            result.loc[
                result["residual_other_reduction_yuan"].lt(0),
                "classification",
            ].iloc[0],
            "DIRECTIONAL_CONFLICT_COMPENSATING_ANNOUNCEMENT_ERROR",
        )
        self.assertTrue(result["quarantine"].all())


class MissingDateRetryValidationTest(unittest.TestCase):
    def test_empty_ok_response_fails_closed(self):
        payload = [{
            "metadata": {
                "catalogid": "1277_detail",
                "recordcount": 0,
            },
            "data": [],
        }]
        digest = hashlib.sha256(_canonical_payload(payload)).hexdigest()
        record = {
            "status": "OK",
            "error": "",
            "row_count": 0,
            "sha256": digest,
            "raw_path": "raw.json",
        }
        envelope = {
            "query_date": "2019-10-28",
            "response": payload,
        }

        result = validate_retry_record(
            record,
            envelope,
            expected_date="2019-10-28",
        )

        self.assertEqual(result["validation_status"], "FAILED")
        self.assertIn("empty", result["validation_error"].lower())
        self.assertFalse(result["usable_for_merge"])

    def test_network_failure_is_preserved_verbatim(self):
        record = {
            "status": "FAILED",
            "error": "ProxyError: original network failure",
            "row_count": "",
            "sha256": "",
            "raw_path": "",
        }

        result = validate_retry_record(
            record,
            None,
            expected_date="2022-12-16",
        )

        self.assertEqual(
            result["fetch_error"],
            "ProxyError: original network failure",
        )
        self.assertEqual(
            result["validation_error"],
            "ProxyError: original network failure",
        )

    def test_valid_nonempty_response_passes_hash_and_count(self):
        payload = [{
            "metadata": {
                "catalogid": "1277_detail",
                "recordcount": 1,
            },
            "data": [{"kzdm": "123001"}],
        }]
        digest = hashlib.sha256(_canonical_payload(payload)).hexdigest()
        record = {
            "status": "OK",
            "error": "",
            "row_count": 1,
            "sha256": digest,
            "raw_path": "raw.json",
        }
        envelope = {
            "query_date": "2019-10-28",
            "response": payload,
        }

        result = validate_retry_record(
            record,
            envelope,
            expected_date="2019-10-28",
        )

        self.assertEqual(result["validation_status"], "VALIDATED")
        self.assertEqual(result["validated_row_count"], 1)
        self.assertTrue(result["usable_for_merge"])

    def test_validated_retry_must_match_canonical_hash(self):
        query_date = "2019-10-28"
        payload = [{
            "metadata": {
                "catalogid": "1277_detail",
                "recordcount": 1,
            },
            "data": [{"kzdm": "123001"}],
        }]
        digest = hashlib.sha256(_canonical_payload(payload)).hexdigest()
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            raw = root / "raw.json"
            raw.write_text(json.dumps({
                "query_date": query_date,
                "response": payload,
            }), encoding="utf-8")
            manifest = root / "manifest.csv"
            pd.DataFrame([{
                "query_date": query_date,
                "fetched_at": "2026-08-03T00:00:00+08:00",
                "row_count": 1,
                "sha256": digest,
                "raw_path": str(raw),
                "status": "OK",
                "error": "",
            }]).to_csv(manifest, index=False)
            retry_status = pd.DataFrame([{
                "query_date": query_date,
                "usable_for_merge": True,
                "validated_sha256": digest,
            }])

            result = audit_retry_promotion(
                retry_status,
                manifest_path=manifest,
                dates=[query_date],
            )

        self.assertEqual(result.iloc[0]["promotion_status"], "VERIFIED")
        self.assertTrue(bool(result.iloc[0]["promoted"]))


class FactorInputQuarantineTest(unittest.TestCase):
    @staticmethod
    def _observations() -> pd.DataFrame:
        return pd.DataFrame([
            {
                "bond_code": "123001",
                "source_announcement_id": "a1",
                "effective_date": "2024-06-30",
                "revision_version": "1",
                "outstanding_balance_yuan": 100_000_000,
            },
            {
                "bond_code": "123001",
                "source_announcement_id": "a2",
                "effective_date": "2024-09-30",
                "revision_version": "1",
                "outstanding_balance_yuan": 90_000_000,
            },
        ])

    def test_quarantine_is_attached_without_deleting_event(self):
        quarantine = pd.DataFrame([{
            "bond_code": "123001",
            "source_announcement_id": "a2",
            "effective_date": "2024-09-30",
            "exclude_from_factor": True,
            "quarantine_reason": "UNEXPLAINED_REDUCTION",
            "related_interval_ids": "interval-1",
        }])

        result, mask, summary = build_factor_input_with_quarantine(
            self._observations(),
            quarantine,
        )

        self.assertEqual(len(result), 2)
        self.assertEqual(len(mask), 1)
        selected = result.loc[result["source_announcement_id"].eq("a2")]
        self.assertTrue(bool(selected.iloc[0]["quarantined"]))
        self.assertEqual(
            selected.iloc[0]["quarantine_reason"],
            "UNEXPLAINED_REDUCTION",
        )
        self.assertTrue(summary["gate_pass"])

    def test_unmatched_quarantine_fails_closed(self):
        quarantine = pd.DataFrame([{
            "bond_code": "123001",
            "source_announcement_id": "typo",
            "effective_date": "2024-09-30",
            "exclude_from_factor": True,
            "quarantine_reason": "UNEXPLAINED_REDUCTION",
            "related_interval_ids": "interval-1",
        }])

        with self.assertRaisesRegex(ValueError, "do not uniquely match"):
            build_factor_input_with_quarantine(
                self._observations(),
                quarantine,
            )


class CachedActionEvidenceTest(unittest.TestCase):
    def test_cache_only_mode_never_fetches_missing_pdf(self):
        with tempfile.TemporaryDirectory() as temp:
            result = _download_one(
                url="https://example.invalid/evidence.pdf",
                path=Path(temp) / "missing.pdf",
                timeout_sec=0.01,
                retries=0,
                allow_network=False,
            )

        self.assertEqual(result["status"], "NOT_FETCHED")


if __name__ == "__main__":
    unittest.main()
