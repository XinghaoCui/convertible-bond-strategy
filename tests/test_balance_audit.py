from __future__ import annotations

import unittest

import pandas as pd

from src.data.build_balance_history import (
    audit_observation_integrity,
    reconcile_cninfo_with_szse,
    select_research_eligible_observations,
)
from src.data.fetch_balance_history import OBSERVATION_COLUMNS, PARSE_VERSION


def _observation(
    *,
    source: str,
    announcement_id: str,
    code: str,
    effective_date: str,
    public_at: str,
    balance: float,
    title: str = "季度转股情况公告",
    revision_version: str = "ORIGINAL",
) -> dict:
    row = {column: "" for column in OBSERVATION_COLUMNS}
    row.update({
        "source": source,
        "source_announcement_id": announcement_id,
        "bond_code": code,
        "effective_date": effective_date,
        "first_public_at": public_at,
        "outstanding_balance_yuan": balance,
        "parse_status": "PARSED",
        "parse_version": PARSE_VERSION,
        "pdf_sha256": "a" * 64,
        "announcement_title": title,
        "revision_version": revision_version,
    })
    return row


class BalanceIntegrityAuditTest(unittest.TestCase):
    def test_rejects_noncanonical_pdf_hash_and_stale_parser_version(self):
        row = _observation(
            source="CNINFO",
            announcement_id="bad-provenance",
            code="123001",
            effective_date="2024-03-31",
            public_at="2024-04-02",
            balance=500_000_000,
        )
        row["pdf_sha256"] = "x"
        row["parse_version"] = "stale_parser"

        audit = audit_observation_integrity(
            pd.DataFrame([row]),
            pd.DataFrame([{"bond_code": "123001", "issue_size": 10.0}]),
        )

        self.assertFalse(audit["gate_pass"])
        self.assertEqual(audit["invalid_pdf_hash_rows"], 1)
        self.assertEqual(audit["invalid_parse_version_rows"], 1)

    def test_parsed_row_with_missing_core_values_fails_integrity(self):
        row = _observation(
            source="CNINFO",
            announcement_id="broken",
            code="123001",
            effective_date="",
            public_at="",
            balance=float("nan"),
        )
        row["revision_version"] = ""
        row["pdf_sha256"] = ""
        row["parse_version"] = ""
        audit = audit_observation_integrity(
            pd.DataFrame([row]),
            pd.DataFrame([{"bond_code": "123001", "issue_size": 10.0}]),
        )

        self.assertFalse(audit["gate_pass"])
        self.assertEqual(audit["invalid_effective_date_rows"], 1)
        self.assertEqual(audit["invalid_publication_time_rows"], 1)
        self.assertEqual(audit["nonfinite_balance_rows"], 1)
        self.assertEqual(audit["blank_revision_rows"], 1)
        self.assertEqual(audit["blank_pdf_hash_rows"], 1)
        self.assertEqual(audit["blank_parse_version_rows"], 1)

    def test_flags_material_increase_and_unexplained_long_lag(self):
        observations = pd.DataFrame([
            _observation(
                source="CNINFO",
                announcement_id="a",
                code="123001",
                effective_date="2024-03-31",
                public_at="2024-04-02",
                balance=500_000_000,
            ),
            _observation(
                source="CNINFO",
                announcement_id="b",
                code="123001",
                effective_date="2024-06-30",
                public_at="2024-09-01",
                balance=510_000_000,
            ),
        ])
        universe = pd.DataFrame([{
            "bond_code": "123001",
            "issue_size": 10.0,
        }])

        audit = audit_observation_integrity(observations, universe)

        self.assertEqual(audit["material_balance_increase_rows"], 1)
        self.assertEqual(
            audit["unexplained_publication_lag_over_30d_rows"],
            1,
        )
        self.assertFalse(audit["gate_pass"])

    def test_explicit_quarter_title_explains_late_publication(self):
        observations = pd.DataFrame([
            _observation(
                source="CNINFO",
                announcement_id="late",
                code="123001",
                effective_date="2024-06-30",
                public_at="2024-08-15",
                balance=500_000_000,
                title="关于2024年第二季度可转债转股情况的公告",
            ),
        ])
        universe = pd.DataFrame([{
            "bond_code": "123001",
            "issue_size": 10.0,
        }])

        audit = audit_observation_integrity(observations, universe)

        self.assertEqual(
            audit["unexplained_publication_lag_over_30d_rows"],
            0,
        )

    def test_keeps_latest_explicit_revision_and_excludes_stale_typo(self):
        observations = pd.DataFrame([
            _observation(
                source="CNINFO",
                announcement_id="old",
                code="123001",
                effective_date="2024-03-31",
                public_at="2024-04-02",
                balance=500_000_000,
            ),
            _observation(
                source="CNINFO",
                announcement_id="new",
                code="123001",
                effective_date="2024-03-31",
                public_at="2024-04-03",
                balance=510_000_000,
                title="2024年第一季度转股情况更正公告",
                revision_version="CORRECTED",
            ),
            _observation(
                source="CNINFO",
                announcement_id="stale",
                code="123001",
                effective_date="2023-03-31",
                public_at="2025-04-02",
                balance=490_000_000,
                title="可转债转股结果暨股份变动公告",
            ),
            _observation(
                source="CNINFO",
                announcement_id="q2",
                code="123001",
                effective_date="2024-06-30",
                public_at="2024-07-02",
                balance=509_000_000,
            ),
        ])
        universe = pd.DataFrame([{
            "bond_code": "123001",
            "issue_size": 10.0,
        }])

        clean, excluded, summary = (
            select_research_eligible_observations(
                observations,
                universe,
            )
        )

        self.assertEqual(set(clean["source_announcement_id"]), {"new", "q2"})
        reasons = excluded.set_index(
            "source_announcement_id"
        )["research_exclusion_reason"].to_dict()
        self.assertEqual(
            reasons["old"],
            "SUPERSEDED_BY_EXPLICIT_REVISION",
        )
        self.assertEqual(
            reasons["stale"],
            "UNEXPLAINED_PUBLICATION_LAG_OVER_30D",
        )
        self.assertEqual(summary["explicit_revision_rows_kept"], 1)

    def test_unresolved_same_date_conflict_is_fully_excluded(self):
        observations = pd.DataFrame([
            _observation(
                source="CNINFO",
                announcement_id="a",
                code="123001",
                effective_date="2024-03-31",
                public_at="2024-04-02",
                balance=500_000_000,
            ),
            _observation(
                source="CNINFO",
                announcement_id="b",
                code="123001",
                effective_date="2024-03-31",
                public_at="2024-04-03",
                balance=501_000_000,
            ),
        ])
        universe = pd.DataFrame([{
            "bond_code": "123001",
            "issue_size": 10.0,
        }])

        clean, excluded, _ = select_research_eligible_observations(
            observations,
            universe,
        )

        self.assertTrue(clean.empty)
        self.assertEqual(
            set(excluded["research_exclusion_reason"]),
            {"UNRESOLVED_SAME_DATE_CONFLICT"},
        )


class BalanceSourceReconciliationTest(unittest.TestCase):
    def test_reconciles_balance_decrease_to_conversion_increment(self):
        cninfo = pd.DataFrame([
            _observation(
                source="CNINFO",
                announcement_id="a",
                code="123001",
                effective_date="2023-12-31",
                public_at="2024-01-02",
                balance=500_000_000,
            ),
            _observation(
                source="CNINFO",
                announcement_id="b",
                code="123001",
                effective_date="2024-03-31",
                public_at="2024-04-02",
                balance=499_900_000,
            ),
        ])
        szse = pd.DataFrame([
            {
                "bond_code": "123001",
                "conversion_date": "2023-12-29",
                "cumulative_converted_face_yuan": 1_000_000,
            },
            {
                "bond_code": "123001",
                "conversion_date": "2024-03-29",
                "cumulative_converted_face_yuan": 1_100_000,
            },
        ])

        result = reconcile_cninfo_with_szse(
            cninfo,
            szse,
            minimum_intervals=1,
        )

        self.assertEqual(result["comparable_intervals"], 1)
        self.assertEqual(result["exact_match_intervals"], 1)
        self.assertEqual(result["directional_violation_intervals"], 0)
        self.assertEqual(result["directional_consistency_rate"], 1.0)
        self.assertTrue(result["gate_pass"])

    def test_allows_other_reductions_but_flags_impossible_direction(self):
        cninfo = pd.DataFrame([
            _observation(
                source="CNINFO",
                announcement_id="a",
                code="123001",
                effective_date="2023-12-31",
                public_at="2024-01-02",
                balance=500_000_000,
            ),
            _observation(
                source="CNINFO",
                announcement_id="b",
                code="123001",
                effective_date="2024-03-31",
                public_at="2024-04-02",
                balance=490_000_000,
            ),
            _observation(
                source="CNINFO",
                announcement_id="c",
                code="123001",
                effective_date="2024-06-30",
                public_at="2024-07-02",
                balance=489_950_000,
            ),
        ])
        szse = pd.DataFrame([
            {
                "bond_code": "123001",
                "conversion_date": "2023-12-29",
                "cumulative_converted_face_yuan": 1_000_000,
            },
            {
                "bond_code": "123001",
                "conversion_date": "2024-03-29",
                "cumulative_converted_face_yuan": 1_100_000,
            },
            {
                "bond_code": "123001",
                "conversion_date": "2024-06-28",
                "cumulative_converted_face_yuan": 1_200_000,
            },
        ])

        result = reconcile_cninfo_with_szse(
            cninfo,
            szse,
            minimum_intervals=1,
        )

        self.assertEqual(result["other_reduction_intervals"], 1)
        self.assertEqual(result["directional_violation_intervals"], 1)
        self.assertFalse(result["gate_pass"])


if __name__ == "__main__":
    unittest.main()
