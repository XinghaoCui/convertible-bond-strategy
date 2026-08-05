from __future__ import annotations

import unittest

import pandas as pd

from src.data.audit_balance_signal_availability import (
    audit_weekly_balance_availability,
)


def _event(
    code: str,
    balance: float,
    effective_date: str,
    public_at: str,
    announcement_id: str,
    *,
    quarantined: bool = False,
) -> dict:
    return {
        "bond_code": code,
        "outstanding_balance_yuan": balance,
        "effective_date": effective_date,
        "first_public_at": public_at,
        "source_announcement_id": announcement_id,
        "revision_version": "1",
        "time_precision": "DATETIME",
        "quarantined": quarantined,
        "quarantine_reason": "TEST_QUARANTINE" if quarantined else "",
    }


class BalanceSignalAvailabilityAuditTest(unittest.TestCase):
    def test_missing_whole_bond_history_stays_in_denominator(self):
        calendar = pd.bdate_range("2021-01-04", periods=70)
        score = pd.DataFrame(
            1.0, index=calendar, columns=["123001", "123002"]
        )
        eligibility = pd.DataFrame(
            True, index=calendar, columns=score.columns
        )
        events = pd.DataFrame([
            _event(
                "123001", 100, "2020-12-31", "2021-01-01 18:00:00", "A"
            )
        ])

        audit = audit_weekly_balance_availability(
            events,
            score,
            eligibility_wide=eligibility,
            minimum_coverage=0.40,
        )

        phase = audit["phases"]["development_2018_2022"]
        self.assertGreater(phase["eligible_samples"], 0)
        self.assertAlmostEqual(phase["factor_usable_coverage"], 0.5)
        self.assertEqual(
            audit["exclusion_reason_counts"]["NO_BALANCE_HISTORY"],
            phase["eligible_samples"] // 2,
        )

    def test_missing_t_minus_20_and_quarantine_reduce_usable_coverage(self):
        calendar = pd.bdate_range("2023-01-02", periods=70)
        score = pd.DataFrame(
            1.0, index=calendar, columns=["123001", "123002"]
        )
        eligibility = pd.DataFrame(
            True, index=calendar, columns=score.columns
        )
        late_public = calendar[35].strftime("%Y-%m-%d") + " 18:00:00"
        events = pd.DataFrame([
            _event(
                "123001", 100, "2022-12-31", "2023-01-01 18:00:00", "A"
            ),
            _event(
                "123002", 90, "2023-02-01", late_public, "B",
                quarantined=True,
            ),
        ])

        audit = audit_weekly_balance_availability(
            events,
            score,
            eligibility_wide=eligibility,
            minimum_coverage=0.90,
        )

        phase = audit["phases"]["historical_validation_2023_2024"]
        self.assertLess(
            phase["factor_usable_coverage"],
            phase["pair_t_and_t_minus_20_coverage"],
        )
        self.assertFalse(phase["gate_pass"])

    def test_reports_all_three_preregistered_phases_separately(self):
        calendar = pd.bdate_range("2018-01-02", "2025-03-31")
        score = pd.DataFrame(1.0, index=calendar, columns=["123001"])
        eligibility = pd.DataFrame(True, index=calendar, columns=score.columns)
        events = pd.DataFrame([
            _event(
                "123001", 100, "2017-12-31", "2018-01-01 18:00:00", "A"
            )
        ])

        audit = audit_weekly_balance_availability(
            events,
            score,
            eligibility_wide=eligibility,
        )

        self.assertEqual(
            set(audit["phases"]),
            {
                "development_2018_2022",
                "historical_validation_2023_2024",
                "historical_holdout_2025_plus",
            },
        )
        self.assertTrue(audit["data_gate_pass"])
        self.assertEqual(audit["minimum_stage_factor_usable_coverage"], 1.0)


if __name__ == "__main__":
    unittest.main()
