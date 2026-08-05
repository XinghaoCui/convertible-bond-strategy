from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.data.build_balance_history import (
    CONSERVATIVE_CONVERSION_LAG_DAYS,
    ISSUE_RATIO_TOLERANCE,
    build_daily_activity_universe,
    derive_szse_balance_observations,
)
from src.data.fetch_szse_conversion_history import AVAILABILITY_RULE


class SzseBalanceDerivationTest(unittest.TestCase):
    def test_unanchored_conversion_never_becomes_absolute_balance(self):
        daily = pd.DataFrame([{
            "bond_code": "123001",
            "bond_name": "测试转债",
            "conversion_date": "2024-01-03",
            "cumulative_converted_face_yuan": 300_000.0,
            "cumulative_conversion_ratio": 0.00003,
            "source_file_sha256": "abc",
        }])
        universe = pd.DataFrame([{
            "bond_code": "123001",
            "issue_size": 100.0,
        }])

        out = derive_szse_balance_observations(daily, universe)

        row = out.iloc[0]
        self.assertEqual(
            row["parse_status"],
            "REVIEW_UNANCHORED_CUMULATIVE_CONVERSION",
        )
        self.assertEqual(row["issue_size_source"], "UNIVERSE_ISSUE_SIZE")
        self.assertEqual(float(row["issue_size_yuan"]), 10_000_000_000.0)
        self.assertTrue(pd.isna(row["outstanding_balance_yuan"]))
        self.assertEqual(
            row["parse_pattern"],
            "UNANCHORED_CUMULATIVE_CONVERSION_NOT_ABSOLUTE",
        )
        self.assertEqual(row["availability_rule"], AVAILABILITY_RULE)
        self.assertEqual(row["first_public_at"], "2024-01-03 23:59:59")
        self.assertIn("usable next trading day", row["publication_time_assumption"])

    def test_inferred_issue_size_still_does_not_anchor_balance(self):
        daily = pd.DataFrame([{
            "bond_code": "124001",
            "bond_name": "测试定向债",
            "conversion_date": "2024-01-03",
            "cumulative_converted_face_yuan": 250_000_000.0,
            "cumulative_conversion_ratio": 0.25,
            "source_file_sha256": "abc",
        }])
        universe = pd.DataFrame([{
            "bond_code": "123999",
            "issue_size": 10.0,
        }])

        out = derive_szse_balance_observations(daily, universe)

        row = out.iloc[0]
        self.assertEqual(
            row["parse_status"],
            "REVIEW_UNANCHORED_CUMULATIVE_CONVERSION",
        )
        self.assertEqual(
            row["issue_size_source"],
            "SZSE_REPORTED_RATIO_INFERRED",
        )
        self.assertEqual(float(row["issue_size_yuan"]), 1_000_000_000.0)
        self.assertTrue(pd.isna(row["outstanding_balance_yuan"]))

    def test_reconciliation_error_fails_closed(self):
        daily = pd.DataFrame([{
            "bond_code": "123001",
            "bond_name": "测试转债",
            "conversion_date": "2024-01-03",
            "cumulative_converted_face_yuan": 500_000_000.0,
            "cumulative_conversion_ratio": 0.10,
            "source_file_sha256": "abc",
        }])
        universe = pd.DataFrame([{
            "bond_code": "123001",
            "issue_size": 10.0,
        }])

        out = derive_szse_balance_observations(daily, universe)

        self.assertGreater(0.4, ISSUE_RATIO_TOLERANCE)
        self.assertEqual(
            out.iloc[0]["parse_status"],
            "REVIEW_ISSUE_RECONCILIATION",
        )


class DailyActivityUniverseTest(unittest.TestCase):
    def test_rebuilds_retired_dates_and_keeps_current_bonds_open_ended(self):
        universe = pd.DataFrame([
            {
                "bond_code": "123001",
                "bond_price": 110.0,
                "conv_premium_rate": 0.1,
                "in_spot_universe": True,
                "in_redeem_universe": False,
                "conv_start_date": "2023-06-01",
            },
            {
                "bond_code": "123002",
                "bond_price": 90.0,
                "conv_premium_rate": pd.NA,
                "in_spot_universe": False,
                "in_redeem_universe": False,
            },
        ])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pd.DataFrame({
                "date": ["2023-01-02", "2024-01-02"],
                "close": [100, 110],
            }).to_csv(root / "123001.csv", index=False)
            pd.DataFrame({
                "date": ["2022-01-02", "2023-06-30"],
                "close": [100, 90],
            }).to_csv(root / "123002.csv", index=False)

            activity, quality = build_daily_activity_universe(
                universe,
                daily_dir=root,
            )

        current = activity.set_index("bond_code").loc["123001"]
        retired = activity.set_index("bond_code").loc["123002"]
        self.assertEqual(current["conv_start_date"], "2023-06-01")
        self.assertEqual(
            current["conv_start_date_source"],
            "UNIVERSE_REPORTED",
        )
        self.assertEqual(current["last_trade_date"], "")
        expected_proxy = (
            pd.Timestamp("2022-01-02")
            + pd.Timedelta(days=CONSERVATIVE_CONVERSION_LAG_DAYS)
        ).date().isoformat()
        self.assertEqual(retired["conv_start_date"], expected_proxy)
        self.assertEqual(
            retired["conv_start_date_source"],
            f"FIRST_TRADE_PLUS_{CONSERVATIVE_CONVERSION_LAG_DAYS}D",
        )
        self.assertEqual(retired["last_trade_date"], "2023-06-30")
        self.assertEqual(quality["retired_bonds_with_observed_last_trade"], 1)

    def test_legacy_conversion_start_precedes_conservative_proxy(self):
        universe = pd.DataFrame([{
            "bond_code": "123002",
            "bond_price": 90.0,
            "conv_premium_rate": pd.NA,
            "in_spot_universe": False,
            "in_redeem_universe": False,
        }])
        legacy = pd.DataFrame([
            {
                "bond_code": "123002",
                "conversion_start_date": "2022-03-01",
            },
            {
                "bond_code": "123002",
                "conversion_start_date": "2022-03-01",
            },
        ])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pd.DataFrame({
                "date": ["2022-01-02", "2023-06-30"],
                "close": [100, 90],
            }).to_csv(root / "123002.csv", index=False)

            activity, quality = build_daily_activity_universe(
                universe,
                daily_dir=root,
                legacy_balance=legacy,
            )

        row = activity.iloc[0]
        self.assertEqual(row["conv_start_date"], "2022-03-01")
        self.assertEqual(
            row["conv_start_date_source"],
            "SZSE_LEGACY_REPORTED",
        )
        self.assertEqual(quality["legacy_reported_conversion_start_bonds"], 1)
        self.assertEqual(quality["proxied_conversion_start_bonds"], 0)

    def test_conflicting_legacy_starts_fail_closed_to_proxy(self):
        universe = pd.DataFrame([{
            "bond_code": "123002",
            "bond_price": 90.0,
            "conv_premium_rate": pd.NA,
            "in_spot_universe": False,
            "in_redeem_universe": False,
        }])
        legacy = pd.DataFrame([
            {
                "bond_code": "123002",
                "conversion_start_date": "2022-03-01",
            },
            {
                "bond_code": "123002",
                "conversion_start_date": "2022-04-01",
            },
        ])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pd.DataFrame({
                "date": ["2022-01-02", "2023-06-30"],
                "close": [100, 90],
            }).to_csv(root / "123002.csv", index=False)

            activity, quality = build_daily_activity_universe(
                universe,
                daily_dir=root,
                legacy_balance=legacy,
            )

        row = activity.iloc[0]
        self.assertEqual(
            row["conv_start_date_source"],
            f"FIRST_TRADE_PLUS_{CONSERVATIVE_CONVERSION_LAG_DAYS}D",
        )
        self.assertEqual(quality["legacy_conversion_start_conflict_bonds"], 1)


if __name__ == "__main__":
    unittest.main()
