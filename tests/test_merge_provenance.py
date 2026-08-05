import unittest

import pandas as pd

from src.data.merge import merge_universe


class OutstandingSizeProvenanceTest(unittest.TestCase):
    def test_real_balance_and_issue_size_fallback_are_distinguishable(self):
        akshare = pd.DataFrame([
            {
                "bond_code": "110001",
                "bond_name": "甲转债",
                "issue_size": 10.0,
                "bond_price": 100.0,
                "conv_premium_rate": 10.0,
            },
            {
                "bond_code": "110002",
                "bond_name": "乙转债",
                "issue_size": 20.0,
                "bond_price": 100.0,
                "conv_premium_rate": 10.0,
            },
        ])
        jisilu = pd.DataFrame([{
            "bond_code": "110001",
            "outstanding_size": 6.5,
            "in_redeem_universe": True,
        }])

        out = merge_universe(akshare, jisilu, "2026-07-28").set_index(
            "bond_code"
        )

        self.assertEqual(out.loc["110001", "outstanding_size"], 6.5)
        self.assertEqual(
            out.loc["110001", "outstanding_size_source"],
            "JISILU_CURRENT",
        )
        self.assertFalse(bool(out.loc["110001", "outstanding_size_is_fallback"]))
        self.assertEqual(out.loc["110002", "outstanding_size"], 20.0)
        self.assertEqual(
            out.loc["110002", "outstanding_size_source"],
            "ISSUE_SIZE_FALLBACK",
        )
        self.assertTrue(bool(out.loc["110002", "outstanding_size_is_fallback"]))

    def test_source_outage_does_not_claim_issue_size_is_current_balance(self):
        akshare = pd.DataFrame([{
            "bond_code": "110001",
            "bond_name": "甲转债",
            "issue_size": 10.0,
            "bond_price": 100.0,
            "conv_premium_rate": 10.0,
        }])

        out = merge_universe(akshare, None, "2026-07-28").iloc[0]

        self.assertTrue(pd.isna(out["outstanding_size"]))
        self.assertEqual(out["outstanding_size_source"], "MISSING")
        self.assertFalse(bool(out["outstanding_size_is_fallback"]))


if __name__ == "__main__":
    unittest.main()
