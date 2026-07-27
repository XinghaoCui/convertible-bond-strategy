import unittest

import numpy as np
import pandas as pd

from src.backtest.run_literature_factor_scan import (
    FACTOR_NAMES,
    _map_stock_wide_to_bonds,
    _normalise_code,
    _reality_sensitivity,
)


class LiteratureFactorRunnerTest(unittest.TestCase):
    def test_registry_contains_both_frozen_batches(self):
        self.assertEqual(len(FACTOR_NAMES), 6)
        self.assertEqual(len(set(FACTOR_NAMES)), 6)

    def test_code_normalisation_preserves_six_digits(self):
        values = pd.Series(["1", "000002.SZ", None])

        result = _normalise_code(values)

        self.assertEqual(result.iloc[0], "000001")
        self.assertEqual(result.iloc[1], "000002")
        self.assertTrue(pd.isna(result.iloc[2]))

    def test_stock_mapping_supports_shared_underlying_and_missing_mapping(self):
        stock = pd.DataFrame(
            {
                "000001": [10.0, 11.0],
                "000002": [20.0, 21.0],
            },
            index=pd.date_range("2025-01-01", periods=2),
        )
        mapping = pd.Series(
            {"110001": "000001", "110002": "000001", "110003": np.nan},
        )
        bonds = pd.Index(["110001", "110002", "110003"])

        result = _map_stock_wide_to_bonds(stock, mapping, bonds)

        pd.testing.assert_series_equal(
            result["110001"],
            result["110002"],
            check_names=False,
        )
        self.assertTrue(result["110003"].isna().all())

    def test_reality_sensitivity_uses_worst_block_pvalue(self):
        index = pd.date_range("2023-01-06", periods=40, freq="W-FRI")
        series = {
            "factor_a": pd.Series(np.linspace(-0.01, 0.02, 40), index=index),
            "factor_b": pd.Series(np.linspace(0.01, -0.01, 40), index=index),
        }

        result = _reality_sensitivity(series)

        self.assertEqual(result["block_sizes_weeks"], [4, 8, 13])
        self.assertEqual(result["sample_audit"]["shared_complete_weeks"], 40)
        for name in series:
            values = [
                block["adjusted_pvalue"][name]
                for block in result["by_block"].values()
            ]
            self.assertEqual(result["worst_adjusted_pvalue"][name], max(values))


if __name__ == "__main__":
    unittest.main()
