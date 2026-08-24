import unittest
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from src.backtest.run_factor_library_ic import (
    assert_research_inputs_unchanged,
    attach_factor,
    benjamini_hochberg,
    factor_diagnostic,
    file_manifest,
    incremental_rank_ic_series,
    label_slice,
    new_factor_gate,
    rank_ic_series,
    statistical_support_veto,
)


def _rows() -> pd.DataFrame:
    records = []
    for week, signal in enumerate(pd.to_datetime(["2023-12-22", "2024-01-05"])):
        entry = signal + pd.Timedelta(days=3)
        exit_day = entry + pd.Timedelta(days=7)
        for number in range(20):
            records.append({
                "signal_date": signal,
                "entry_date": entry,
                "exit_date": exit_day,
                "bond_code": f"{number:06d}",
                "forward_return": (20 - number) / 1000.0 + week / 1000.0,
                "label_is_proxy": False,
            })
    return pd.DataFrame(records)


class FactorLibraryICTest(unittest.TestCase):
    def test_file_manifest_changes_when_input_content_changes(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            first = root / "a.csv"
            second = root / "b.csv"
            first.write_text("x\n1\n", encoding="utf-8")
            second.write_text("x\n2\n", encoding="utf-8")
            before = file_manifest([second, first], root=root)
            same = file_manifest([first, second], root=root)
            second.write_text("x\n3\n", encoding="utf-8")
            after = file_manifest([first, second], root=root)

        self.assertEqual(before["sha256"], same["sha256"])
        self.assertEqual(before["file_count"], 2)
        self.assertNotEqual(before["sha256"], after["sha256"])

    def test_fingerprint_guard_rejects_midrun_change(self):
        before = {
            "source_tree_sha256": "a",
            "input_data_manifest": {"sha256": "b"},
            "protocol_manifest": {"sha256": "c"},
        }
        after = {
            **before,
            "input_data_manifest": {"sha256": "changed"},
        }

        with self.assertRaisesRegex(RuntimeError, "input_data_manifest"):
            assert_research_inputs_unchanged(before, after)

    def test_attach_factor_uses_signal_date_and_code(self):
        rows = _rows()
        score = pd.DataFrame(
            {
                f"{number:06d}": [float(number), float(number + 10)]
                for number in range(20)
            },
            index=pd.to_datetime(["2023-12-22", "2024-01-05"]),
        )
        attached = attach_factor(rows, score)
        self.assertEqual(attached.iloc[0]["factor"], 0.0)
        self.assertEqual(attached.iloc[-1]["factor"], 29.0)

    def test_nonfinite_factor_is_missing_everywhere(self):
        rows = _rows()
        score = pd.DataFrame(
            np.tile(np.arange(20, dtype=float), (2, 1)),
            index=pd.to_datetime(["2023-12-22", "2024-01-05"]),
            columns=[f"{number:06d}" for number in range(20)],
        )
        score.iloc[0, 0] = np.inf
        attached = attach_factor(rows, score)
        result = factor_diagnostic(attached)

        self.assertTrue(pd.isna(attached.iloc[0]["factor"]))
        self.assertEqual(result["coverage_pct"], 97.5)
        self.assertEqual(result["rank_ic_n"], 1)

    def test_rank_ic_respects_lower_is_better(self):
        rows = _rows()
        rows["factor"] = np.tile(np.arange(20, dtype=float), 2)
        ic = rank_ic_series(rows)
        np.testing.assert_allclose(ic.to_numpy(), np.ones(2))

    def test_label_slice_requires_full_entry_exit_window(self):
        rows = _rows()
        sliced = label_slice(
            rows,
            pd.Timestamp("2024-01-01"),
            pd.Timestamp("2024-01-31"),
        )
        self.assertEqual(sliced["signal_date"].nunique(), 1)
        self.assertEqual(sliced["signal_date"].iloc[0], pd.Timestamp("2024-01-05"))

    def test_diagnostic_reports_quintile_spread(self):
        rows = _rows()
        rows["factor"] = np.tile(np.arange(20, dtype=float), 2)
        result = factor_diagnostic(rows)
        self.assertEqual(result["rank_ic_mean"], 1.0)
        self.assertGreater(result["q1_minus_q5_weekly_pct"], 0.0)
        self.assertEqual(result["q1_minus_q5_n"], 2)
        self.assertIn("q1_minus_q5_hac_p", result)
        self.assertEqual(result["coverage_pct"], 100.0)

    def test_new_factor_gate_is_conjunctive(self):
        label_audit = {
            "audit_ready": True,
            "total_coverage_pct": 99.0,
            "weekly_min_coverage_pct": 99.0,
            "quintile_min_coverage_pct": 99.0,
            "best_quintile_coverage_pct": 99.0,
            "top20_coverage_pct": 99.0,
        }
        good = {
            "rank_ic_mean": 0.03,
            "q1_minus_q5_weekly_pct": 0.1,
            "coverage_pct": 90.0,
            "label_coverage_pct": 99.0,
            "label_coverage_audit": label_audit,
        }
        diagnostics = {
            "years_2023_2024": good.copy(),
            "from_2025": good.copy(),
            "from_2023": good.copy(),
        }
        open_only = {
            "years_2023_2024": good.copy(),
            "from_2025": good.copy(),
        }
        incremental = {
            key: {"rank_ic_mean": 0.02}
            for key in ("years_2023_2024", "from_2023", "from_2025")
        }
        self.assertTrue(
            new_factor_gate(
                diagnostics, open_only, incremental=incremental,
            )["passed"],
        )
        diagnostics["from_2025"]["rank_ic_mean"] = -0.01
        self.assertFalse(
            new_factor_gate(
                diagnostics, open_only, incremental=incremental,
            )["passed"],
        )

    def test_second_batch_gate_enforces_segment_ic_floor(self):
        label_audit = {
            "audit_ready": True,
            "total_coverage_pct": 99.0,
            "weekly_min_coverage_pct": 99.0,
            "quintile_min_coverage_pct": 99.0,
            "best_quintile_coverage_pct": 99.0,
            "top20_coverage_pct": 99.0,
        }
        good = {
            "rank_ic_mean": 0.03,
            "q1_minus_q5_weekly_pct": 0.1,
            "coverage_pct": 90.0,
            "label_coverage_pct": 99.0,
            "label_coverage_audit": label_audit,
        }
        diagnostics = {
            "years_2023_2024": good.copy(),
            "from_2025": good.copy(),
            "from_2023": good.copy(),
        }
        open_only = {
            "years_2023_2024": good.copy(),
            "from_2025": good.copy(),
        }
        diagnostics["from_2025"]["rank_ic_mean"] = 0.019
        self.assertFalse(
            new_factor_gate(
                diagnostics,
                open_only,
                incremental={
                    key: {"rank_ic_mean": 0.02}
                    for key in (
                        "years_2023_2024", "from_2023", "from_2025",
                    )
                },
                segment_ic_min=0.02,
            )["passed"],
        )

    def test_incremental_ic_removes_identical_double_low_rank(self):
        rows = _rows()
        rows["score"] = np.tile(np.arange(20, dtype=float), 2)
        rows["factor"] = rows["score"]
        self.assertTrue(incremental_rank_ic_series(rows).empty)

    def test_benjamini_hochberg_is_monotone_and_keeps_missing(self):
        q = benjamini_hochberg({"a": 0.01, "b": 0.04, "c": 0.03, "d": None})
        self.assertEqual(q["d"], None)
        self.assertLessEqual(q["a"], q["c"])
        self.assertLessEqual(q["c"], q["b"])
        self.assertTrue(all(0 <= value <= 1 for value in q.values() if value is not None))

    def test_benjamini_hochberg_keeps_frozen_family_denominator(self):
        q = benjamini_hochberg({
            "a": 0.04,
            "b": None,
            "c": None,
            "d": None,
            "e": None,
        })
        self.assertEqual(q["a"], 0.20)

    def test_gate_rejects_missing_labels_and_no_incremental_information(self):
        label_audit = {
            "audit_ready": True,
            "total_coverage_pct": 99.0,
            "weekly_min_coverage_pct": 99.0,
            "quintile_min_coverage_pct": 99.0,
            "best_quintile_coverage_pct": 99.0,
            "top20_coverage_pct": 99.0,
        }
        good = {
            "rank_ic_mean": 0.03,
            "q1_minus_q5_weekly_pct": 0.1,
            "coverage_pct": 90.0,
            "label_coverage_pct": 99.0,
            "label_coverage_audit": label_audit,
        }
        diagnostics = {
            "years_2023_2024": good.copy(),
            "from_2025": good.copy(),
            "from_2023": good.copy(),
        }
        open_only = {
            "years_2023_2024": good.copy(),
            "from_2025": good.copy(),
        }
        incremental = {
            key: {"rank_ic_mean": 0.02}
            for key in ("years_2023_2024", "from_2023", "from_2025")
        }
        diagnostics["from_2025"]["label_coverage_audit"] = {
            **label_audit,
            "top20_coverage_pct": 94.99,
        }
        self.assertFalse(
            new_factor_gate(
                diagnostics, open_only, incremental=incremental,
            )["passed"],
        )
        diagnostics["from_2025"]["label_coverage_audit"] = label_audit
        incremental["from_2023"]["rank_ic_mean"] = None
        self.assertFalse(
            new_factor_gate(
                diagnostics, open_only, incremental=incremental,
            )["passed"],
        )

    def test_statistical_support_is_a_one_way_veto(self):
        result = {
            "diagnostics": {
                "years_2023_2024": {
                    "rank_ic_fdr_q_all": 0.05,
                    "q1_minus_q5_hac_p": 0.04,
                },
                "from_2025": {
                    "rank_ic_fdr_q_all": 0.30,
                    "q1_minus_q5_hac_p": 0.90,
                },
            },
        }

        veto = statistical_support_veto(result)

        self.assertFalse(veto["passed"])
        self.assertEqual(veto["kind"], "POSTHOC_CONSERVATIVE_VETO")
        self.assertEqual(veto["passed_count"], 2)
        self.assertEqual(veto["total_count"], 4)


if __name__ == "__main__":
    unittest.main()
