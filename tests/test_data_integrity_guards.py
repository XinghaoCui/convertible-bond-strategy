"""Focused regression tests for production data-integrity guards."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

from src.data.build_double_low import _persist_panel_csv, _render
from src.data.fetch_cb_list import _validate_ak_snapshot
from src.data.quality import is_active
from src.data.storage import _atomic_csv


def _panel(codes: list[str]) -> pd.DataFrame:
    return pd.DataFrame({
        "date": pd.to_datetime(["2026-07-10"] * len(codes)),
        "bond_code": codes,
        "bond_price": [100.0] * len(codes),
    })


class PanelPersistenceGuardTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "double_low_panel.csv"
        _panel([f"11{i:04d}" for i in range(10)]).to_csv(
            self.path, index=False, encoding="utf-8-sig"
        )
        self.original = self.path.read_bytes()

    def tearDown(self):
        self.tmp.cleanup()

    def test_limit_run_never_replaces_production_panel(self):
        wrote = _persist_panel_csv(_panel(["123001"]), self.path, limit=1)

        self.assertFalse(wrote)
        self.assertEqual(self.path.read_bytes(), self.original)

    def test_material_bond_count_collapse_is_rejected(self):
        with self.assertRaisesRegex(RuntimeError, "异常塌缩"):
            _persist_panel_csv(
                _panel([f"12{i:04d}" for i in range(7)]),
                self.path,
                limit=None,
            )

        self.assertEqual(self.path.read_bytes(), self.original)

    def test_failed_csv_write_keeps_previous_panel(self):
        candidate = _panel([f"12{i:04d}" for i in range(10)])
        with mock.patch.object(candidate, "to_csv", side_effect=OSError("disk full")):
            with self.assertRaisesRegex(OSError, "disk full"):
                _persist_panel_csv(candidate, self.path, limit=None)

        self.assertEqual(self.path.read_bytes(), self.original)
        self.assertEqual(list(self.path.parent.glob(".double_low_panel.csv.*.tmp")), [])


class UniversePersistenceGuardTest(unittest.TestCase):
    def test_primary_universe_collapse_is_rejected(self):
        collapsed = pd.DataFrame({
            "bond_code": [f"11{i:04d}" for i in range(200)],
            "bond_name": ["A"] * 200,
            "stock_code": [f"60{i:04d}" for i in range(200)],
        })
        with self.assertRaisesRegex(RuntimeError, "异常塌缩"):
            _validate_ak_snapshot(collapsed, previous_count=1_000)

    def test_latest_snapshot_atomic_write_preserves_old_file_on_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "latest.csv"
            path.write_text("old\n", encoding="utf-8")
            candidate = pd.DataFrame({"bond_code": ["110001"]})
            with mock.patch.object(candidate, "to_csv", side_effect=OSError("disk full")):
                with self.assertRaisesRegex(OSError, "disk full"):
                    _atomic_csv(candidate, path)
            self.assertEqual(path.read_text(encoding="utf-8"), "old\n")
            self.assertFalse(path.with_suffix(".csv.tmp").exists())


class CrossValidationReportTest(unittest.TestCase):
    def test_report_uses_measured_agreement_without_claiming_proof(self):
        result = {
            "n_rows": 10,
            "n_bonds": 2,
            "date_range": ["2024-01-01", "2024-01-05"],
            "n_revised_bonds": 0,
            "n_missing": 0,
            "primary_premium_coverage_pct": 80.0,
            "bond_floor_coverage_pct": 75.0,
            "double_low_coverage_pct": 90.0,
            "cross_validation": {
                "n_obs": 8,
                "median_abs_err_pct": 2.5,
                "p90_abs_err_pct": 7.0,
                "p99_abs_err_pct": 9.0,
                "within_1pct_share": 25.0,
                "within_1pct_share_since_2023": 12.5,
            },
        }

        report = _render(result)

        self.assertIn("误差 ≤1 个百分点占比 25.0%", report)
        self.assertIn("2023 年至今误差 ≤1 个百分点占比 12.5%", report)
        self.assertIn("2.5 / 7.0 / 9.0", report)
        self.assertNotIn("几乎逐日精确吻合", report)
        self.assertNotIn("无 bug", report)


class ActiveUniverseGuardTest(unittest.TestCase):
    def test_non_positive_records_are_never_active(self):
        frame = pd.DataFrame({
            "bond_price": [110.0, 105.0, 0.0, -1.0, float("nan")],
            "conv_premium_rate": [float("nan"), 12.0, -8.0, 5.0, 3.0],
            "in_spot_universe": [True, False, True, False, True],
            "in_redeem_universe": [False, False, False, True, False],
        })

        self.assertEqual(
            is_active(frame, require_positive_price=True).tolist(),
            [True, True, False, False, False],
        )
        self.assertEqual(is_active(frame).tolist(), [True, True, True, True, True])


if __name__ == "__main__":
    unittest.main()
