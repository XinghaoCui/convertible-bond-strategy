import hashlib
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.backtest.run_factor_library_ic import (
    assert_research_inputs_unchanged,
    factor_diagnostic,
    file_manifest,
    incremental_rank_ic_series,
    new_factor_gate,
    terminal_research_input_paths,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class FactorLibraryGovernanceRegressionsTest(unittest.TestCase):
    def test_overall_95_but_best_quintile_75_is_rejected(self) -> None:
        signal = pd.Timestamp("2025-01-03")
        records = []
        for number in range(100):
            records.append({
                "signal_date": signal,
                "entry_date": signal + pd.Timedelta(days=3),
                "exit_date": signal + pd.Timedelta(days=10),
                "bond_code": f"{number:06d}",
                "factor": float(number),
                "score": float((number * 17) % 101),
                "forward_return": (
                    np.nan if number < 5 else (100 - number) / 1000.0
                ),
            })
        for number in range(100, 105):
            records.append({
                "signal_date": signal,
                "entry_date": signal + pd.Timedelta(days=3),
                "exit_date": signal + pd.Timedelta(days=10),
                "bond_code": f"{number:06d}",
                "factor": np.nan,
                "score": float(number),
                "forward_return": np.nan,
            })

        diagnostic = factor_diagnostic(pd.DataFrame(records))
        audit = diagnostic["label_coverage_audit"]

        self.assertEqual(audit["finite_factor_rows"], 100)
        self.assertEqual(audit["total_coverage_pct"], 95.0)
        self.assertEqual(audit["weekly_min_coverage_pct"], 95.0)
        self.assertEqual(audit["best_quintile_coverage_pct"], 75.0)
        self.assertEqual(audit["quintile_min_coverage_pct"], 75.0)
        self.assertEqual(audit["top20_coverage_pct"], 75.0)

        diagnostics = {
            segment: diagnostic.copy()
            for segment in ("years_2023_2024", "from_2023", "from_2025")
        }
        incremental = {
            segment: {"rank_ic_mean": 0.02}
            for segment in ("years_2023_2024", "from_2023", "from_2025")
        }
        gate = new_factor_gate(
            diagnostics,
            {
                "years_2023_2024": diagnostic,
                "from_2025": diagnostic,
            },
            incremental=incremental,
        )

        self.assertFalse(gate["passed"])
        self.assertFalse(
            gate["checks"][
                "label_coverage_2025_plus_best_quintile_coverage_pct"
            ]
        )

    def test_two_sided_partial_rank_ic_keeps_perfect_group_prediction(self) -> None:
        records = []
        baseline_order = [
            0, 2, 4, 6, 8, 10, 12, 14, 16, 18,
            1, 3, 5, 7, 9, 11, 13, 15, 17, 19,
        ]
        for week, signal in enumerate(pd.to_datetime(["2025-01-03", "2025-01-10"])):
            for number in range(20):
                records.append({
                    "signal_date": signal,
                    "factor": float(number),
                    "score": float(baseline_order[number]),
                    "forward_return": float(20 - number + week),
                })

        partial_ic = incremental_rank_ic_series(pd.DataFrame(records))

        self.assertEqual(len(partial_ic), 2)
        np.testing.assert_allclose(partial_ic.to_numpy(), np.ones(2), atol=1e-12)

    def test_any_fingerprinted_terminal_file_change_is_detected(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            data_dir = Path(temporary) / "data"
            redemption = data_dir / "redemption"
            reference = data_dir / "reference"
            pdf_path = redemption / "official_pdf_sha256" / "aa" / "source.pdf"
            for directory in (redemption, reference, pdf_path.parent):
                directory.mkdir(parents=True, exist_ok=True)

            files = {
                "history": redemption / "corporate_action_history.csv",
                "history_meta": redemption / "corporate_action_history_coverage.json",
                "raw_history": redemption / "corporate_action_history_raw.csv",
                "event": redemption / "terminal_verified_cash_events.csv",
                "queue": redemption / "terminal_review_queue.csv",
                "audit_csv": redemption / "terminal_evidence_gap_manifest.csv",
                "audit_json": redemption / "terminal_evidence_gap_manifest.json",
                "identity_csv": reference / "official_cb_listing_identity_history.csv",
                "identity_json": reference / "official_cb_listing_identity_history.json",
                "extract": redemption / "corporate_action_pdf_extracts.csv",
                "pdf": pdf_path,
                "resolution_csv": redemption / "terminal_cash_date_resolutions.csv",
                "resolution_json": redemption / "terminal_cash_date_resolutions.json",
            }
            for name, path in files.items():
                path.write_text(f"{name}\n", encoding="utf-8")
            unrelated_temporary_pdf = pdf_path.parent / "download.partial"
            unrelated_temporary_pdf.write_text("temporary", encoding="utf-8")

            def descriptor(name: str) -> dict:
                path = files[name]
                return {"path": str(path.resolve()), "sha256": _sha256(path)}

            identity = descriptor("identity_csv")
            identity.update({
                "manifest_path": str(files["identity_json"].resolve()),
                "manifest_sha256": _sha256(files["identity_json"]),
            })
            manifest = {
                "inputs": {
                    "corporate_action_history": descriptor("history"),
                    "corporate_action_coverage": descriptor("history_meta"),
                    "raw_corporate_action_history": descriptor("raw_history"),
                    "review_queue": descriptor("queue"),
                    "terminal_manifest": descriptor("audit_csv"),
                    "terminal_manifest_json": descriptor("audit_json"),
                    "official_listing_identity": identity,
                    "pdf_extract_files": [descriptor("extract")],
                    "official_pdf_files": [descriptor("pdf")],
                    "terminal_cash_date_resolutions": descriptor("resolution_csv"),
                    "terminal_cash_date_resolution_manifest": descriptor(
                        "resolution_json"
                    ),
                }
            }
            manifest_path = redemption / "terminal_verified_cash_events.json"
            manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

            terminal_paths = terminal_research_input_paths(data_dir=data_dir)
            unique_paths = sorted({path.resolve() for path in terminal_paths})
            expected_paths = {
                path.resolve() for path in files.values()
            } | {manifest_path.resolve()}
            self.assertEqual(set(unique_paths), expected_paths)
            self.assertNotIn(unrelated_temporary_pdf.resolve(), set(unique_paths))

            files["pdf"].write_text("wrong hash\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "hash mismatch"):
                terminal_research_input_paths(data_dir=data_dir)
            files["pdf"].write_text("pdf\n", encoding="utf-8")

            before_manifest = file_manifest(unique_paths, root=data_dir)
            for path in unique_paths:
                original = path.read_bytes()
                try:
                    path.write_bytes(original + b"\nchanged")
                    after_manifest = file_manifest(unique_paths, root=data_dir)
                    with self.subTest(path=path.name):
                        with self.assertRaisesRegex(
                            RuntimeError,
                            "input_data_manifest",
                        ):
                            assert_research_inputs_unchanged(
                                {
                                    "source_tree_sha256": "source",
                                    "input_data_manifest": before_manifest,
                                    "protocol_manifest": {"sha256": "protocol"},
                                },
                                {
                                    "source_tree_sha256": "source",
                                    "input_data_manifest": after_manifest,
                                    "protocol_manifest": {"sha256": "protocol"},
                                },
                            )
                finally:
                    path.write_bytes(original)

            files["event"].unlink()
            with self.assertRaisesRegex(RuntimeError, "CSV/JSON.*incomplete"):
                terminal_research_input_paths(data_dir=data_dir)

    def test_compact_label_coverage_summary_cannot_bypass_gate(self) -> None:
        good = {
            "rank_ic_mean": 0.03,
            "q1_minus_q5_weekly_pct": 0.1,
            "coverage_pct": 90.0,
            "label_coverage_pct": 100.0,
        }
        diagnostics = {
            segment: good.copy()
            for segment in ("years_2023_2024", "from_2023", "from_2025")
        }
        incremental = {
            segment: {"rank_ic_mean": 0.02}
            for segment in ("years_2023_2024", "from_2023", "from_2025")
        }

        gate = new_factor_gate(
            diagnostics,
            {
                "years_2023_2024": good.copy(),
                "from_2025": good.copy(),
            },
            incremental=incremental,
        )

        self.assertFalse(gate["passed"])
        self.assertFalse(
            gate["checks"]["label_coverage_2025_plus_audit_ready"]
        )


if __name__ == "__main__":
    unittest.main()
