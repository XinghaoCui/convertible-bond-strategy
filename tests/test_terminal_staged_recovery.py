from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.data.build_terminal_staged_recovery import (
    ACCOUNT_DEPENDENCY,
    ARTIFACT_STATUS,
    EVIDENCE_STATUS,
    OUTPUT_COLUMNS,
    POLICY_STATUS,
    REMAINING_STATUS,
    SOURCE_COLUMNS,
    build_staged_recovery,
    run,
    validate_output,
)


def _source(**overrides: str) -> pd.DataFrame:
    row = {column: "" for column in SOURCE_COLUMNS}
    row.update({
        "bond_code": "128044",
        "bond_name": "Lingnan CB",
        "stage_number": "1",
        "arrangement_announcement_id": "a1",
        "arrangement_known_at": "2025-01-24",
        "arrangement_title": "stage arrangement",
        "arrangement_url": "https://static.cninfo.com.cn/finalpage/2025-01-24/a1.PDF",
        "arrangement_pdf_sha256": "a" * 64,
        "completion_announcement_id": "c1",
        "completion_known_at": "2025-01-27",
        "completion_title": "stage completion",
        "completion_url": "https://static.cninfo.com.cn/finalpage/2025-01-27/c1.PDF",
        "completion_pdf_sha256": "b" * 64,
        "payment_date": "2025-01-27",
        "allocation_basis_bonds": "4563663",
        "repay_one_per_bonds": "10",
        "minimum_repaid_bonds": "1",
        "nominal_per_bond_cny": "100",
        "stage_funding_cny_including_fees": "45647282.25",
        "remaining_principal_status": REMAINING_STATUS,
        "account_dependency": ACCOUNT_DEPENDENCY,
        "rights_restriction_terms": "FROZEN_BONDS_MAY_REMAIN_UNPAID",
        "evidence_status": EVIDENCE_STATUS,
        "reviewer": "reviewer",
        "reviewed_at": "2026-08-02T11:10:00+08:00",
        "review_notes": "Partial payment only; no universal terminal value.",
    })
    row.update(overrides)
    return pd.DataFrame([row], columns=SOURCE_COLUMNS)


class TerminalStagedRecoveryTest(unittest.TestCase):
    def test_build_is_review_only_and_non_executable(self) -> None:
        output = build_staged_recovery(_source())
        self.assertEqual(list(output.columns), OUTPUT_COLUMNS)
        self.assertEqual(output.iloc[0]["artifact_status"], ARTIFACT_STATUS)
        self.assertEqual(output.iloc[0]["policy_status"], POLICY_STATUS)
        self.assertFalse(bool(output.iloc[0]["terminal_complete"]))
        self.assertEqual(output.iloc[0]["executable_cash_per_bond"], "")
        validate_output(output)

    def test_rejects_noncausal_or_nonofficial_evidence(self) -> None:
        with self.assertRaisesRegex(ValueError, "noncausal"):
            build_staged_recovery(_source(payment_date="2025-01-23"))
        with self.assertRaisesRegex(ValueError, "non-official"):
            build_staged_recovery(
                _source(completion_url="https://example.test/completion.pdf")
            )

    def test_rejects_stage_gap_or_non_decreasing_basis(self) -> None:
        second = _source(
            stage_number="2",
            arrangement_announcement_id="a2",
            arrangement_pdf_sha256="c" * 64,
            completion_announcement_id="c2",
            completion_pdf_sha256="d" * 64,
            allocation_basis_bonds="4563663",
        )
        with self.assertRaisesRegex(ValueError, "does not decrease"):
            build_staged_recovery(pd.concat([_source(), second], ignore_index=True))
        with self.assertRaisesRegex(ValueError, "not contiguous"):
            build_staged_recovery(_source(stage_number="2"))

    def test_output_rejects_terminal_or_cash_claim(self) -> None:
        output = build_staged_recovery(_source())
        output.loc[0, "terminal_complete"] = True
        with self.assertRaisesRegex(ValueError, "terminal completion"):
            validate_output(output)
        output = build_staged_recovery(_source())
        output.loc[0, "executable_cash_per_bond"] = "100"
        with self.assertRaisesRegex(ValueError, "executable cash"):
            validate_output(output)

    def test_run_writes_fingerprinted_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source.csv"
            output = root / "output.csv"
            metadata = root / "output.json"
            _source().to_csv(source, index=False, encoding="utf-8-sig")
            payload = run(
                source_path=source,
                output_path=output,
                json_path=metadata,
            )
            self.assertEqual(payload["record_count"], 1)
            self.assertEqual(payload["bond_count"], 1)
            written = pd.read_csv(output, dtype=str, keep_default_na=False)
            self.assertEqual(written.iloc[0]["executable_cash_per_bond"], "")
            self.assertTrue(metadata.exists())


if __name__ == "__main__":
    unittest.main()
