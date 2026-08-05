from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src.data.build_terminal_account_dependent_recovery import (
    ARTIFACT_STATUS,
    EVIDENCE_STATUS,
    OUTPUT_COLUMNS,
    POLICY_STATUS,
    SOURCE_COLUMNS,
    build_account_dependent_recovery,
    run,
    validate_output,
)
from src.data.corporate_actions import load_account_dependent_recovery


def _source(**overrides: str) -> pd.DataFrame:
    row = {column: "" for column in SOURCE_COLUMNS}
    row.update({
        "bond_code": "128114",
        "bond_name": "正邦转债",
        "announcement_id": "1219044123",
        "known_at": "2024-01-31",
        "announcement_title": "清偿安排及摘牌公告",
        "announcement_url": (
            "https://static.cninfo.com.cn/finalpage/2024-01-31/1219044123.PDF"
        ),
        "pdf_sha256": "a" * 64,
        "aggregation_scope": "PER_CREDITOR",
        "cash_threshold_cny": "100000",
        "small_claim_cash_per_bond": "100.14",
        "small_claim_rule": "FULL_CASH_UP_TO_THRESHOLD",
        "excess_recovery_rule": "NON_CASH_ABOVE_THRESHOLD",
        "stock_terms": "8.70_SHARES_PER_CNY_100",
        "cash_payment_date": "2024-01-31",
        "security_exit_date": "2024-01-31",
        "evidence_status": EVIDENCE_STATUS,
        "reviewer": "reviewer",
        "reviewed_at": "2026-08-02T10:20:00+08:00",
        "review_notes": "Scoped cash tier; not a universal terminal price.",
    })
    row.update(overrides)
    return pd.DataFrame([row], columns=SOURCE_COLUMNS)


class TerminalAccountDependentRecoveryTest(unittest.TestCase):
    def test_build_preserves_scoped_cash_but_never_executable_cash(self) -> None:
        output = build_account_dependent_recovery(_source())
        self.assertEqual(list(output.columns), OUTPUT_COLUMNS)
        self.assertEqual(output.iloc[0]["small_claim_cash_per_bond"], "100.14")
        self.assertEqual(output.iloc[0]["executable_cash_per_bond"], "")
        self.assertEqual(output.iloc[0]["artifact_status"], ARTIFACT_STATUS)
        self.assertEqual(output.iloc[0]["policy_status"], POLICY_STATUS)
        validate_output(output)

    def test_rejects_non_official_or_unhashed_source(self) -> None:
        with self.assertRaisesRegex(ValueError, "non-official"):
            build_account_dependent_recovery(
                _source(announcement_url="https://example.test/source.pdf")
            )
        with self.assertRaisesRegex(ValueError, "PDF hash"):
            build_account_dependent_recovery(_source(pdf_sha256="bad"))

    def test_rejects_duplicate_bond_or_invalid_threshold(self) -> None:
        duplicated = pd.concat([_source(), _source()], ignore_index=True)
        with self.assertRaisesRegex(ValueError, "duplicate bond"):
            build_account_dependent_recovery(duplicated)
        with self.assertRaisesRegex(ValueError, "threshold"):
            build_account_dependent_recovery(_source(cash_threshold_cny=""))
        with self.assertRaisesRegex(ValueError, "small-tier cash"):
            build_account_dependent_recovery(
                _source(small_claim_cash_per_bond="")
            )

    def test_output_rejects_executable_cash(self) -> None:
        output = build_account_dependent_recovery(_source())
        output.loc[0, "executable_cash_per_bond"] = "100.14"
        with self.assertRaisesRegex(ValueError, "executable cash"):
            validate_output(output)

    def test_run_writes_reproducible_review_only_artifacts(self) -> None:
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
            self.assertEqual(payload["artifact_status"], ARTIFACT_STATUS)
            written = pd.read_csv(output, dtype=str, keep_default_na=False)
            self.assertEqual(written.iloc[0]["executable_cash_per_bond"], "")
            self.assertTrue(metadata.exists())

    def test_hashed_sidecar_loader_rejects_tampering(self) -> None:
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "source.csv"
            output = root / "output.csv"
            metadata = root / "output.json"
            _source().to_csv(source, index=False, encoding="utf-8-sig")
            run(source_path=source, output_path=output, json_path=metadata)
            with patch(
                "src.data.build_terminal_account_dependent_recovery.SOURCE_PATH",
                source,
            ):
                loaded = load_account_dependent_recovery(output, metadata)
                self.assertEqual(loaded.iloc[0]["bond_code"], "128114")
                output.write_bytes(output.read_bytes() + b"\n")
                with self.assertRaisesRegex(RuntimeError, "哈希"):
                    load_account_dependent_recovery(output, metadata)


if __name__ == "__main__":
    unittest.main()
