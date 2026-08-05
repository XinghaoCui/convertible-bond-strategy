from __future__ import annotations

import hashlib
import io
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.data.fetch_szse_conversion_history import (
    AVAILABILITY_RULE,
    fetch_and_store,
    normalize_szse_conversion_xlsx,
)


def _workbook_bytes(rows: list[dict]) -> bytes:
    frame = pd.DataFrame(rows)
    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        frame.to_excel(writer, index=False, sheet_name="可转债转股统计")
    return buffer.getvalue()


def _rows() -> list[dict]:
    return [
        {
            "证券代码": "123001  ",
            "证券简称": "测试转债",
            "转股日期": "2024-01-02",
            "转股价格(元)": "10.00",
            "当日转股债券面额(百元)": "1,000",
            "累计转股债券面额(百元)": "1,000",
            "累计转股比例(%)": "0.10",
        },
        {
            "证券代码": "123001  ",
            "证券简称": "测试转债",
            "转股日期": "2024-01-03",
            "转股价格(元)": "10.00",
            "当日转股债券面额(百元)": "2,000",
            "累计转股债券面额(百元)": "3,000",
            "累计转股比例(%)": "0.30",
        },
    ]


class SzseConversionNormalizationTest(unittest.TestCase):
    def test_normalizes_units_identity_and_availability(self):
        payload = _workbook_bytes(_rows())
        digest = hashlib.sha256(payload).hexdigest()

        out = normalize_szse_conversion_xlsx(
            payload,
            source_file_sha256=digest,
            fetched_at="2026-07-28T12:00:00+08:00",
        )

        self.assertEqual(out["bond_code"].tolist(), ["123001", "123001"])
        self.assertEqual(
            out["daily_converted_face_yuan"].tolist(),
            [100_000.0, 200_000.0],
        )
        self.assertEqual(
            out["cumulative_converted_face_yuan"].tolist(),
            [100_000.0, 300_000.0],
        )
        self.assertAlmostEqual(
            float(out.iloc[-1]["cumulative_conversion_ratio"]),
            0.003,
        )
        self.assertTrue(
            out["availability_rule"].eq(AVAILABILITY_RULE).all()
        )
        self.assertTrue(out["source_file_sha256"].eq(digest).all())

    def test_rejects_nonmonotonic_cumulative_amount(self):
        rows = _rows()
        rows[1]["累计转股债券面额(百元)"] = "500"
        payload = _workbook_bytes(rows)

        with self.assertRaisesRegex(ValueError, "non-monotonic"):
            normalize_szse_conversion_xlsx(
                payload,
                source_file_sha256="abc",
                fetched_at="2026-07-28T12:00:00+08:00",
            )

    def test_rejects_daily_cumulative_mismatch(self):
        rows = _rows()
        rows[1]["当日转股债券面额(百元)"] = "1,500"
        payload = _workbook_bytes(rows)

        with self.assertRaisesRegex(ValueError, "does not reconcile"):
            normalize_szse_conversion_xlsx(
                payload,
                source_file_sha256="abc",
                fetched_at="2026-07-28T12:00:00+08:00",
            )

    def test_rejects_duplicate_code_date(self):
        rows = _rows()
        rows.append(dict(rows[-1]))
        payload = _workbook_bytes(rows)

        with self.assertRaisesRegex(ValueError, "code-date duplicates"):
            normalize_szse_conversion_xlsx(
                payload,
                source_file_sha256="abc",
                fetched_at="2026-07-28T12:00:00+08:00",
            )


class _FakeResponse:
    def __init__(self, payload: bytes):
        self.content = payload

    def raise_for_status(self):
        return None


class _FakeSession:
    def __init__(self, payload: bytes):
        self.payload = payload
        self.calls = []

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        return _FakeResponse(self.payload)


class SzseConversionStorageTest(unittest.TestCase):
    def test_retains_raw_hash_and_writes_audit_metadata(self):
        payload = _workbook_bytes(_rows())
        digest = hashlib.sha256(payload).hexdigest()
        session = _FakeSession(payload)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            output = root / "normalized.csv"
            metadata_path = root / "metadata.json"
            raw_dir = root / "raw"

            normalized, metadata = fetch_and_store(
                output_path=output,
                metadata_path=metadata_path,
                raw_dir=raw_dir,
                session=session,
            )

            self.assertEqual(len(session.calls), 1)
            self.assertEqual(len(normalized), 2)
            self.assertTrue(output.exists())
            self.assertEqual(metadata["source_file_sha256"], digest)
            self.assertEqual(metadata["row_count"], 2)
            self.assertEqual(metadata["unique_bond_count"], 1)
            raw_path = Path(metadata["raw_path"])
            self.assertTrue(raw_path.exists())
            self.assertEqual(hashlib.sha256(raw_path.read_bytes()).hexdigest(), digest)
            stored = json.loads(metadata_path.read_text(encoding="utf-8"))
            self.assertEqual(stored["availability_rule"], AVAILABILITY_RULE)


if __name__ == "__main__":
    unittest.main()
