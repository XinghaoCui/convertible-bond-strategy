from __future__ import annotations

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src.data.terminal_cash_date_resolutions import (
    RESOLUTION_COLUMNS,
    SPECS,
    build_resolution_frame,
    load_resolutions,
    run,
    validate_resolution_frame,
)


class TerminalCashDateResolutionTest(unittest.TestCase):
    def _pdfs(self) -> dict[str, bytes]:
        spec = SPECS[0]
        accepted_text = " ".join(spec.accepted_required_fragments)
        conflicting_text = " ".join(spec.conflicting_required_fragments)
        return {
            spec.accepted_pdf_url: b"%PDF-accepted",
            spec.conflicting_pdf_url: b"%PDF-conflicting",
            "accepted_text": accepted_text,
            "conflicting_text": conflicting_text,
        }

    def test_real_frozen_spec_has_distinct_hash_bound_sources(self):
        spec = SPECS[0]
        self.assertEqual(spec.bond_code, "113020")
        self.assertEqual(spec.resolved_value, "2020-11-27")
        self.assertNotEqual(spec.accepted_pdf_sha256, spec.conflicting_pdf_sha256)
        self.assertNotEqual(spec.accepted_event_id, spec.conflicting_event_id)

    def test_hash_mismatch_fails_closed(self):
        with self.assertRaisesRegex(RuntimeError, "PDF hash mismatch"):
            build_resolution_frame(downloader=lambda _url: b"%PDF-tampered")

    def test_missing_fragment_fails_closed_after_hash_contract(self):
        spec = SPECS[0]
        data = b"%PDF-fixed"
        changed = spec.__class__(
            **{
                **spec.__dict__,
                "accepted_pdf_sha256": hashlib.sha256(data).hexdigest(),
                "accepted_text_sha256": hashlib.sha256(b"").hexdigest(),
            }
        )
        with patch(
            "src.data.terminal_cash_date_resolutions.SPECS", (changed,)
        ), patch(
            "src.data.terminal_cash_date_resolutions.text_from_pdf_bytes",
            return_value="",
        ):
            with self.assertRaisesRegex(RuntimeError, "fragment missing"):
                build_resolution_frame(downloader=lambda _url: data)

    def test_contract_change_is_rejected(self):
        spec = SPECS[0]
        row = {column: "" for column in RESOLUTION_COLUMNS}
        row.update({
            "resolution_id": spec.resolution_id,
            "bond_code": spec.bond_code,
            "resolution_field": "payment_date",
            "resolved_value": "2020-12-27",
            "accepted_event_id": spec.accepted_event_id,
            "accepted_pdf_url": spec.accepted_pdf_url,
            "accepted_pdf_sha256": spec.accepted_pdf_sha256,
            "accepted_observed_value": spec.accepted_observed_value,
            "accepted_text_sha256": spec.accepted_text_sha256,
            "conflicting_event_id": spec.conflicting_event_id,
            "conflicting_pdf_url": spec.conflicting_pdf_url,
            "conflicting_pdf_sha256": spec.conflicting_pdf_sha256,
            "conflicting_observed_value": spec.conflicting_observed_value,
            "conflicting_text_sha256": spec.conflicting_text_sha256,
            "resolution_reason": spec.resolution_reason,
            "parser_version": "terminal_cash_date_resolution_v1",
            "verification_state": "VERIFIED_TERMINAL_PAYMENT_DATE_RESOLUTION",
        })
        with self.assertRaisesRegex(RuntimeError, "contract changed"):
            validate_resolution_frame(pd.DataFrame([row]))

    def test_manifest_and_output_are_bound(self):
        spec = SPECS[0]
        accepted = b"%PDF-accepted"
        conflicting = b"%PDF-conflicting"
        altered = spec.__class__(
            **{
                **spec.__dict__,
                "accepted_pdf_sha256": hashlib.sha256(accepted).hexdigest(),
                "conflicting_pdf_sha256": hashlib.sha256(conflicting).hexdigest(),
                "accepted_text_sha256": hashlib.sha256(b"accepted").hexdigest(),
                "conflicting_text_sha256": hashlib.sha256(b"conflicting").hexdigest(),
                "accepted_required_fragments": ("accepted",),
                "conflicting_required_fragments": ("conflicting",),
            }
        )

        def downloader(url: str) -> bytes:
            return accepted if url == altered.accepted_pdf_url else conflicting

        def text_from_bytes(data: bytes) -> str:
            return "accepted" if data == accepted else "conflicting"

        with tempfile.TemporaryDirectory() as temporary, patch(
            "src.data.terminal_cash_date_resolutions.SPECS", (altered,)
        ), patch(
            "src.data.terminal_cash_date_resolutions.text_from_pdf_bytes",
            side_effect=text_from_bytes,
        ):
            root = Path(temporary)
            output = root / "resolutions.csv"
            manifest = root / "resolutions.json"
            run(
                output_path=output,
                manifest_path=manifest,
                downloader=downloader,
                generated_at="2026-08-10T20:00:00+08:00",
            )
            loaded = load_resolutions(output, manifest, required=True)
            self.assertEqual(len(loaded), 1)
            output.write_text("tampered\n", encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "hash mismatch"):
                load_resolutions(output, manifest, required=True)

    def test_manifest_resolution_ids_must_be_a_string_list(self):
        spec = SPECS[0]
        accepted = b"%PDF-accepted"
        conflicting = b"%PDF-conflicting"
        altered = spec.__class__(
            **{
                **spec.__dict__,
                "accepted_pdf_sha256": hashlib.sha256(accepted).hexdigest(),
                "conflicting_pdf_sha256": hashlib.sha256(conflicting).hexdigest(),
                "accepted_text_sha256": hashlib.sha256(b"accepted").hexdigest(),
                "conflicting_text_sha256": hashlib.sha256(b"conflicting").hexdigest(),
                "accepted_required_fragments": ("accepted",),
                "conflicting_required_fragments": ("conflicting",),
            }
        )

        def downloader(url: str) -> bytes:
            return accepted if url == altered.accepted_pdf_url else conflicting

        def text_from_bytes(data: bytes) -> str:
            return "accepted" if data == accepted else "conflicting"

        with tempfile.TemporaryDirectory() as temporary, patch(
            "src.data.terminal_cash_date_resolutions.SPECS", (altered,)
        ), patch(
            "src.data.terminal_cash_date_resolutions.text_from_pdf_bytes",
            side_effect=text_from_bytes,
        ):
            root = Path(temporary)
            output = root / "resolutions.csv"
            manifest = root / "resolutions.json"
            run(
                output_path=output,
                manifest_path=manifest,
                downloader=downloader,
                generated_at="2026-08-10T20:00:00+08:00",
            )
            metadata = json.loads(manifest.read_text(encoding="utf-8"))
            metadata["resolution_ids"] = spec.resolution_id
            manifest.write_text(
                json.dumps(metadata, ensure_ascii=False), encoding="utf-8"
            )

            with self.assertRaisesRegex(RuntimeError, "identity set is invalid"):
                load_resolutions(output, manifest, required=True)


if __name__ == "__main__":
    unittest.main()
