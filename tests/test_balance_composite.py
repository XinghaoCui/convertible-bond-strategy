from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

from src.data.build_balance_composite import (
    _audit_binding_checks,
    _quarantine_values_are_explicit,
    _quarantine_fingerprint,
    _validate_observation_identities,
    append_direct_exchange_supplement,
    assemble_composite_factor_input,
    audit_activity_denominator,
    build_balance_composite,
    derive_legacy_quarterly_events,
    reconcile_quarterly_sources,
)
from src.data.fetch_balance_history import OBSERVATION_COLUMNS
from src.data.fetch_balance_history import PARSE_VERSION


def _legacy_row(
    code: str,
    query_date: str,
    effective_date: str,
    available_date: str,
    balance: float,
) -> dict:
    return {
        "query_date": query_date,
        "balance_effective_through": effective_date,
        "available_date": available_date,
        "bond_code": code,
        "bond_name": "测试转债",
        "stock_code": "000001",
        "issue_size_yuan": 1_000_000_000.0,
        "outstanding_balance_yuan": balance,
        "source_file_sha256": "a" * 64,
    }


def _event(code: str, date: str, balance: float, source_id: str) -> dict:
    row = {column: "" for column in OBSERVATION_COLUMNS}
    row.update({
        "source": "CNINFO",
        "source_announcement_id": source_id,
        "bond_code": code,
        "effective_date": date,
        "first_public_at": (
            pd.Timestamp(date) + pd.Timedelta(days=2)
        ).strftime("%Y-%m-%d 00:00:00"),
        "outstanding_balance": balance,
        "outstanding_balance_yuan": balance,
        "revision_version": "1",
        "parse_status": "PARSED",
        "parse_version": PARSE_VERSION,
        "pdf_sha256": "a" * 64,
    })
    return row


class LegacyQuarterlyEventsTest(unittest.TestCase):
    def test_keeps_only_last_official_snapshot_in_each_quarter(self):
        daily = pd.DataFrame([
            _legacy_row(
                "123001", "2018-09-03", "2018-08-31", "2018-09-04",
                900_000_000.0,
            ),
            _legacy_row(
                "123001", "2018-10-08", "2018-09-28", "2018-10-09",
                800_000_000.0,
            ),
            _legacy_row(
                "123001", "2019-01-02", "2018-12-28", "2019-01-03",
                700_000_000.0,
            ),
        ])

        out = derive_legacy_quarterly_events(daily)

        self.assertEqual(len(out), 2)
        first = out.sort_values("effective_date").iloc[0]
        self.assertEqual(first["effective_date"], "2018-09-28")
        self.assertEqual(float(first["outstanding_balance_yuan"]), 800_000_000.0)
        self.assertEqual(first["first_public_at"], "2018-10-08 23:59:59")
        self.assertEqual(
            first["availability_rule"],
            "NEXT_TRADING_DAY_AFTER_QUERY_DATE",
        )

    def test_rejects_nonforward_availability(self):
        daily = pd.DataFrame([
            _legacy_row(
                "123001", "2018-10-08", "2018-09-28", "2018-10-08",
                800_000_000.0,
            )
        ])

        with self.assertRaisesRegex(ValueError, "publication timing"):
            derive_legacy_quarterly_events(daily)


class QuarterlySourceReconciliationTest(unittest.TestCase):
    def test_matches_sources_by_bond_quarter_not_exact_calendar_date(self):
        legacy = pd.DataFrame([
            _event("123001", "2018-09-28", 800_000_000.0, "legacy-a")
        ])
        cninfo = pd.DataFrame([
            _event("123001", "2018-09-30", 800_000_000.0, "cninfo-a")
        ])

        audit = reconcile_quarterly_sources(
            legacy,
            cninfo,
            minimum_pairs=1,
        )

        self.assertTrue(audit["gate_pass"])
        self.assertEqual(audit["exact_match_count"], 1)
        self.assertEqual(audit["exact_match_rate"], 1.0)


class CompositeAssemblyTest(unittest.TestCase):
    def test_quarantine_fingerprint_detects_same_count_different_identity(self):
        left = pd.DataFrame([{
            **_event("123001", "2018-09-30", 800_000_000.0, "a"),
            "quarantined": True,
        }])
        right = pd.DataFrame([{
            **_event("123002", "2018-09-30", 800_000_000.0, "b"),
            "quarantined": True,
        }])

        self.assertEqual(
            _quarantine_fingerprint(left)["rows"],
            _quarantine_fingerprint(right)["rows"],
        )
        self.assertNotEqual(
            _quarantine_fingerprint(left)["sha256"],
            _quarantine_fingerprint(right)["sha256"],
        )

    def test_observation_identity_allows_cross_source_id_but_rejects_blank(self):
        left = _event("123001", "2018-09-30", 800_000_000.0, "same")
        right = _event("123002", "2018-09-30", 700_000_000.0, "same")
        right["source"] = "SZSE"
        _validate_observation_identities(
            pd.DataFrame([left, right]), "test"
        )
        left["source_announcement_id"] = ""
        with self.assertRaisesRegex(ValueError, "blank"):
            _validate_observation_identities(pd.DataFrame([left]), "test")

    def test_adds_only_missing_historical_bonds_and_preserves_quarantine(self):
        cninfo = pd.DataFrame([
            {
                **_event("123001", "2018-09-30", 800_000_000.0, "cninfo-a"),
                "quarantined": True,
                "quarantine_reason": "test",
                "quarantine_related_interval_ids": "i-1",
            }
        ])
        legacy = pd.DataFrame([
            _event("123001", "2018-09-28", 800_000_000.0, "legacy-a"),
            _event("123002", "2018-09-28", 700_000_000.0, "legacy-b"),
            _event("123003", "2018-09-28", 600_000_000.0, "legacy-c"),
        ])

        supplement, composite, summary = assemble_composite_factor_input(
            cninfo,
            legacy,
            historical_codes={"123001", "123002"},
        )

        self.assertEqual(
            set(supplement["bond_code"]), {"123001", "123002"}
        )
        self.assertEqual(set(composite["bond_code"]), {"123001", "123002"})
        self.assertEqual(summary["legacy_supplement_bonds"], 2)
        self.assertEqual(summary["quarantined_rows_preserved"], 1)
        added = supplement.loc[supplement["bond_code"].eq("123001")].iloc[0]
        self.assertFalse(bool(added["quarantined"]))

    def test_identity_conflict_normalises_equivalent_date_formats(self):
        left = _event("123001", "2024-03-31", 800_000_000.0, "same")
        right = _event("123001", "2024/03/31", 700_000_000.0, "same")

        with self.assertRaisesRegex(ValueError, "conflicting balances"):
            _validate_observation_identities(
                pd.DataFrame([left, right]), "test"
            )

    def test_unknown_quarantine_value_is_not_explicit(self):
        frame = pd.DataFrame([{
            **_event("123001", "2024-03-31", 800_000_000.0, "a"),
            "quarantined": "UNKNOWN",
        }])

        self.assertFalse(_quarantine_values_are_explicit(frame))

    def test_independent_activity_denominator_keeps_missing_and_bad_files(self):
        universe = pd.DataFrame([
            {
                "bond_code": "123001", "list_date": "2020-01-01",
                "conv_start_date": "2020-07-01",
            },
            {
                "bond_code": "123002", "list_date": "2020-01-01",
                "conv_start_date": "2020-07-01",
            },
        ])
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            pd.DataFrame([{
                "date": "2020-01-02", "close": 100.0,
            }]).to_csv(root / "123001.csv", index=False)
            missing = audit_activity_denominator(
                universe, daily_dir=root, as_of="2024-01-01"
            )
            pd.DataFrame([{
                "date": "not-a-date", "close": -1,
            }]).to_csv(root / "123002.csv", index=False)
            invalid = audit_activity_denominator(
                universe, daily_dir=root, as_of="2024-01-01"
            )

        self.assertEqual(
            missing["missing_historical_daily_file_codes"], ["123002"]
        )
        self.assertFalse(missing["gate_pass"])
        self.assertEqual(
            invalid["invalid_historical_daily_file_codes"], ["123002"]
        )
        self.assertFalse(invalid["gate_pass"])

    def test_unknown_market_dates_do_not_shrink_activity_denominator(self):
        universe = pd.DataFrame([{
            "bond_code": "123009", "list_date": "",
            "conv_start_date": "",
        }])
        with TemporaryDirectory() as tmp:
            result = audit_activity_denominator(
                universe, daily_dir=Path(tmp), as_of="2024-01-01"
            )

        self.assertEqual(result["expected_historical_daily_bonds"], 1)
        self.assertEqual(
            result["missing_historical_daily_file_codes"], ["123009"]
        )
        self.assertFalse(result["gate_pass"])

    def test_stale_upstream_versions_and_hashes_fail_binding(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = {
                name: root / f"{name}.csv"
                for name in (
                    "legacy", "cninfo", "universe", "cninfo_raw",
                    "cninfo_clean", "conversion", "manifest", "benchmark",
                    "anomaly_input",
                )
            }
            for path in paths.values():
                path.write_text("x\n", encoding="utf-8")
            checks, _ = _audit_binding_checks(
                legacy_audit={
                    "audit_version": "OLD", "source_version": "OLD",
                    "gate_pass": True, "outputs_published": True,
                    "input_fingerprint": {}, "output_fingerprint": {},
                },
                cninfo_audit={
                    "audit_version": "OLD", "parse_version": "OLD",
                    "as_of": "2026-08-03", "research_gate_pass": True,
                    "outputs_published": True,
                    "input_fingerprint": {}, "output_fingerprint": {},
                },
                anomaly_audit={
                    "audit_version": "OLD", "data_gate_pass": True,
                    "outputs_published": True,
                    "input_fingerprint": {}, "output_fingerprint": {},
                },
                direct_audit={
                    "audit_version": "OLD", "query_version": "OLD",
                    "parse_version": "OLD", "start_date": "2018-09-04",
                    "end_date": "2026-08-03", "target_bonds": 0,
                    "target_issuers": 0, "data_gate_pass": True,
                    "input_fingerprint": {},
                },
                legacy_path=paths["legacy"],
                cninfo_factor_input_path=paths["cninfo"],
                universe_path=paths["universe"],
                daily_dir=root,
                cninfo_observations_path=paths["cninfo_raw"],
                cninfo_clean_observations_path=paths["cninfo_clean"],
                szse_conversion_path=paths["conversion"],
                legacy_manifest_path=paths["manifest"],
                legacy_benchmark_path=paths["benchmark"],
                direct_fingerprints={
                    "targets_sha256": "x", "metadata_sha256": "x",
                    "query_status_sha256": "x", "observations_sha256": "x",
                },
                direct_targets=pd.DataFrame(
                    columns=["source", "stock_code", "bond_code"]
                ),
                as_of="2026-08-03",
                panel_start="2018-09-04",
                anomaly_input_paths=[paths["anomaly_input"]],
            )

        self.assertFalse(checks["legacy_audit_version"])
        self.assertFalse(checks["cninfo_audit_version"])
        self.assertFalse(checks["anomaly_audit_version"])
        self.assertFalse(checks["direct_audit_version"])
        self.assertFalse(all(checks.values()))

    def test_failed_build_preserves_all_formal_outputs(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            outputs = {
                "quarterly_path": root / "quarterly.csv",
                "supplement_path": root / "supplement.csv",
                "direct_supplement_path": root / "direct.csv",
                "composite_path": root / "composite.csv",
            }
            sentinel = b"formal-approved-sentinel\n"
            for path in outputs.values():
                path.write_bytes(sentinel)
            audit_path = root / "audit.json"

            result = build_balance_composite(
                legacy_path=root / "missing_legacy.csv",
                cninfo_factor_input_path=root / "missing_cninfo.csv",
                universe_path=root / "missing_universe.csv",
                legacy_audit_path=root / "missing_legacy_audit.json",
                cninfo_coverage_path=root / "missing_cninfo_audit.json",
                direct_observations_path=root / "missing_direct.csv",
                direct_metadata_path=root / "missing_metadata.csv",
                direct_status_path=root / "missing_status.csv",
                direct_audit_path=root / "missing_direct_audit.json",
                anomaly_audit_path=root / "missing_anomaly_audit.json",
                daily_dir=root / "daily",
                audit_path=audit_path,
                **outputs,
            )

            preserved = [
                path.read_bytes() == sentinel for path in outputs.values()
            ]

        self.assertFalse(result["data_gate_pass"])
        self.assertFalse(result["outputs_published"])
        self.assertTrue(all(preserved))
        self.assertIn("FileNotFoundError", result["fatal_error"])

    def test_direct_supplement_requires_exact_parsed_missing_bond_code(self):
        base = pd.DataFrame([{
            **_event("113001", "2020-03-31", 800_000_000.0, "cninfo-a"),
            "quarantined": False,
            "quarantine_reason": "",
            "quarantine_related_interval_ids": "",
            "research_selection_reason": "CNINFO",
        }])
        parsed_missing = _event(
            "113002", "2020-06-30", 700_000_000.0, "sse-new"
        )
        parsed_missing["source"] = "SSE"
        same_issuer_old_bond = _event(
            "113003", "2020-06-30", 600_000_000.0, "sse-old"
        )
        same_issuer_old_bond["source"] = "SSE"
        review = _event(
            "113004", "2020-06-30", 500_000_000.0, "sse-review"
        )
        review["source"] = "SSE"
        review["parse_status"] = "REVIEW_IDENTITY"
        direct = pd.DataFrame([
            parsed_missing,
            same_issuer_old_bond,
            review,
        ])

        supplement, combined, summary = append_direct_exchange_supplement(
            base,
            direct,
            historical_codes={"113001", "113002", "113004"},
        )

        self.assertEqual(set(supplement["bond_code"]), {"113002"})
        self.assertEqual(set(combined["bond_code"]), {"113001", "113002"})
        self.assertEqual(summary["direct_supplement_bonds"], 1)
        self.assertEqual(summary["direct_supplement_codes"], ["113002"])
        added = supplement.iloc[0]
        self.assertFalse(bool(added["quarantined"]))
        self.assertIn("DIRECT_EXCHANGE_PARSED", added["research_selection_reason"])


if __name__ == "__main__":
    unittest.main()
