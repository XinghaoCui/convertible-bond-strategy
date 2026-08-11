from __future__ import annotations

import hashlib
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import pandas as pd

from src.data.fetch_exchange_balance_history import (
    METADATA_COLUMNS,
    QUERY_CONTRACT_SHA256,
    QUERY_VERSION,
    QUERY_STATUS_COLUMNS,
    SSE_CACHE_VERSION,
    _load_pre_direct_coverage,
    _dedupe_sse_records,
    _document_is_current,
    _discovery_manifest_sha256,
    _merge_discovered_metadata,
    _normalise_records,
    _query_sse_issuer,
    _query_sse_range,
    _query_sse_market,
    _query_szse_issuer,
    _sse_records_sha256,
    _sse_download_candidates,
    discover,
    classify_missing_targets,
    audit,
    is_direct_balance_title,
    parse_documents,
)
from src.data.fetch_balance_history import OBSERVATION_COLUMNS, PARSE_VERSION


def _event_for_exchange_test(
    source: str,
    stock_code: str,
    bond_code: str,
    parse_status: str,
) -> dict:
    return {
        "source": source,
        "source_stock_code": stock_code,
        "bond_code": bond_code,
        "parse_status": parse_status,
    }


def _bind_status_provenance(
    statuses: pd.DataFrame,
    metadata: pd.DataFrame,
    *,
    sse_manifest: str = "test-sse-cache",
) -> pd.DataFrame:
    out = statuses.copy().astype(object)
    for index, row in out.iterrows():
        source = str(row["source"])
        stock_code = str(row["stock_code"]).zfill(6)
        issuer_metadata = metadata.loc[
            metadata["source"].eq(source)
            & metadata["source_stock_code"].astype(str).str.zfill(6).eq(
                stock_code
            )
        ]
        out.at[index, "query_contract_sha256"] = QUERY_CONTRACT_SHA256
        out.at[index, "result_manifest_sha256"] = (
            _discovery_manifest_sha256(issuer_metadata)
        )
        if source == "SSE":
            out.at[index, "cache_version"] = SSE_CACHE_VERSION
            out.at[index, "cache_manifest_sha256"] = sse_manifest
        else:
            out.at[index, "cache_version"] = "NO_PERSISTED_RESPONSE_V1"
            out.at[index, "cache_manifest_sha256"] = ""
    return out


class TargetedExchangeQueryTest(unittest.TestCase):
    def test_audit_accepts_an_empty_direct_target_set(self):
        with TemporaryDirectory() as tmp:
            result = audit(
                pd.DataFrame(columns=[
                    "bond_code", "source", "stock_code",
                ]),
                pd.DataFrame(columns=METADATA_COLUMNS),
                pd.DataFrame(columns=QUERY_STATUS_COLUMNS),
                pd.DataFrame(columns=[
                    "source", "source_announcement_id", "source_stock_code",
                    "bond_code", "parse_status",
                ]),
                path=Path(tmp) / "audit.json",
                missing_path=Path(tmp) / "missing.csv",
                start_date="2018-09-04", as_of="2026-08-03",
            )

        self.assertTrue(result["query_gate_pass"])
        self.assertTrue(result["data_gate_pass"])
        self.assertEqual(result["target_bonds"], 0)
        self.assertEqual(result["target_issuers"], 0)

    def test_document_resume_requires_current_parser_and_matching_file_hash(self):
        payload = b"%PDF-1.4\nvalidated"
        digest = hashlib.sha256(payload).hexdigest()
        metadata = pd.Series({
            "source": "SSE", "source_announcement_id": "x:a.pdf",
            "download_status": "PARSED", "pdf_sha256": digest,
        })
        observation = pd.DataFrame([{
            "source": "SSE", "source_announcement_id": "x:a.pdf",
            "parse_version": PARSE_VERSION, "pdf_sha256": digest,
        }])
        with TemporaryDirectory() as tmp:
            pdf = Path(tmp) / "SSE_x_a.pdf.pdf"
            pdf.write_bytes(payload)
            self.assertTrue(_document_is_current(
                metadata, observation, Path(tmp)
            ))
            pdf.write_bytes(b"%PDF-1.4\ntampered")
            self.assertFalse(_document_is_current(
                metadata, observation, Path(tmp)
            ))
            pdf.write_bytes(payload)
            observation.loc[0, "parse_version"] = "balance_pdf_old"
            self.assertFalse(_document_is_current(
                metadata, observation, Path(tmp)
            ))

    def test_unhashed_local_pdf_is_evidence_only_and_redownloaded(self):
        old_payload = b"%PDF-1.4\nuntrusted-local-copy"
        fresh_payload = b"%PDF-1.4\nofficial-redownload"
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            metadata_path = root / "metadata.csv"
            observations_path = root / "observations.csv"
            pdf_dir = root / "pdf"
            pdf_dir.mkdir()
            row = {column: "" for column in METADATA_COLUMNS}
            row.update({
                "source": "SSE",
                "source_announcement_id": "x",
                "source_stock_code": "600001",
                "announcement_time": "2024-04-01 00:00:00",
                "announcement_date": "2024-04-01",
                "time_precision": "DATE_ONLY",
                "announcement_title": "可转债转股结果暨股份变动公告",
                "pdf_url": "https://example.invalid/x.pdf",
                "query_version": QUERY_VERSION,
            })
            pd.DataFrame([row], columns=METADATA_COLUMNS).to_csv(
                metadata_path, index=False
            )
            canonical = pdf_dir / "SSE_x.pdf"
            canonical.write_bytes(old_payload)

            with (
                patch(
                    "src.data.fetch_exchange_balance_history._download_pdf",
                    return_value=(fresh_payload, row["pdf_url"]),
                ) as download,
                patch(
                    "src.data.fetch_exchange_balance_history._extract_pdf_text",
                    return_value="",
                ),
                patch(
                    "src.data.fetch_exchange_balance_history."
                    "extract_balance_observations",
                    return_value=pd.DataFrame(columns=OBSERVATION_COLUMNS),
                ),
            ):
                metadata, _ = parse_documents(
                    metadata_path=metadata_path,
                    observations_path=observations_path,
                    pdf_dir=pdf_dir,
                    workers=1,
                )

            download.assert_called_once()
            self.assertEqual(canonical.read_bytes(), fresh_payload)
            self.assertEqual(metadata.iloc[0]["download_status"], "PARSED")
            evidence = list(pdf_dir.glob("SSE_x.unverified_*.pdf"))
            self.assertEqual(len(evidence), 1)
            self.assertEqual(evidence[0].read_bytes(), old_payload)

    def test_audit_fails_when_one_target_issuer_status_is_missing(self):
        targets = pd.DataFrame([
            {
                "bond_code": "113001", "bond_name": "甲", "source": "SSE",
                "stock_code": "600001", "conv_start_date": "2020-01-01",
                "last_trade_date": "",
            },
            {
                "bond_code": "113002", "bond_name": "乙", "source": "SSE",
                "stock_code": "600002", "conv_start_date": "2020-01-01",
                "last_trade_date": "",
            },
        ])
        statuses = pd.DataFrame([{
            "source": "SSE", "stock_code": "600001",
            "target_bond_hints": "113001", "start_date": "2018-09-04",
            "end_date": "2026-08-03", "query_version": QUERY_VERSION,
            "status": "SUCCESS_EMPTY", "response_total": 0,
            "accepted_announcements": 0, "request_count": 1,
            "completed_at": "2026-08-03T12:00:00+08:00", "error": "",
        }], columns=QUERY_STATUS_COLUMNS)
        empty_metadata = pd.DataFrame(columns=METADATA_COLUMNS)
        statuses = _bind_status_provenance(statuses, empty_metadata)
        with TemporaryDirectory() as tmp:
            result = audit(
                targets,
                empty_metadata,
                statuses,
                pd.DataFrame(columns=[
                    "source", "source_announcement_id", "source_stock_code",
                    "bond_code", "parse_status",
                ]),
                path=Path(tmp) / "audit.json",
                missing_path=Path(tmp) / "missing.csv",
                start_date="2018-09-04", as_of="2026-08-03",
                _sse_cache_manifest_override="test-sse-cache",
            )

        self.assertFalse(result["query_gate_pass"])
        self.assertFalse(result["data_gate_pass"])
        self.assertEqual(result["missing_issuer_status_keys"], ["SSE:600002"])

    def test_audit_blocks_discovered_but_unparsed_document(self):
        targets = pd.DataFrame([{
            "bond_code": "113001", "bond_name": "甲", "source": "SSE",
            "stock_code": "600001", "conv_start_date": "2020-01-01",
            "last_trade_date": "",
        }])
        status = pd.DataFrame([{
            "source": "SSE", "stock_code": "600001",
            "target_bond_hints": "113001", "start_date": "2018-09-04",
            "end_date": "2026-08-03", "query_version": QUERY_VERSION,
            "status": "SUCCESS", "response_total": 1,
            "accepted_announcements": 1, "request_count": 1,
            "completed_at": "2026-08-03T12:00:00+08:00", "error": "",
        }], columns=QUERY_STATUS_COLUMNS)
        metadata = pd.DataFrame([{
            **{column: "" for column in METADATA_COLUMNS},
            "source": "SSE", "source_announcement_id": "x:a.pdf",
            "source_stock_code": "600001", "query_version": QUERY_VERSION,
        }], columns=METADATA_COLUMNS)
        status = _bind_status_provenance(status, metadata)
        with TemporaryDirectory() as tmp:
            result = audit(
                targets, metadata, status,
                pd.DataFrame(columns=[
                    "source", "source_announcement_id", "source_stock_code",
                    "bond_code", "parse_status",
                ]),
                path=Path(tmp) / "audit.json",
                missing_path=Path(tmp) / "missing.csv",
                start_date="2018-09-04", as_of="2026-08-03",
                _sse_cache_manifest_override="test-sse-cache",
            )

        self.assertTrue(result["query_gate_pass"])
        self.assertFalse(result["data_gate_pass"])
        self.assertEqual(result["pending_document_count"], 1)
        self.assertEqual(
            result["missing_target_classification_counts"],
            {"PENDING_DOCUMENT_PROCESSING": 1},
        )

    def test_audit_blocks_current_review_observation(self):
        payload = b"%PDF-1.4\nreview"
        digest = hashlib.sha256(payload).hexdigest()
        targets = pd.DataFrame([{
            "bond_code": "113001", "bond_name": "甲", "source": "SSE",
            "stock_code": "600001", "conv_start_date": "2020-01-01",
            "last_trade_date": "",
        }])
        statuses = pd.DataFrame([{
            "source": "SSE", "stock_code": "600001",
            "target_bond_hints": "113001", "start_date": "2018-09-04",
            "end_date": "2026-08-03", "query_version": QUERY_VERSION,
            "status": "SUCCESS", "response_total": 1,
            "accepted_announcements": 1, "request_count": 1,
            "completed_at": "2026-08-03T12:00:00+08:00", "error": "",
        }], columns=QUERY_STATUS_COLUMNS)
        metadata_row = {column: "" for column in METADATA_COLUMNS}
        metadata_row.update({
            "source": "SSE", "source_announcement_id": "x:a.pdf",
            "source_stock_code": "600001", "query_version": QUERY_VERSION,
            "download_status": "PARSED", "pdf_sha256": digest,
        })
        metadata_frame = pd.DataFrame(
            [metadata_row], columns=METADATA_COLUMNS
        )
        statuses = _bind_status_provenance(statuses, metadata_frame)
        observation = {column: "" for column in OBSERVATION_COLUMNS}
        observation.update({
            "source": "SSE", "source_announcement_id": "x:a.pdf",
            "source_stock_code": "600001", "bond_code": "113001",
            "effective_date": "2024-03-31",
            "first_public_at": "2024-04-01 00:00:00",
            "outstanding_balance_yuan": 100_000_000.0,
            "revision_version": "1", "parse_status": "REVIEW_PARSE",
            "parse_version": PARSE_VERSION, "pdf_sha256": digest,
        })
        with TemporaryDirectory() as tmp:
            pdf_dir = Path(tmp) / "pdf"
            pdf_dir.mkdir()
            (pdf_dir / "SSE_x_a.pdf.pdf").write_bytes(payload)
            results = []
            for review_status in (
                "REVIEW_PARSE", "REVIEW_IDENTITY", "REVIEW_CONFLICT"
            ):
                review_observation = dict(observation)
                review_observation["parse_status"] = review_status
                results.append(audit(
                    targets,
                    metadata_frame,
                    statuses,
                    pd.DataFrame(
                        [review_observation], columns=OBSERVATION_COLUMNS
                    ),
                    path=Path(tmp) / f"audit_{review_status}.json",
                    missing_path=Path(tmp) / f"missing_{review_status}.csv",
                    pdf_dir=pdf_dir,
                    start_date="2018-09-04", as_of="2026-08-03",
                    _sse_cache_manifest_override="test-sse-cache",
                ))

        for result in results:
            self.assertTrue(result["query_gate_pass"])
            self.assertEqual(result["pending_document_count"], 0)
            self.assertEqual(result["unresolved_observation_count"], 1)
            self.assertFalse(result["data_gate_pass"])

    def test_orphan_observation_cannot_count_as_current_target_history(self):
        targets = pd.DataFrame([{
            "bond_code": "113001", "bond_name": "甲", "source": "SSE",
            "stock_code": "600001", "conv_start_date": "2020-01-01",
            "last_trade_date": "",
        }])
        statuses = pd.DataFrame([{
            "source": "SSE", "stock_code": "600001",
            "target_bond_hints": "113001", "start_date": "2018-09-04",
            "end_date": "2026-08-03", "query_version": QUERY_VERSION,
            "status": "SUCCESS_EMPTY", "response_total": 0,
            "accepted_announcements": 0, "request_count": 1,
            "completed_at": "2026-08-03T12:00:00+08:00", "error": "",
        }], columns=QUERY_STATUS_COLUMNS)
        empty_metadata = pd.DataFrame(columns=METADATA_COLUMNS)
        statuses = _bind_status_provenance(statuses, empty_metadata)
        observation = {column: "" for column in OBSERVATION_COLUMNS}
        observation.update({
            "source": "SSE", "source_announcement_id": "old",
            "source_stock_code": "600001", "bond_code": "113001",
            "parse_status": "PARSED", "parse_version": PARSE_VERSION,
            "pdf_sha256": "a" * 64,
        })
        with TemporaryDirectory() as tmp:
            result = audit(
                targets, empty_metadata, statuses,
                pd.DataFrame([observation], columns=OBSERVATION_COLUMNS),
                path=Path(tmp) / "audit.json",
                missing_path=Path(tmp) / "missing.csv",
                pdf_dir=Path(tmp),
                start_date="2018-09-04", as_of="2026-08-03",
                _sse_cache_manifest_override="test-sse-cache",
            )

        self.assertEqual(result["parsed_target_bonds"], 0)
        self.assertEqual(result["still_missing_target_codes"], ["113001"])
        self.assertEqual(
            result["observation_linkage"]["orphan_observation_rows"], 1
        )
        self.assertFalse(result["data_gate_pass"])
        self.assertEqual(result["blocking_missing_target_count"], 1)
        self.assertEqual(
            result["blocking_missing_targets"][0]["classification"],
            "BLOCKED_OFFICIAL_QUERY_EMPTY",
        )

    def test_structurally_invalid_parsed_observation_cannot_pass(self):
        payload = b"%PDF-1.4\ninvalid-structure"
        digest = hashlib.sha256(payload).hexdigest()
        targets = pd.DataFrame([{
            "bond_code": "113001", "bond_name": "甲", "source": "SSE",
            "stock_code": "600001", "conv_start_date": "2020-01-01",
            "last_trade_date": "",
        }])
        status = pd.DataFrame([{
            "source": "SSE", "stock_code": "600001",
            "target_bond_hints": "113001", "start_date": "2018-09-04",
            "end_date": "2026-08-03", "query_version": QUERY_VERSION,
            "status": "SUCCESS", "response_total": 1,
            "accepted_announcements": 1, "request_count": 1,
            "completed_at": "2026-08-03T12:00:00+08:00", "error": "",
        }], columns=QUERY_STATUS_COLUMNS)
        metadata = {column: "" for column in METADATA_COLUMNS}
        metadata.update({
            "source": "SSE", "source_announcement_id": "x:a.pdf",
            "source_stock_code": "600001", "query_version": QUERY_VERSION,
            "download_status": "PARSED", "pdf_sha256": digest,
        })
        metadata_frame = pd.DataFrame([metadata], columns=METADATA_COLUMNS)
        status = _bind_status_provenance(status, metadata_frame)
        observation = {column: "" for column in OBSERVATION_COLUMNS}
        observation.update({
            "source": "SSE", "source_announcement_id": "x:a.pdf",
            "source_stock_code": "600001", "bond_code": "113001",
            "parse_status": "PARSED", "parse_version": PARSE_VERSION,
            "pdf_sha256": digest,
        })
        with TemporaryDirectory() as tmp:
            pdf_dir = Path(tmp) / "pdf"
            pdf_dir.mkdir()
            (pdf_dir / "SSE_x_a.pdf.pdf").write_bytes(payload)
            result = audit(
                targets,
                metadata_frame,
                status,
                pd.DataFrame([observation], columns=OBSERVATION_COLUMNS),
                path=Path(tmp) / "audit.json",
                missing_path=Path(tmp) / "missing.csv",
                pdf_dir=pdf_dir,
                start_date="2018-09-04", as_of="2026-08-03",
                _sse_cache_manifest_override="test-sse-cache",
            )

        self.assertFalse(result["data_gate_pass"])
        self.assertEqual(result["parsed_target_bonds"], 0)
        self.assertEqual(
            result["observation_linkage"][
                "invalid_structure_observation_rows"
            ],
            1,
        )

    def test_missing_classification_is_structured_when_nothing_is_missing(self):
        targets = pd.DataFrame([{
            "bond_code": "113001", "bond_name": "甲", "source": "SSE",
            "stock_code": "600001", "conv_start_date": "2020-01-01",
            "last_trade_date": "",
        }])
        observations = pd.DataFrame([{
            "source": "SSE", "source_stock_code": "600001",
            "bond_code": "113001", "parse_status": "PARSED",
        }])

        out = classify_missing_targets(
            targets, pd.DataFrame(columns=QUERY_STATUS_COLUMNS),
            observations, as_of="2026-08-03",
        )

        self.assertTrue(out.empty)
        self.assertIn("bond_code", out.columns)
    def test_missing_targets_are_classified_without_cross_bond_mapping(self):
        targets = pd.DataFrame([
            {
                "bond_code": "118001", "bond_name": "新券", "source": "SSE",
                "stock_code": "688001", "conv_start_date": "2026-07-20",
                "last_trade_date": "",
            },
            {
                "bond_code": "113002", "bond_name": "短券", "source": "SSE",
                "stock_code": "600002", "conv_start_date": "2021-01-15",
                "last_trade_date": "2021-03-05",
            },
            {
                "bond_code": "113003", "bond_name": "换代券", "source": "SSE",
                "stock_code": "600003", "conv_start_date": "2021-01-15",
                "last_trade_date": "2022-01-01",
            },
        ])
        statuses = pd.DataFrame([
            {
                "source": "SSE", "stock_code": code,
                "query_version": QUERY_VERSION, "status": "SUCCESS_EMPTY",
                "accepted_announcements": 0,
                "completed_at": "2026-08-03T12:00:00+08:00",
            }
            for code in ("688001", "600002")
        ] + [{
            "source": "SSE", "stock_code": "600003",
            "query_version": QUERY_VERSION, "status": "SUCCESS",
            "accepted_announcements": 1,
            "completed_at": "2026-08-03T12:00:00+08:00",
        }])
        other_generation = _event_for_exchange_test(
            "SSE", "600003", "113099", "PARSED"
        )
        observations = pd.DataFrame([other_generation])

        out = classify_missing_targets(
            targets, statuses, observations, as_of="2026-08-03"
        ).set_index("bond_code")

        self.assertEqual(
            out.loc["118001", "classification"],
            "WAIT_FIRST_PERIODIC_DISCLOSURE",
        )
        self.assertEqual(
            out.loc["113002", "classification"],
            "BLOCKED_SHORT_LIVED_BEFORE_FIRST_QUARTER_END",
        )
        self.assertEqual(
            out.loc["113003", "classification"],
            "BLOCKED_ISSUER_DOCUMENTS_NO_EXACT_TARGET_CODE",
        )

    def test_pre_direct_target_anchor_does_not_read_final_composite(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            cninfo = root / "cninfo.csv"
            legacy = root / "legacy.csv"
            pd.DataFrame({
                "bond_code": ["113001", "113999"],
                "quarantined": [False, True],
            }).to_csv(
                cninfo, index=False
            )
            pd.DataFrame({"bond_code": ["123001"]}).to_csv(
                legacy, index=False
            )

            coverage = _load_pre_direct_coverage(cninfo, legacy)

        self.assertEqual(set(coverage["bond_code"]), {"113001", "123001"})

    def test_rediscovery_preserves_download_and_parse_evidence(self):
        record = {
            "security_Code": "605368",
            "SSEDate": "2024-04-02",
            "title": "关于可转债转股结果暨股份变动公告",
            "URL": "/a.pdf",
            "ORG_BULLETIN_ID": "x",
        }
        old = _normalise_records("SSE", "605368", "113000", [record])
        old.loc[0, "query_version"] = "exchange_direct_balance_v2"
        old.loc[0, "download_status"] = "PARSED"
        old.loc[0, "download_url"] = "https://mirror.example/a.pdf"
        old.loc[0, "pdf_sha256"] = "abc123"
        # Metadata is normalised to strings; keep the fixture compatible with
        # pandas 3's strict StringDtype assignment rules.
        old.loc[0, "text_chars"] = "4321"
        old.loc[0, "parsed_at"] = "2026-08-03T12:00:00+08:00"
        old.loc[0, "error"] = ""
        fresh = _normalise_records("SSE", "605368", "113000", [record])

        merged = _merge_discovered_metadata(old, fresh)

        self.assertEqual(list(merged.columns), METADATA_COLUMNS)
        self.assertEqual(len(merged), 1)
        row = merged.iloc[0]
        self.assertEqual(row["query_version"], QUERY_VERSION)
        self.assertEqual(row["download_status"], "PARSED")
        self.assertEqual(row["download_url"], "https://mirror.example/a.pdf")
        self.assertEqual(row["pdf_sha256"], "abc123")
        self.assertEqual(int(row["text_chars"]), 4321)
        self.assertEqual(row["parsed_at"], "2026-08-03T12:00:00+08:00")

    def test_rediscovery_does_not_reuse_audit_after_attachment_changes(self):
        record = {
            "security_Code": "605368", "SSEDate": "2024-04-02",
            "title": "关于可转债转股结果暨股份变动公告",
            "URL": "/a.pdf", "ORG_BULLETIN_ID": "x",
        }
        old = _normalise_records("SSE", "605368", "113000", [record])
        old.loc[0, "download_status"] = "PARSED"
        old.loc[0, "pdf_sha256"] = "abc123"
        changed = dict(record)
        changed["URL"] = "/corrected.pdf"
        fresh = _normalise_records("SSE", "605368", "113000", [changed])

        merged = _merge_discovered_metadata(old, fresh)

        self.assertEqual(len(merged), 2)
        corrected = merged.loc[
            merged["pdf_url"].str.endswith("/corrected.pdf")
        ].iloc[0]
        self.assertEqual(corrected["download_status"], "")
        self.assertEqual(corrected["pdf_sha256"], "")

    def test_old_sse_static_pdf_has_official_big5_mirror_fallback(self):
        url = (
            "https://static.sse.com.cn/disclosure/listedinfo/announcement/"
            "c/2019-07-02/601012_20190702_1.pdf"
        )

        candidates = _sse_download_candidates(url)

        self.assertEqual(candidates[1], url)
        self.assertEqual(
            candidates[0],
            "https://big5.sse.com.cn/site/cht/www.sse.com.cn/disclosure/"
            "listedinfo/announcement/c/2019-07-02/601012_20190702_1.pdf",
        )

    def test_accepts_named_bond_periodic_title_but_not_price_notice(self):
        self.assertTrue(is_direct_balance_title(
            "福新转债2024年第一季度转股结果暨股份变动公告"
        ))
        self.assertFalse(is_direct_balance_title(
            "关于福新转债转股价格调整的公告"
        ))

    def test_sse_query_paginates_and_rejects_empty_nonterminal_page(self):
        calls = []

        def requester(method, url, data):
            calls.append((method, url, data))
            return {
                "pageHelp": {"total": 1},
                "result": [{
                    "security_Code": "605368",
                    "SSEDate": "2024-04-02",
                    "title": "关于可转债转股结果暨股份变动公告",
                    "URL": "/a.pdf",
                    "ORG_BULLETIN_ID": "x",
                }],
            }

        rows, total, count = _query_sse_issuer(
            "605368", "2024-01-01", "2024-12-31", requester=requester
        )

        self.assertEqual(total, 1)
        self.assertEqual(count, 3)
        self.assertEqual(len(rows), 1)
        self.assertEqual(calls[0][2]["companyCode"], "605368")
        self.assertEqual(
            {call[2]["title"] for call in calls},
            {"转股结果", "转股情况", "股份变动"},
        )

    def test_exchange_queries_require_explicit_reported_totals(self):
        def sse_requester(method, url, data):
            return {"pageHelp": {}, "result": []}

        with self.assertRaisesRegex(RuntimeError, "reported total"):
            _query_sse_range(
                "", "转股结果", "2024-04-01", "2024-04-02",
                requester=sse_requester,
            )

    def test_business_failure_and_boolean_total_fail_closed(self):
        def business_failure(method, url, data):
            return {"success": 0, "pageHelp": {"total": 0}, "result": []}

        with self.assertRaisesRegex(RuntimeError, "business failure"):
            _query_sse_range(
                "", "转股结果", "2024-04-01", "2024-04-02",
                requester=business_failure,
            )

        def boolean_total(method, url, data):
            return {"pageHelp": {"total": False}, "result": []}

        with self.assertRaisesRegex(RuntimeError, "reported total is invalid"):
            _query_sse_range(
                "", "转股结果", "2024-04-01", "2024-04-02",
                requester=boolean_total,
            )

        def szse_requester(method, url, data):
            return {"data": []}

        with self.assertRaisesRegex(RuntimeError, "reported total"):
            _query_szse_issuer(
                "300001", "2024-04-01", "2024-04-02",
                requester=szse_requester,
            )

    def test_sse_rejects_schema_change_in_security_code(self):
        def requester(method, url, data):
            return {
                "pageHelp": {"total": 1},
                "result": [{
                    "SECURITY_CODE": "605368", "SSEDate": "2024-04-02",
                    "title": "可转债转股结果暨股份变动公告",
                    "URL": "/a.pdf", "ORG_BULLETIN_ID": "x",
                }],
            }

        with self.assertRaisesRegex(RuntimeError, "required fields"):
            _query_sse_range(
                "", "转股结果", "2024-04-01", "2024-04-02",
                requester=requester,
            )

    def test_sse_deduplication_rejects_conflicting_records(self):
        base = {
            "security_Code": "605368", "SSEDate": "2024-04-02",
            "title": "可转债转股结果暨股份变动公告",
            "URL": "/a.pdf", "ORG_BULLETIN_ID": "x",
        }
        conflict = dict(base)
        conflict["security_Code"] = "600001"

        with self.assertRaisesRegex(RuntimeError, "conflicting"):
            _dedupe_sse_records([base, conflict])

    def test_sse_market_query_has_no_broken_company_filter(self):
        calls = []

        def requester(method, url, data):
            calls.append((method, url, data))
            return {
                "pageHelp": {"total": 1},
                "result": [{
                    "security_Code": "605368",
                    "SSEDate": "2024-04-02",
                    "title": "关于可转债转股结果暨股份变动公告",
                    "URL": "/a.pdf",
                    "ORG_BULLETIN_ID": "x",
                }],
            }

        rows, total, count = _query_sse_market(
            "2024-01-01", "2024-12-31", requester=requester,
            cache_dir=None,
        )

        self.assertEqual((len(rows), total), (1, 1))
        self.assertEqual(count, len(calls))
        self.assertGreaterEqual(count, 2)
        self.assertEqual({call[2]["companyCode"] for call in calls}, {""})

    def test_sse_market_query_reuses_only_hash_validated_chunk_cache(self):
        calls = []

        def requester(method, url, data):
            calls.append((method, url, data))
            return {
                "pageHelp": {"total": 1},
                "result": [{
                    "security_Code": "605368",
                    "SSEDate": "2024-04-02",
                    "title": "关于可转债转股结果暨股份变动公告",
                    "URL": "/a.pdf",
                    "ORG_BULLETIN_ID": "x",
                }],
            }

        with TemporaryDirectory() as tmp:
            first = _query_sse_market(
                "2024-04-01", "2024-04-02", requester=requester,
                cache_dir=Path(tmp),
            )
            first_call_count = len(calls)

            def must_not_request(*args, **kwargs):
                raise AssertionError("validated cache should avoid network")

            second = _query_sse_market(
                "2024-04-01", "2024-04-02", requester=must_not_request,
                cache_dir=Path(tmp),
            )

        self.assertGreater(first_call_count, 0)
        self.assertEqual(first, second)

    def test_sse_parallel_failure_immediately_falls_back_to_serial(self):
        attempts: dict[str, int] = {}

        def requester(method, url, data):
            term = str(data["title"])
            attempts[term] = attempts.get(term, 0) + 1
            if term == "转股结果" and attempts[term] == 1:
                raise RuntimeError("simulated throttling")
            return {"pageHelp": {"total": 0}, "result": []}

        with (
            TemporaryDirectory() as tmp,
            patch(
                "src.data.fetch_exchange_balance_history."
                "SSE_STABLE_SEGMENTS_BEFORE_PARALLEL",
                0,
            ),
            patch(
                "src.data.fetch_exchange_balance_history."
                "SSE_MAX_CONCURRENCY",
                2,
            ),
            patch("src.data.fetch_exchange_balance_history.time.sleep"),
        ):
            rows, total, count = _query_sse_market(
                "2024-04-01", "2024-04-02", requester=requester,
                cache_dir=Path(tmp),
            )

        self.assertEqual((rows, total, count), ([], 0, 3))
        self.assertEqual(attempts["转股结果"], 2)

    def test_old_success_status_without_v3_cache_is_not_resumed(self):
        targets = pd.DataFrame([{
            "source": "SSE", "stock_code": "600001",
            "bond_code": "113001",
        }])
        old_status = {column: "" for column in QUERY_STATUS_COLUMNS}
        old_status.update({
            "source": "SSE", "stock_code": "600001",
            "target_bond_hints": "113001", "start_date": "2024-01-01",
            "end_date": "2024-01-02", "query_version": QUERY_VERSION,
            "status": "SUCCESS_EMPTY", "response_total": 0,
            "accepted_announcements": 0, "request_count": 1,
            "query_contract_sha256": QUERY_CONTRACT_SHA256,
            "cache_version": SSE_CACHE_VERSION,
        })
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            metadata_path = root / "announcements.csv"
            status_path = root / "query_status.csv"
            pd.DataFrame(columns=METADATA_COLUMNS).to_csv(
                metadata_path, index=False
            )
            pd.DataFrame(
                [old_status], columns=QUERY_STATUS_COLUMNS
            ).to_csv(status_path, index=False)
            with (
                patch(
                    "src.data.fetch_exchange_balance_history."
                    "_sse_cache_manifest_sha256",
                    side_effect=["", "manifest"],
                ),
                patch(
                    "src.data.fetch_exchange_balance_history."
                    "_query_sse_market",
                    return_value=([], 0, 1),
                ) as query,
            ):
                _, statuses = discover(
                    targets=targets,
                    start_date="2024-01-01",
                    end_date="2024-01-02",
                    workers=1,
                    metadata_path=metadata_path,
                    status_path=status_path,
                )

        query.assert_called_once()
        current = statuses.loc[statuses["query_version"].eq(QUERY_VERSION)]
        self.assertEqual(current.iloc[-1]["cache_manifest_sha256"], "manifest")

    def test_duplicate_identity_cache_is_rejected_and_archived(self):
        calls = []

        def requester(method, url, data):
            calls.append(data)
            return {
                "pageHelp": {"total": 1},
                "result": [{
                    "security_Code": "605368", "SSEDate": "2024-04-02",
                    "title": "关于可转债转股结果暨股份变动公告",
                    "URL": "/a.pdf", "ORG_BULLETIN_ID": "x",
                }],
            }

        with TemporaryDirectory() as tmp:
            cache_dir = Path(tmp)
            _query_sse_market(
                "2024-04-01", "2024-04-02", requester=requester,
                cache_dir=cache_dir,
            )
            path = sorted(cache_dir.glob("*.json"))[0]
            payload = json.loads(path.read_text(encoding="utf-8"))
            payload["records"] = [payload["records"][0]] * 2
            payload["row_count"] = 2
            payload["reported_total"] = 2
            payload["records_sha256"] = _sse_records_sha256(
                payload["records"]
            )
            path.write_text(
                json.dumps(payload, ensure_ascii=False), encoding="utf-8"
            )
            before = len(calls)
            _query_sse_market(
                "2024-04-01", "2024-04-02", requester=requester,
                cache_dir=cache_dir,
            )
            evidence = list(cache_dir.glob("*.invalid_*.json"))

        self.assertGreater(len(calls), before)
        self.assertEqual(len(evidence), 1)

    def test_szse_query_uses_one_issuer_and_search_key(self):
        calls = []

        def requester(method, url, data):
            calls.append((method, url, data))
            return {
                "announceCount": 1,
                "data": [{
                    "annId": "a",
                    "secCode": "300428",
                    "publishTime": "2024-04-01 16:00:00",
                    "title": "关于2024年第一季度可转债转股情况的公告",
                    "attachPath": "/a.pdf",
                }],
            }

        rows, total, count = _query_szse_issuer(
            "300428", "2024-04-01", "2024-04-02", requester=requester
        )

        self.assertEqual((total, count, len(rows)), (1, 1, 1))
        self.assertEqual(calls[0][2]["stock"], ["300428"])
        self.assertEqual(calls[0][2]["searchKey"], ["转股"])

    def test_szse_keeps_two_attachments_from_one_announcement(self):
        def requester(method, url, data):
            return {
                "announceCount": 2,
                "data": [
                    {
                        "annId": "a", "publishTime": "2024-04-01 16:00:00",
                        "secCode": "300428",
                        "title": "可转债转股情况公告", "attachPath": "/a.pdf",
                    },
                    {
                        "annId": "a", "publishTime": "2024-04-01 16:00:00",
                        "secCode": "300428",
                        "title": "可转债转股情况公告", "attachPath": "/b.pdf",
                    },
                ],
            }

        rows, total, count = _query_szse_issuer(
            "300428", "2024-04-01", "2024-04-02",
            requester=requester,
        )

        self.assertEqual((len(rows), total, count), (2, 2, 1))

    def test_szse_rejects_record_without_issuer_identity(self):
        def requester(method, url, data):
            return {
                "announceCount": 1,
                "data": [{
                    "annId": "a", "publishTime": "2024-04-01 16:00:00",
                    "title": "可转债转股情况公告", "attachPath": "/a.pdf",
                }],
            }

        with self.assertRaisesRegex(RuntimeError, "verifiable issuer"):
            _query_szse_issuer(
                "300428", "2024-04-01", "2024-04-02",
                requester=requester,
            )

    def test_szse_long_range_is_split_into_contiguous_date_chunks(self):
        ranges = []

        def requester(method, url, data):
            ranges.append(tuple(data["seDate"]))
            return {"announceCount": 0, "data": []}

        rows, total, _ = _query_szse_issuer(
            "300428", "2020-01-01", "2022-12-31", requester=requester
        )

        self.assertEqual((rows, total), ([], 0))
        self.assertGreater(len(ranges), 10)
        for previous, current in zip(ranges, ranges[1:]):
            self.assertEqual(
                pd.Timestamp(previous[1]) + pd.Timedelta(days=1),
                pd.Timestamp(current[0]),
            )

    def test_sse_rejects_duplicate_second_page(self):
        def requester(method, url, data):
            return {
                "pageHelp": {"total": 101},
                "result": [{
                    "security_Code": "605368",
                    "SSEDate": "2024-04-02",
                    "title": "关于可转债转股结果暨股份变动公告",
                    "URL": "/a.pdf",
                    "ORG_BULLETIN_ID": "x",
                }],
            }

        with self.assertRaisesRegex(RuntimeError, "duplicate"):
            _query_sse_issuer(
                "605368", "2024-01-01", "2024-12-31",
                requester=requester,
            )

    def test_szse_rejects_duplicate_second_page(self):
        def requester(method, url, data):
            return {
                "announceCount": 51,
                "data": [{
                    "annId": "a",
                    "secCode": "300428",
                    "publishTime": "2024-04-01 16:00:00",
                    "title": "关于2024年第一季度可转债转股情况的公告",
                    "attachPath": "/a.pdf",
                }],
            }

        with self.assertRaisesRegex(RuntimeError, "duplicate"):
            _query_szse_issuer(
                "300428", "2024-01-01", "2024-12-31",
                requester=requester,
            )

    def test_normalisation_keeps_only_periodic_balance_disclosures(self):
        records = [
            {
                "annId": "a",
                "publishTime": "2024-04-01 16:00:00",
                "title": "关于2024年第一季度可转债转股情况的公告",
                "attachPath": "/a.pdf",
            },
            {
                "annId": "b",
                "publishTime": "2024-04-02 16:00:00",
                "title": "关于调整可转债转股价格的公告",
                "attachPath": "/b.pdf",
            },
        ]

        out = _normalise_records(
            "SZSE", "300428", "123212", records
        )

        self.assertEqual(len(out), 1)
        self.assertEqual(out.iloc[0]["source_announcement_id"], "a:a.pdf")
        self.assertEqual(out.iloc[0]["target_bond_hints"], "123212")
        self.assertEqual(out.iloc[0]["time_precision"], "TIMESTAMP")


if __name__ == "__main__":
    unittest.main()
