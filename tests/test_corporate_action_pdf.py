from __future__ import annotations

import hashlib
import unittest
import tempfile
from pathlib import Path
from unittest.mock import Mock, patch

import pandas as pd
import requests

from src.data.fetch_corporate_action_history import EVENT_COLUMNS
from src.data.extract_corporate_action_pdf import (
    PDF_EXTRACT_COLUMNS,
    PARSER_VERSION,
    _download,
    _sse_challenge_cookie,
    extract_from_events,
    extract_fields_from_text,
    pdf_url_from_announcement,
    parse_pdf_url,
    select_preferred_events,
)


class CorporateActionPdfExtractTest(unittest.TestCase):
    @staticmethod
    def _event(event_id: str = "e1", **updates) -> dict:
        row = {column: "" for column in EVENT_COLUMNS}
        row.update({
            "event_id": event_id,
            "announcement_id": event_id.removeprefix("e") or "1",
            "bond_code": "110001",
            "known_at": "2026-07-02",
            "event_type": "OFFICIAL_REDEEM",
            "event_stage": "IMPLEMENTATION",
            "announcement_title": "关于提前赎回可转换公司债券的实施公告",
            "announcement_url": (
                "https://example.test/detail?"
                f"announcementId={event_id.removeprefix('e') or '1'}"
            ),
        })
        row.update(updates)
        return row

    def test_builds_static_cninfo_pdf_url(self):
        url = (
            "http://www.cninfo.com.cn/new/disclosure/detail?"
            "stockCode=600001&announcementId=1225403829&orgId=x"
        )
        self.assertEqual(
            pdf_url_from_announcement(url, "2026-07-02"),
            "https://static.cninfo.com.cn/finalpage/2026-07-02/1225403829.PDF",
        )

    def test_preserves_direct_exchange_pdf_url(self):
        url = (
            "https://static.sse.com.cn/disclosure/listedinfo/"
            "announcement/c/new/2021-01-01/example.PDF?download=1"
        )
        self.assertEqual(
            pdf_url_from_announcement(url, "2021-01-01", "sse-id"),
            url,
        )

    def test_parse_pdf_url_records_exact_pdf_hash(self):
        payload = b"%PDF-test-body"
        with (
            patch(
                "src.data.extract_corporate_action_pdf._download",
                return_value=payload,
            ),
            patch(
                "src.data.extract_corporate_action_pdf.text_from_pdf_bytes",
                return_value="赎回价格为101.2元/张",
            ),
        ):
            fields, status = parse_pdf_url("https://example.test/a.pdf")

        self.assertEqual(status, "OK")
        self.assertEqual(
            fields["pdf_sha256"],
            hashlib.sha256(payload).hexdigest(),
        )

    def test_non_sse_download_retries_transient_transport_error(self):
        response = Mock()
        response.content = b"%PDF-retried"
        response.raise_for_status.return_value = None
        with (
            patch(
                "src.data.extract_corporate_action_pdf.requests.get",
                side_effect=[requests.Timeout("temporary"), response],
            ) as getter,
            patch("src.data.extract_corporate_action_pdf.time.sleep"),
        ):
            payload = _download("https://static.cninfo.com.cn/a.pdf")

        self.assertEqual(payload, b"%PDF-retried")
        self.assertEqual(getter.call_count, 2)

    def test_sse_challenge_cookie_transform_is_deterministic(self):
        self.assertEqual(
            _sse_challenge_cookie(
                "<script>var arg1='"
                "F3334451A8B898502D72690C93726A872FAB8F66"
                "';</script>"
            ),
            "6a6c379f8afd07969f5e6c72b670535303b2fbfe",
        )

    def test_parse_pdf_url_rejects_non_pdf_response(self):
        with patch(
            "src.data.extract_corporate_action_pdf._download",
            return_value=b"<html>challenge</html>",
        ):
            with self.assertRaisesRegex(ValueError, "not a PDF"):
                parse_pdf_url("https://example.test/not-pdf")

    def test_extracts_redeem_dates_and_gross_amount(self):
        text = """
        本次赎回登记日为2026年7月24日。最后交易日为2026年7月21日。
        摘牌日为2026年7月27日。赎回价格为101.2427元/张。
        赎回款发放日为2026年7月27日。
        """
        fields = extract_fields_from_text(text)
        self.assertEqual(fields["record_date"], "2026-07-24")
        self.assertEqual(fields["last_trade_date"], "2026-07-21")
        self.assertEqual(fields["payment_date"], "2026-07-27")
        self.assertEqual(fields["delist_date"], "2026-07-27")
        self.assertEqual(fields["cash_per_bond_gross"], "101.2427")

    def test_normalises_personal_net_amount_quoted_per_thousand(self):
        fields = extract_fields_from_text(
            "赎回价格为100.153元/张。个人投资者应缴纳利息所得税，"
            "即面值每千元可转债赎回金额为1,001.53元人民币（税前），"
            "实际派发赎回金额为1,001.22元（税后）。"
        )

        self.assertEqual(fields["cash_per_bond_gross"], "100.153")
        self.assertEqual(
            fields["cash_per_bond_personal_net"],
            "100.122",
        )

    def test_extracts_no_redeem_interval(self):
        text = "公司决定自2026年7月1日至2026年9月30日期间不提前赎回本次可转债。"
        fields = extract_fields_from_text(text)
        self.assertEqual(fields["no_redeem_start"], "2026-07-01")
        self.assertEqual(fields["no_redeem_end"], "2026-09-30")

    def test_extracts_put_price_and_payment_date(self):
        fields = extract_fields_from_text(
            "本次回售价格为100.30元/张（含当期利息）。"
            "回售款发放日为2026年8月14日。"
        )

        self.assertEqual(fields["put_price_per_bond"], "100.3")
        self.assertEqual(fields["cash_per_bond_gross"], "100.3")
        self.assertEqual(fields["cash_basis"], "PDF_BODY_PUT_PRICE")
        self.assertEqual(fields["payment_date"], "2026-08-14")

    def test_prefers_investor_redemption_cash_arrival_date(self):
        fields = extract_fields_from_text(
            "发行人资金到账日：2023年5月16日。"
            "投资者赎回资金到账日：2023年5月18日。"
        )
        reverse = extract_fields_from_text(
            "2023年5月18日为赎回款到达甲转债持有人资金账户日。"
        )

        self.assertEqual(fields["payment_date"], "2023-05-18")
        self.assertEqual(reverse["payment_date"], "2023-05-18")

    def test_uses_nearest_date_before_investor_cash_phrase(self):
        holder_phrase = extract_fields_from_text(
            "2023年5月16日为发行人资金到账日，"
            "2023年5月18日为赎回款到达特发转2持有人资金账户日。"
        )
        investor_phrase = extract_fields_from_text(
            "2020年10月15日为公司资金到账日，"
            "2020年10月19日为投资者赎回款到账日。"
        )

        self.assertEqual(holder_phrase["payment_date"], "2023-05-18")
        self.assertEqual(investor_phrase["payment_date"], "2020-10-19")

    def test_extracts_common_maturity_amount_phrases(self):
        cases = {
            "到期兑付金额为108.00元/张": "108",
            "兑付本息金额：113元人民币/张": "113",
            "到期赎回金额：106.60元人民币/张": "106.6",
            "到期兑付金额为人民币106元/张": "106",
            "到期合计兑付108元/张（含最后一期利息，含税）": "108",
        }

        for text, expected in cases.items():
            with self.subTest(text=text):
                fields = extract_fields_from_text(
                    text + "，资金发放日为2026年8月20日。"
                )
                self.assertEqual(
                    fields["cash_per_bond_gross"],
                    expected,
                )
                self.assertEqual(fields["payment_date"], "2026-08-20")

    def test_extracts_termination_date_and_default_recovery(self):
        fields = extract_fields_from_text(
            "本公司可转换公司债券终止上市日期为2026年8月18日。"
            "每张可转债实际受偿金额为23.456元。"
            "清偿款支付日为2026年8月20日。"
        )

        self.assertEqual(fields["delist_date"], "2026-08-18")
        self.assertEqual(fields["payment_date"], "2026-08-20")
        self.assertEqual(fields["default_recovery_per_bond"], "23.456")
        self.assertEqual(fields["cash_per_bond_gross"], "23.456")
        self.assertEqual(fields["cash_basis"], "PDF_BODY_DEFAULT_RECOVERY")

    def test_extracts_per_bond_default_cash_but_not_aggregate_total(self):
        per_bond = extract_fields_from_text(
            "违约清偿金额为18.75元/张，清偿款支付日为2026年9月1日。"
        )
        aggregate = extract_fields_from_text(
            "本次兑付兑息金额共计12345678元。"
        )

        self.assertEqual(per_bond["default_recovery_per_bond"], "18.75")
        self.assertEqual(per_bond["cash_per_bond_gross"], "18.75")
        self.assertEqual(aggregate["cash_per_bond_gross"], "")
        self.assertEqual(aggregate["cash_basis"], "")

    def test_extract_sidecar_marks_parsed_needs_review(self):
        row = self._event("e1", announcement_id="1225403829")
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "pdf.csv"
            with patch(
                "src.data.extract_corporate_action_pdf.parse_pdf_url",
                return_value=({"last_trade_date": "2026-07-21"}, "OK"),
            ):
                result = extract_from_events(pd.DataFrame([row]), out_path=out)

        self.assertEqual(result.iloc[0]["parse_status"], "PARSED_NEEDS_REVIEW")
        self.assertEqual(result.iloc[0]["last_trade_date"], "2026-07-21")
        self.assertEqual(result.iloc[0]["event_type"], "OFFICIAL_REDEEM")
        self.assertEqual(result.iloc[0]["event_stage"], "IMPLEMENTATION")
        self.assertIn("实施公告", result.iloc[0]["announcement_title"])

    def test_parser_cannot_promote_a_row_to_executable_evidence(self):
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "pdf.csv"
            with patch(
                "src.data.extract_corporate_action_pdf.parse_pdf_url",
                return_value=(
                    {
                        "last_trade_date": "2026-07-21",
                        "parse_status": "ACTIVE",
                    },
                    "EXECUTABLE",
                ),
            ):
                result = extract_from_events(
                    pd.DataFrame([self._event()]),
                    out_path=out,
                )

        self.assertEqual(result.iloc[0]["parse_status"], "PARSED_NEEDS_REVIEW")

    def test_small_batch_preserves_unrelated_successful_rows(self):
        old = {column: "" for column in PDF_EXTRACT_COLUMNS}
        old.update({
            "event_id": "old",
            "announcement_id": "100",
            "bond_code": "110000",
            "announcement_date": "2026-06-01",
            "parse_status": "PARSED_NEEDS_REVIEW",
            "cash_per_bond_gross": "108.0",
            "parsed_at": "2026-06-02T10:00:00",
        })
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "pdf.csv"
            pd.DataFrame([old], columns=PDF_EXTRACT_COLUMNS).to_csv(
                out,
                index=False,
                encoding="utf-8-sig",
            )
            with patch(
                "src.data.extract_corporate_action_pdf.parse_pdf_url",
                return_value=({"last_trade_date": "2026-07-21"}, "OK"),
            ):
                result = extract_from_events(
                    pd.DataFrame([self._event("e2")]),
                    out_path=out,
                )

            persisted = pd.read_csv(out, dtype=str).fillna("")

        self.assertEqual(set(result["event_id"]), {"old", "e2"})
        preserved = persisted.set_index("event_id").loc["old"]
        self.assertEqual(preserved["cash_per_bond_gross"], "108.0")
        self.assertEqual(preserved["parse_status"], "PARSED_NEEDS_REVIEW")

    def test_success_is_skipped_but_event_metadata_is_backfilled(self):
        old = {column: "" for column in PDF_EXTRACT_COLUMNS}
        old.update({
            "event_id": "e1",
            "announcement_id": "1",
            "bond_code": "110001",
            "announcement_date": "2026-07-02",
            "parse_status": "PARSED_NEEDS_REVIEW",
            "parser_version": PARSER_VERSION,
            "pdf_url": (
                "https://static.cninfo.com.cn/finalpage/"
                "2026-07-02/1.PDF"
            ),
            "pdf_sha256": "a" * 64,
            "cash_per_bond_gross": "101.2",
            "parsed_at": "2026-07-03T10:00:00",
        })
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "pdf.csv"
            pd.DataFrame([old], columns=PDF_EXTRACT_COLUMNS).to_csv(
                out,
                index=False,
            )
            with patch(
                "src.data.extract_corporate_action_pdf.parse_pdf_url",
            ) as parser:
                result = extract_from_events(
                    pd.DataFrame([self._event("e1")]),
                    out_path=out,
                )

        parser.assert_not_called()
        row = result.set_index("event_id").loc["e1"]
        self.assertEqual(row["cash_per_bond_gross"], "101.2")
        self.assertEqual(row["event_type"], "OFFICIAL_REDEEM")
        self.assertIn("实施公告", row["announcement_title"])
        self.assertEqual(row["parsed_at"], "2026-07-03T10:00:00")

    def test_success_with_changed_pdf_url_is_revalidated(self):
        old = {column: "" for column in PDF_EXTRACT_COLUMNS}
        old.update({
            "event_id": "e1",
            "announcement_id": "1",
            "bond_code": "110001",
            "announcement_date": "2026-07-02",
            "pdf_url": "https://example.test/old.pdf",
            "pdf_sha256": "a" * 64,
            "parse_status": "PARSED_NEEDS_REVIEW",
            "parser_version": PARSER_VERSION,
            "cash_per_bond_gross": "101.2",
            "parsed_at": "2026-07-03T10:00:00",
        })
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "pdf.csv"
            pd.DataFrame([old], columns=PDF_EXTRACT_COLUMNS).to_csv(
                out,
                index=False,
            )
            with patch(
                "src.data.extract_corporate_action_pdf.parse_pdf_url",
                return_value=(
                    {
                        "pdf_sha256": "b" * 64,
                        "cash_per_bond_gross": "102.0",
                    },
                    "OK",
                ),
            ) as parser:
                result = extract_from_events(
                    pd.DataFrame([self._event("e1")]),
                    out_path=out,
                )

        parser.assert_called_once()
        row = result.set_index("event_id").loc["e1"]
        self.assertEqual(row["pdf_sha256"], "b" * 64)
        self.assertEqual(row["cash_per_bond_gross"], "102.0")

    def test_outdated_success_is_revalidated_and_failed_retry_is_visible(self):
        old = {column: "" for column in PDF_EXTRACT_COLUMNS}
        old.update({
            "event_id": "e1",
            "announcement_id": "1",
            "bond_code": "110001",
            "announcement_date": "2026-07-02",
            "parse_status": "PARSED_NEEDS_REVIEW",
            "parser_version": "legacy",
            "parsed_at": "2026-07-03T10:00:00",
        })
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "pdf.csv"
            pd.DataFrame([old], columns=PDF_EXTRACT_COLUMNS).to_csv(
                out,
                index=False,
            )
            with patch(
                "src.data.extract_corporate_action_pdf.parse_pdf_url",
                side_effect=RuntimeError("not a real PDF"),
            ):
                result = extract_from_events(
                    pd.DataFrame([self._event("e1")]),
                    out_path=out,
                )

        row = result.set_index("event_id").loc["e1"]
        self.assertEqual(row["parse_status"], "ERROR")
        self.assertEqual(row["parser_version"], PARSER_VERSION)
        self.assertIn("not a real PDF", row["parse_notes"])

    def test_failed_event_is_retried_and_duplicate_event_id_is_idempotent(self):
        old = {column: "" for column in PDF_EXTRACT_COLUMNS}
        old.update({
            "event_id": "e1",
            "announcement_id": "1",
            "bond_code": "110001",
            "announcement_date": "2026-07-02",
            "parse_status": "ERROR",
            "parse_notes": "timeout",
            "parsed_at": "2026-07-03T10:00:00",
        })
        duplicated = pd.DataFrame([self._event("e1"), self._event("e1")])
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "pdf.csv"
            pd.DataFrame([old], columns=PDF_EXTRACT_COLUMNS).to_csv(
                out,
                index=False,
            )
            with patch(
                "src.data.extract_corporate_action_pdf.parse_pdf_url",
                return_value=({"payment_date": "2026-07-27"}, "OK"),
            ) as parser:
                result = extract_from_events(duplicated, out_path=out)

        parser.assert_called_once()
        self.assertEqual(len(result[result["event_id"].eq("e1")]), 1)
        row = result.set_index("event_id").loc["e1"]
        self.assertEqual(row["parse_status"], "PARSED_NEEDS_REVIEW")
        self.assertEqual(row["payment_date"], "2026-07-27")

    def test_preferred_event_selection_suppresses_reminders(self):
        rows = [
            self._event(
                "e1",
                known_at="2026-07-01",
                event_stage="DECISION",
                announcement_title="提前赎回决定公告",
            ),
            self._event(
                "e2",
                known_at="2026-07-02",
                event_stage="REMINDER",
                announcement_title="第一次提示性公告",
            ),
            self._event(
                "e3",
                known_at="2026-07-03",
                event_stage="IMPLEMENTATION",
                announcement_title="提前赎回实施公告",
            ),
            self._event(
                "e4",
                known_at="2026-07-04",
                event_stage="IMPLEMENTATION",
                announcement_title="提前赎回实施公告（更新版）",
            ),
            self._event(
                "e5",
                known_at="2026-07-05",
                event_stage="RESULT",
                announcement_title="提前赎回结果公告",
            ),
        ]

        selected = select_preferred_events(pd.DataFrame(rows))

        self.assertEqual(set(selected["event_id"]), {"e4", "e5"})
        self.assertFalse(selected["event_stage"].eq("REMINDER").any())

    def test_groups_with_only_reminders_keep_latest_one(self):
        selected = select_preferred_events(pd.DataFrame([
            self._event("e1", known_at="2026-07-01", event_stage="REMINDER"),
            self._event("e2", known_at="2026-07-02", event_stage="REMINDER"),
        ]))

        self.assertEqual(selected["event_id"].tolist(), ["e2"])

    def test_max_docs_uses_newest_downloadable_document(self):
        rows = [
            self._event(
                "e1",
                bond_code="110001",
                known_at="2026-07-01",
            ),
            self._event(
                "e2",
                bond_code="110002",
                known_at="2026-07-03",
            ),
            self._event(
                "e3",
                bond_code="110003",
                known_at="2026-07-04",
                announcement_id="",
                announcement_url="",
            ),
        ]
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "pdf.csv"
            with patch(
                "src.data.extract_corporate_action_pdf.parse_pdf_url",
                return_value=({}, "OK"),
            ) as parser:
                result = extract_from_events(
                    pd.DataFrame(rows),
                    out_path=out,
                    max_docs=1,
                )

        parser.assert_called_once()
        self.assertIn("/2026-07-03/2.PDF", parser.call_args.args[0])
        self.assertEqual(
            result.set_index("event_id").loc["e3", "parse_status"],
            "MISSING_URL",
        )
        self.assertNotIn("e1", set(result["event_id"]))

    def test_atomic_write_failure_preserves_previous_file(self):
        old = {column: "" for column in PDF_EXTRACT_COLUMNS}
        old.update({
            "event_id": "old",
            "announcement_id": "100",
            "parse_status": "PARSED_NEEDS_REVIEW",
        })
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "pdf.csv"
            pd.DataFrame([old], columns=PDF_EXTRACT_COLUMNS).to_csv(
                out,
                index=False,
                encoding="utf-8-sig",
            )
            original = out.read_bytes()
            with (
                patch(
                    "src.data.extract_corporate_action_pdf.parse_pdf_url",
                    return_value=({}, "OK"),
                ),
                patch.object(
                    pd.DataFrame,
                    "to_csv",
                    side_effect=OSError("disk full"),
                ),
            ):
                with self.assertRaisesRegex(OSError, "disk full"):
                    extract_from_events(
                        pd.DataFrame([self._event("e2")]),
                        out_path=out,
                    )

            self.assertEqual(out.read_bytes(), original)
            self.assertFalse(out.with_suffix(".csv.tmp").exists())

    def test_checkpoints_success_before_later_interruption(self):
        rows = [
            self._event("e1", bond_code="110001", known_at="2026-07-01"),
            self._event("e2", bond_code="110002", known_at="2026-07-02"),
        ]
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "pdf.csv"
            with patch(
                "src.data.extract_corporate_action_pdf.parse_pdf_url",
                side_effect=[
                    ({"cash_per_bond_gross": "101.2"}, "OK"),
                    KeyboardInterrupt(),
                ],
            ):
                with self.assertRaises(KeyboardInterrupt):
                    extract_from_events(
                        pd.DataFrame(rows),
                        out_path=out,
                        checkpoint_every=1,
                    )

            persisted = pd.read_csv(out, dtype=str).fillna("")

        self.assertEqual(persisted["event_id"].tolist(), ["e2"])
        self.assertEqual(
            persisted.iloc[0]["parse_status"],
            "PARSED_NEEDS_REVIEW",
        )
        self.assertEqual(persisted.iloc[0]["cash_per_bond_gross"], "101.2")


if __name__ == "__main__":
    unittest.main()
