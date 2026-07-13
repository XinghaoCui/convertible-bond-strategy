from __future__ import annotations

import unittest
import tempfile
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src.data.fetch_corporate_action_history import EVENT_COLUMNS
from src.data.extract_corporate_action_pdf import (
    extract_from_events,
    extract_fields_from_text,
    pdf_url_from_announcement,
)


class CorporateActionPdfExtractTest(unittest.TestCase):
    def test_builds_static_cninfo_pdf_url(self):
        url = (
            "http://www.cninfo.com.cn/new/disclosure/detail?"
            "stockCode=600001&announcementId=1225403829&orgId=x"
        )
        self.assertEqual(
            pdf_url_from_announcement(url, "2026-07-02"),
            "https://static.cninfo.com.cn/finalpage/2026-07-02/1225403829.PDF",
        )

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

    def test_extracts_no_redeem_interval(self):
        text = "公司决定自2026年7月1日至2026年9月30日期间不提前赎回本次可转债。"
        fields = extract_fields_from_text(text)
        self.assertEqual(fields["no_redeem_start"], "2026-07-01")
        self.assertEqual(fields["no_redeem_end"], "2026-09-30")

    def test_extract_sidecar_marks_parsed_needs_review(self):
        row = {column: "" for column in EVENT_COLUMNS}
        row.update({
            "event_id": "e1",
            "announcement_id": "1225403829",
            "bond_code": "110001",
            "known_at": "2026-07-02",
            "announcement_url": "https://example.test/detail?announcementId=1225403829",
        })
        with tempfile.TemporaryDirectory() as td:
            out = Path(td) / "pdf.csv"
            with patch(
                "src.data.extract_corporate_action_pdf.parse_pdf_url",
                return_value=({"last_trade_date": "2026-07-21"}, "OK"),
            ):
                result = extract_from_events(pd.DataFrame([row]), out_path=out)

        self.assertEqual(result.iloc[0]["parse_status"], "PARSED_NEEDS_REVIEW")
        self.assertEqual(result.iloc[0]["last_trade_date"], "2026-07-21")


if __name__ == "__main__":
    unittest.main()
