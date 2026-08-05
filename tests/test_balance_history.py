from __future__ import annotations

import datetime as dt
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src.data.fetch_balance_history import (
    METADATA_COLUMNS,
    OBSERVATION_COLUMNS,
    PARSE_VERSION,
    _archive_cninfo_page,
    _merge_metadata,
    audit_balance_coverage,
    classify_balance_title,
    extract_balance_observations,
    normalise_cninfo_page,
    parse_documents,
    discover,
)


SAMPLE_TEXT = """
证券代码：601208 证券简称：东材科技
转债代码：113064 转债简称：东材转债
关于2024年第三季度可转债转股结果暨股份变动公告
累计转股情况：“东材转债”自2023年5月22日开始进入转股期。
未转股可转债情况：截至2024年9月30日，“东材转债”尚未转股的
金额为1,399,914,000元，占“东材转债”发行总量的99.9939%。
"""


class BalanceTitleClassificationTest(unittest.TestCase):
    def test_accepts_periodic_conversion_disclosures(self):
        self.assertEqual(
            classify_balance_title("关于2024年第三季度可转债转股结果暨股份变动公告"),
            "PERIODIC_CONVERSION",
        )
        self.assertEqual(
            classify_balance_title("2024年第四季度可转换公司债券转股情况公告"),
            "PERIODIC_CONVERSION",
        )

    def test_rejects_price_adjustment_and_financing_documents(self):
        self.assertEqual(
            classify_balance_title("关于利润分配调整可转债转股价格的公告"),
            "IGNORE",
        )
        self.assertEqual(
            classify_balance_title("向不特定对象发行可转换公司债券预案修订情况说明"),
            "IGNORE",
        )


class CninfoMetadataNormalisationTest(unittest.TestCase):
    def test_retains_stable_pdf_identity_and_time_precision(self):
        page = {
            "announcements": [{
                "secCode": "601208",
                "secName": "东材科技",
                "announcementId": "1221359014",
                "announcementTitle": (
                    "关于2024年第三季度可转债<em>转股</em>结果暨股份变动公告"
                ),
                "announcementTime": 1728576000000,
                "adjunctUrl": "finalpage/2024-10-11/1221359014.PDF",
                "adjunctSize": 466,
            }],
        }

        out = normalise_cninfo_page(
            page,
            query_keyword="转股结果暨股份变动",
            fetched_at="2026-07-28T12:00:00+08:00",
        )

        self.assertEqual(len(out), 1)
        row = out.iloc[0]
        self.assertEqual(row["announcement_id"], "1221359014")
        self.assertEqual(
            row["pdf_url"],
            "https://static.cninfo.com.cn/finalpage/2024-10-11/1221359014.PDF",
        )
        self.assertEqual(row["announcement_date"], "2024-10-11")
        self.assertEqual(row["time_precision"], "DATE_ONLY")
        self.assertEqual(row["document_type"], "PERIODIC_CONVERSION")

    def test_empty_source_code_does_not_become_zero_code(self):
        page = {
            "announcements": [{
                "secCode": "",
                "secName": "",
                "announcementId": "1221359014",
                "announcementTitle": "季度可转债转股结果暨股份变动公告",
                "announcementTime": 1728576000000,
                "adjunctUrl": "finalpage/2024-10-11/1221359014.PDF",
            }],
        }

        out = normalise_cninfo_page(
            page,
            query_keyword="转股结果暨股份变动",
            fetched_at="2026-07-28T12:00:00+08:00",
        )

        self.assertEqual(out.iloc[0]["source_stock_code"], "")

    def test_duplicate_discovery_preserves_existing_parse_audit(self):
        old = pd.DataFrame([{
            **{column: "" for column in METADATA_COLUMNS},
            "announcement_id": "1221359014",
            "announcement_date": "2024-10-11",
            "query_keyword": "转股结果暨股份变动",
            "download_status": "PARSED",
            "pdf_sha256": "abc",
            "text_chars": "2605",
            "parsed_at": "2026-07-28T12:00:00",
        }])
        new = old.copy()
        new.loc[0, [
            "query_keyword", "download_status", "pdf_sha256",
            "text_chars", "parsed_at",
        ]] = [
            "可转换公司债券转股情况", "", "", "", "",
        ]

        out = _merge_metadata(old, new)

        self.assertEqual(len(out), 1)
        self.assertEqual(out.iloc[0]["download_status"], "PARSED")
        self.assertEqual(out.iloc[0]["pdf_sha256"], "abc")
        self.assertEqual(
            out.iloc[0]["query_keyword"],
            "可转换公司债券转股情况|转股结果暨股份变动",
        )


class BalancePdfExtractionTest(unittest.TestCase):
    def test_extracts_code_effective_date_and_yuan_balance(self):
        meta = pd.Series({
            "announcement_id": "1221359014",
            "announcement_time": "2024-10-11 00:00:00",
            "announcement_date": "2024-10-11",
            "time_precision": "DATE_ONLY",
            "announcement_title": "关于2024年第三季度可转债转股结果暨股份变动公告",
            "pdf_url": "https://static.cninfo.com.cn/example.pdf",
            "pdf_sha256": "abc",
            "source_stock_code": "601208",
        })

        out = extract_balance_observations(SAMPLE_TEXT, meta)

        self.assertEqual(len(out), 1)
        row = out.iloc[0]
        self.assertEqual(row["bond_code"], "113064")
        self.assertEqual(row["effective_date"], "2024-09-30")
        self.assertEqual(float(row["outstanding_balance_yuan"]), 1_399_914_000.0)
        self.assertEqual(row["first_public_at"], "2024-10-11 00:00:00")
        self.assertEqual(row["availability_rule"], "NEXT_TRADING_DAY")
        self.assertEqual(row["parse_status"], "PARSED")

    def test_extracts_named_bond_and_renminbi_prefix_variant(self):
        text = """
        债券代码：113600 债券简称：新星转债
        未转股可转债情况：截至2024年9月30日，尚未转股的“新星转债”
        金额为人民币370,775,000元，占可转债发行总量的62.3151%。
        """
        meta = pd.Series({
            "announcement_id": "1221359031",
            "announcement_time": "2024-10-11 00:00:00",
            "announcement_date": "2024-10-11",
            "time_precision": "DATE_ONLY",
            "announcement_title": "可转债转股结果暨股份变动公告",
            "pdf_url": "https://static.cninfo.com.cn/example2.pdf",
            "pdf_sha256": "def",
            "source_stock_code": "603978",
        })

        out = extract_balance_observations(text, meta)

        self.assertEqual(out.iloc[0]["parse_status"], "PARSED")
        self.assertEqual(out.iloc[0]["bond_code"], "113600")
        self.assertEqual(
            float(out.iloc[0]["outstanding_balance_yuan"]),
            370_775_000.0,
        )

    def test_extracts_unquoted_name_and_omitted_copula_variants(self):
        variants = (
            (
                "转债代码：118015。"
                "截至2024年9月30日，芯海转债尚未转股的可转债金额"
                "409,975,000元，占发行总量的99.9939%。",
                "118015",
                409_975_000.0,
            ),
            (
                "债券代码：113055。"
                "截至2024年9月30日，尚未转股的成银转债金额为人民币"
                "5,196,229,000元，占发行总量的64.95%。",
                "113055",
                5_196_229_000.0,
            ),
        )
        for text, code, expected in variants:
            with self.subTest(code=code):
                meta = pd.Series({
                    "announcement_id": f"id-{code}",
                    "announcement_time": "2024-10-09 00:00:00",
                    "announcement_date": "2024-10-09",
                    "time_precision": "DATE_ONLY",
                    "announcement_title": "可转债转股结果暨股份变动公告",
                })
                out = extract_balance_observations(text, meta)
                self.assertEqual(out.iloc[0]["parse_status"], "PARSED")
                self.assertEqual(
                    float(out.iloc[0]["outstanding_balance_yuan"]),
                    expected,
                )

    def test_extracts_quarter_end_and_remaining_face_amount_variants(self):
        variants = (
            (
                "证券代码：300401，债券代码：123178。"
                "截至2024年第三季度末，花园转债剩余债券张数为"
                "11,760,685张，剩余票面总额为人民币"
                "1,176,068,500.00元。",
                "123178",
                "2024-09-30",
                1_176_068_500.0,
            ),
            (
                "债券代码：123223。截止2024年第三季度末，"
                "九典转02剩余3,060,290张，对应票面金额为"
                "306,029,000元。",
                "123223",
                "2024-09-30",
                306_029_000.0,
            ),
            (
                "转债代码：123132。截至2024年9月30日，"
                "回盛转债尚有5,515,963张，剩余票面总额为"
                "551,596,300.00元。",
                "123132",
                "2024-09-30",
                551_596_300.0,
            ),
        )
        for text, code, date, expected in variants:
            with self.subTest(code=code):
                meta = pd.Series({
                    "announcement_id": f"id-{code}",
                    "announcement_time": "2024-10-09 00:00:00",
                    "announcement_date": "2024-10-09",
                    "time_precision": "DATE_ONLY",
                    "announcement_title": "可转债转股情况公告",
                })
                out = extract_balance_observations(text, meta)
                self.assertEqual(out.iloc[0]["parse_status"], "PARSED")
                self.assertEqual(out.iloc[0]["bond_code"], code)
                self.assertEqual(out.iloc[0]["effective_date"], date)
                self.assertEqual(
                    float(out.iloc[0]["outstanding_balance_yuan"]),
                    expected,
                )

    def test_ignores_stock_code_mislabelled_by_pdf_page_header(self):
        text = (
            "债券代码：123065，债券简称：宝莱转债。"
            "公司2.19亿元可转换公司债券挂牌交易，"
            "债券证券代码：300246证券简称：宝莱特。"
            "截至2024年9月30日，剩余可转换公司债券票面总金额为"
            "218,775,700元。"
        )
        meta = pd.Series({
            "announcement_id": "id-123065",
            "announcement_time": "2024-10-08 00:00:00",
            "announcement_date": "2024-10-08",
            "time_precision": "DATE_ONLY",
            "announcement_title": "可转债转股情况公告",
        })

        out = extract_balance_observations(text, meta)

        self.assertEqual(out.iloc[0]["parse_status"], "PARSED")
        self.assertEqual(out.iloc[0]["bond_code"], "123065")

    def test_old_disclosure_security_code_identifies_cb_by_prefix(self):
        text = (
            "证券代码：002008，证券简称：大族激光。"
            "证券代码：128035，证券简称：大族转债。"
            "截至2018年9月30日，剩余可转债金额为"
            "2,299,000,000元。"
        )
        meta = pd.Series({
            "announcement_id": "id-128035",
            "announcement_time": "2018-10-08 00:00:00",
            "announcement_date": "2018-10-08",
            "time_precision": "DATE_ONLY",
            "announcement_title": "可转债转股情况公告",
        })

        out = extract_balance_observations(text, meta)

        self.assertEqual(out.iloc[0]["parse_status"], "PARSED")
        self.assertEqual(out.iloc[0]["bond_code"], "128035")

    def test_derives_balance_from_count_only_with_par_value_evidence(self):
        meta = pd.Series({
            "announcement_id": "id-123104",
            "announcement_time": "2024-10-08 00:00:00",
            "announcement_date": "2024-10-08",
            "time_precision": "DATE_ONLY",
            "announcement_title": "可转债转股情况公告",
        })
        text = (
            "债券代码：123104。票面金额：100元/张。"
            "截至2024年9月30日，卫宁转债余额9,699,553张。"
        )

        out = extract_balance_observations(text, meta)

        self.assertEqual(out.iloc[0]["parse_status"], "PARSED")
        self.assertEqual(
            float(out.iloc[0]["outstanding_balance_yuan"]),
            969_955_300.0,
        )
        self.assertEqual(
            out.iloc[0]["parse_pattern"],
            "BOND_COUNT_TIMES_PAR100",
        )

        without_par = extract_balance_observations(
            text.replace("票面金额：100元/张。", ""),
            meta,
        )
        self.assertEqual(without_par.iloc[0]["parse_status"], "REVIEW_PARSE")

    def test_extracts_named_balance_total_face_and_rmb_order_variants(self):
        variants = (
            (
                "债券代码：123107。截至2024年9月30日，"
                "温氏转债剩余总面值为7,723,489,200元。",
                "123107",
                7_723_489_200.0,
            ),
            (
                "债券代码：128133。截至2024年9月30日，"
                "奇正转债余额为799,252,600元。",
                "128133",
                799_252_600.0,
            ),
            (
                "债券代码：127026。截止2024年第三季度末，"
                "尚未转股的超声转债金额为699,694,400人民币元。",
                "127026",
                699_694_400.0,
            ),
            (
                "债券代码：111011。截至2024年9月30日，"
                "尚未转股的冠盛转债金额为人民币403,246,000.00。",
                "111011",
                403_246_000.0,
            ),
        )
        for text, code, expected in variants:
            with self.subTest(code=code):
                meta = pd.Series({
                    "announcement_id": f"id-{code}",
                    "announcement_time": "2024-10-09 00:00:00",
                    "announcement_date": "2024-10-09",
                    "time_precision": "DATE_ONLY",
                    "announcement_title": "2024年第三季度可转债转股情况公告",
                })
                out = extract_balance_observations(text, meta)
                self.assertEqual(out.iloc[0]["parse_status"], "PARSED")
                self.assertEqual(
                    float(out.iloc[0]["outstanding_balance_yuan"]),
                    expected,
                )

    def test_extracts_additional_official_balance_word_orders(self):
        variants = (
            (
                "转债代码：110073。截至2026年6月30日，"
                "公司尚未换股的可转债金额为人民币7,999,026,000元。",
                "110073",
                7_999_026_000.0,
            ),
            (
                "债券代码：110086。截至2026年6月30日，"
                "尚未转股的“精工转债”人民币面值总额为1,999,915,000元。",
                "110086",
                1_999_915_000.0,
            ),
            (
                "债券代码：111021。截至2026年6月30日，"
                "尚未转股的“奥锐转债”面值为人民币812,086,000元。",
                "111021",
                812_086_000.0,
            ),
            (
                "债券代码：123224。截至2026年6月30日，"
                "尚未转股的“宇邦转债”面值总额为284,796,900元。",
                "123224",
                284_796_900.0,
            ),
            (
                "债券代码：123259。截至2026年6月30日，"
                "尚未转股的“锦浪转02”金额为面值人民币1,676,339,900元。",
                "123259",
                1_676_339_900.0,
            ),
            (
                "转债代码：113017。截止2018年9月30日，"
                "公司尚有155,976.80万元债券未转股。",
                "113017",
                1_559_768_000.0,
            ),
        )
        for text, code, expected in variants:
            with self.subTest(code=code):
                meta = pd.Series({
                    "announcement_id": f"id-{code}",
                    "announcement_time": "2026-07-02 00:00:00",
                    "announcement_date": "2026-07-02",
                    "time_precision": "DATE_ONLY",
                    "announcement_title": "可转债转股结果暨股份变动公告",
                })
                out = extract_balance_observations(text, meta)
                self.assertEqual(out.iloc[0]["parse_status"], "PARSED")
                self.assertEqual(out.iloc[0]["bond_code"], code)
                self.assertEqual(
                    float(out.iloc[0]["outstanding_balance_yuan"]),
                    expected,
                )

    def test_uses_explicit_conversion_period_after_summary_balance(self):
        text = (
            "转债代码：110031。公司尚未转股的航信转债金额为"
            "2,399,481,000元。"
            "二、可转债本次转股情况：本次航信转债转股期间为"
            "2018年7月1日至2018年9月30日。"
        )
        meta = pd.Series({
            "announcement_id": "id-110031",
            "announcement_time": "2018-10-10 00:00:00",
            "announcement_date": "2018-10-10",
            "time_precision": "DATE_ONLY",
            "announcement_title": "可转债转股结果暨股份变动公告",
        })

        out = extract_balance_observations(text, meta)

        self.assertEqual(out.iloc[0]["parse_status"], "PARSED")
        self.assertEqual(out.iloc[0]["effective_date"], "2018-09-30")

    def test_extracts_parenthetical_amount_and_cross_checks_par_value(self):
        text = (
            "债券代码：127111。截至2026年6月30日，公司剩余可转债"
            "余额为12,923,589张（1,292,358,900元）。"
        )
        meta = pd.Series({
            "announcement_id": "id-127111",
            "announcement_time": "2026-07-01 00:00:00",
            "announcement_date": "2026-07-01",
            "time_precision": "DATE_ONLY",
            "announcement_title": "2026年第二季度可转债转股情况公告",
        })

        out = extract_balance_observations(text, meta)

        self.assertEqual(out.iloc[0]["parse_status"], "PARSED")
        self.assertEqual(
            float(out.iloc[0]["outstanding_balance_yuan"]),
            1_292_358_900.0,
        )

        conflict = extract_balance_observations(
            text.replace("1,292,358,900", "1,392,358,900"),
            meta,
        )
        self.assertEqual(conflict.iloc[0]["parse_status"], "REVIEW_CONFLICT")

    def test_no_suffix_rmb_pattern_does_not_shadow_wan_yuan(self):
        meta = pd.Series({
            "announcement_id": "id-110060",
            "announcement_time": "2024-10-09 00:00:00",
            "announcement_date": "2024-10-09",
            "time_precision": "DATE_ONLY",
            "announcement_title": "2024年第三季度可转债转股结果公告",
        })
        text = (
            "债券代码：110060。"
            "截至2024年9月30日，尚未转股的天路转债金额为"
            "人民币25,453.60万元，占发行总量的23.42%。"
        )

        out = extract_balance_observations(text, meta)

        self.assertEqual(out.iloc[0]["parse_status"], "PARSED")
        self.assertEqual(
            float(out.iloc[0]["outstanding_balance_yuan"]),
            254_536_000.0,
        )

    def test_trailing_chinese_comma_is_not_part_of_amount(self):
        meta = pd.Series({
            "announcement_id": "id-111011",
            "announcement_time": "2024-10-09 00:00:00",
            "announcement_date": "2024-10-09",
            "time_precision": "DATE_ONLY",
            "announcement_title": "可转债转股结果公告",
        })
        text = (
            "债券代码：111011。"
            "截至2024年9月30日，尚未转股的冠盛转债金额为"
            "人民币403,246,000.00，占发行总量的67.02%。"
        )

        out = extract_balance_observations(text, meta)

        self.assertEqual(out.iloc[0]["parse_status"], "PARSED")
        self.assertEqual(
            float(out.iloc[0]["outstanding_balance_yuan"]),
            403_246_000.0,
        )

    def test_uses_quarter_end_from_specific_quarterly_title_only(self):
        meta = pd.Series({
            "announcement_id": "id-128122",
            "announcement_time": "2024-10-09 00:00:00",
            "announcement_date": "2024-10-09",
            "time_precision": "DATE_ONLY",
            "announcement_title": "2024年第三季度可转换公司债券转股情况公告",
        })
        text = (
            "债券代码：128122。2024年第三季度，"
            "剩余可转债余额为267,846,400元。"
        )

        out = extract_balance_observations(text, meta)

        self.assertEqual(out.iloc[0]["parse_status"], "PARSED")
        self.assertEqual(out.iloc[0]["effective_date"], "2024-09-30")

    def test_transfer_period_end_is_not_used_as_balance_effective_date(self):
        meta = pd.Series({
            "announcement_id": "id-123178",
            "announcement_time": "2024-10-09 00:00:00",
            "announcement_date": "2024-10-09",
            "time_precision": "DATE_ONLY",
            "announcement_title": "2024年第三季度可转换公司债券转股情况公告",
        })
        text = (
            "债券代码：123178。每张面值100元。"
            "转股期限自2024年2月19日至2029年8月7日止。"
            "花园转债剩余11,760,685张。"
        )

        out = extract_balance_observations(text, meta)

        self.assertEqual(out.iloc[0]["parse_status"], "PARSED")
        self.assertEqual(out.iloc[0]["effective_date"], "2024-09-30")

    def test_bounded_observation_period_uses_its_end_date(self):
        meta = pd.Series({
            "announcement_id": "id-113596",
            "announcement_time": "2024-10-09 00:00:00",
            "announcement_date": "2024-10-09",
            "time_precision": "DATE_ONLY",
            "announcement_title": "可转债转股结果暨股份变动公告",
        })
        text = (
            "债券代码：113596。"
            "自2024年6月28日至2024年9月30日期间，"
            "尚未转股的城地转债金额为1,198,395,000元。"
        )

        out = extract_balance_observations(text, meta)

        self.assertEqual(out.iloc[0]["parse_status"], "PARSED")
        self.assertEqual(out.iloc[0]["effective_date"], "2024-09-30")

    def test_conflicting_balances_fail_closed(self):
        text = SAMPLE_TEXT + """
        截至2024年9月30日，尚未转股金额为1,299,914,000元。
        """
        meta = pd.Series({
            "announcement_id": "1221359014",
            "announcement_time": "2024-10-11 00:00:00",
            "announcement_date": "2024-10-11",
            "time_precision": "DATE_ONLY",
            "announcement_title": "季度可转债转股结果暨股份变动公告",
            "pdf_url": "https://static.cninfo.com.cn/example.pdf",
            "pdf_sha256": "abc",
            "source_stock_code": "601208",
        })

        out = extract_balance_observations(text, meta)

        self.assertEqual(len(out), 1)
        self.assertEqual(out.iloc[0]["parse_status"], "REVIEW_CONFLICT")
        self.assertTrue(pd.isna(out.iloc[0]["outstanding_balance_yuan"]))

    def test_same_balance_on_weekend_quarter_end_dates_is_not_conflict(self):
        text = """
        债券代码：123008。
        截至2018年第三季度末，剩余可转债金额为278,421,400元。
        截至2018年9月28日，剩余可转债金额为278,421,400元。
        """
        meta = pd.Series({
            "announcement_id": "id-123008",
            "announcement_time": "2018-10-08 00:00:00",
            "announcement_date": "2018-10-08",
            "time_precision": "DATE_ONLY",
            "announcement_title": "2018年第三季度可转债转股情况公告",
        })

        out = extract_balance_observations(text, meta)

        self.assertEqual(out.iloc[0]["parse_status"], "PARSED")
        self.assertEqual(out.iloc[0]["effective_date"], "2018-09-30")

    def test_same_balance_far_apart_dates_still_conflicts(self):
        text = """
        债券代码：123215。
        截至2024年6月28日，剩余可转债金额为862,970,000元。
        截至2024年第三季度末，剩余可转债金额为862,970,000元。
        """
        meta = pd.Series({
            "announcement_id": "id-123215",
            "announcement_time": "2024-10-08 00:00:00",
            "announcement_date": "2024-10-08",
            "time_precision": "DATE_ONLY",
            "announcement_title": "2024年第三季度可转债转股情况公告",
        })

        out = extract_balance_observations(text, meta)

        self.assertEqual(out.iloc[0]["parse_status"], "REVIEW_CONFLICT")

    def test_invalid_thousands_grouping_is_ignored_as_pdf_artifact(self):
        text = """
        转债代码：118015。
        截至2024年9月30日，尚未转股的可转债金额409,975,000元。
        截至2024年9月30日，尚未转股的可转债金额409,975,0003元。
        """
        meta = pd.Series({
            "announcement_id": "1221340246",
            "announcement_time": "2024-10-09 00:00:00",
            "announcement_date": "2024-10-09",
            "time_precision": "DATE_ONLY",
            "announcement_title": "可转债转股结果暨股份变动公告",
        })

        out = extract_balance_observations(text, meta)

        self.assertEqual(out.iloc[0]["parse_status"], "PARSED")
        self.assertEqual(
            float(out.iloc[0]["outstanding_balance_yuan"]),
            409_975_000.0,
        )

    def test_missing_code_is_review_only(self):
        text = SAMPLE_TEXT.replace("转债代码：113064", "")
        meta = pd.Series({
            "announcement_id": "1221359014",
            "announcement_time": "2024-10-11 00:00:00",
            "announcement_date": "2024-10-11",
            "time_precision": "DATE_ONLY",
            "announcement_title": "季度可转债转股结果暨股份变动公告",
            "pdf_url": "https://static.cninfo.com.cn/example.pdf",
            "pdf_sha256": "abc",
            "source_stock_code": "601208",
        })

        out = extract_balance_observations(text, meta)

        self.assertEqual(len(out), 1)
        self.assertEqual(out.iloc[0]["parse_status"], "REVIEW_IDENTITY")
        self.assertEqual(out.iloc[0]["bond_code"], "")

    def test_named_balance_amount_wins_over_parenthetical_bond_count(self):
        text = (
            "债券代码：127029。票面金额为100元/张。"
            "截至2023年9月30日，“中钢转债”余额为"
            "738,933,700元人民币（即237,244张）。"
        )
        meta = pd.Series({
            "announcement_id": "1217996803",
            "announcement_time": "2023-10-10 00:00:00",
            "announcement_date": "2023-10-10",
            "time_precision": "DATE_ONLY",
            "announcement_title": "2023年第三季度可转债转股情况公告",
        })

        out = extract_balance_observations(text, meta)

        self.assertEqual(out.iloc[0]["parse_status"], "PARSED")
        self.assertEqual(
            float(out.iloc[0]["outstanding_balance_yuan"]),
            738_933_700.0,
        )
        self.assertEqual(out.iloc[0]["parse_pattern"], "NAMED_CB_BALANCE")

    def test_specific_quarter_title_corrects_stale_body_date(self):
        text = (
            "债券代码：123045。"
            "截至2022年3月31日，雷迪转债尚有1,659,944张，"
            "剩余可转债金额为16,599.44万元。"
        )
        meta = pd.Series({
            "announcement_id": "1213916237",
            "announcement_time": "2022-07-01 16:16:21",
            "announcement_date": "2022-07-01",
            "time_precision": "TIMESTAMP",
            "announcement_title": "2022年第二季度可转换公司债券转股情况公告",
        })

        out = extract_balance_observations(text, meta)

        self.assertEqual(out.iloc[0]["parse_status"], "PARSED")
        self.assertEqual(out.iloc[0]["effective_date"], "2022-06-30")

    def test_conflicting_paired_count_and_amount_fails_closed(self):
        text = (
            "债券代码：124024。"
            "截至2025年3月31日，铜陵定02剩余可转债张数为"
            "21,419,990张（剩余金额为32,141,999,000.00元）。"
        )
        meta = pd.Series({
            "announcement_id": "1222982846",
            "announcement_time": "2025-04-02 00:00:00",
            "announcement_date": "2025-04-02",
            "time_precision": "DATE_ONLY",
            "announcement_title": "关于2025年第一季度可转换公司债券转股情况的公告",
        })

        out = extract_balance_observations(text, meta)

        self.assertEqual(out.iloc[0]["parse_status"], "REVIEW_CONFLICT")

    def test_correction_announcement_uses_corrected_section(self):
        text = (
            "债券代码：123093。"
            "更正前：截至2021年第三季度末，剩余可转债金额为"
            "248,530,000.00元。"
            "更正后：截至2021年第三季度末，剩余可转债金额为"
            "249,985,300.00元。"
        )
        meta = pd.Series({
            "announcement_id": "1211242719",
            "announcement_time": "2021-10-12 15:46:56",
            "announcement_date": "2021-10-12",
            "time_precision": "TIMESTAMP",
            "announcement_title": (
                "江苏金陵体育器材股份有限公司关于2021年第三季度"
                "可转债转股情况的更正公告"
            ),
        })

        out = extract_balance_observations(text, meta)

        self.assertEqual(out.iloc[0]["parse_status"], "PARSED")
        self.assertEqual(
            float(out.iloc[0]["outstanding_balance_yuan"]),
            249_985_300.0,
        )
        self.assertEqual(out.iloc[0]["revision_version"], "CORRECTED")


class BalanceRawArchiveTest(unittest.TestCase):
    def test_archives_exact_query_identity_and_response(self):
        page = {"announcements": [{"announcementId": "1"}], "totalpages": 1}
        with tempfile.TemporaryDirectory() as tmp:
            path = _archive_cninfo_page(
                page,
                keyword="转股结果暨股份变动",
                start_date=dt.date(2024, 1, 1),
                end_date=dt.date(2024, 3, 31),
                page_num=1,
                fetched_at="2026-07-28T12:00:00+08:00",
                raw_query_dir=Path(tmp),
            )

            stored = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(stored["response"], page)
            self.assertEqual(stored["page_num"], 1)
            self.assertEqual(stored["start_date"], "2024-01-01")
            self.assertIn("query_version", stored)


class BalanceDiscoveryCheckpointTest(unittest.TestCase):
    def test_checkpoint_is_per_query_and_rerun_makes_no_network_calls(self):
        calls: list[tuple] = []

        def fake_fetch(keyword, start_date, end_date, **kwargs):
            calls.append((keyword, start_date, end_date))
            return pd.DataFrame(columns=METADATA_COLUMNS)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            kwargs = {
                "start": "2024-01-01",
                "end": "2024-01-04",
                "keywords": ("关键词A", "关键词B"),
                "chunk_days": 2,
                "metadata_path": root / "metadata.csv",
                "coverage_path": root / "coverage.json",
                "raw_query_dir": root / "raw",
                "workers": 2,
            }
            with patch(
                "src.data.fetch_balance_history.fetch_cninfo_window",
                side_effect=fake_fetch,
            ):
                discover(**kwargs)
                first_count = len(calls)
                discover(**kwargs)

            self.assertEqual(first_count, 4)
            self.assertEqual(len(calls), 4)
            state = json.loads(
                (root / "coverage.json").read_text(encoding="utf-8")
            )
            self.assertTrue(state["complete"])
            self.assertEqual(len(state["completed_queries"]), 4)


class BalanceParserVersionTest(unittest.TestCase):
    def test_old_parser_output_is_replaced_by_current_parser(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            metadata_path = root / "metadata.csv"
            observations_path = root / "observations.csv"
            pdf_dir = root / "pdf"
            metadata = pd.DataFrame([{
                **{column: "" for column in METADATA_COLUMNS},
                "source": "CNINFO",
                "source_stock_code": "601208",
                "announcement_id": "1221359014",
                "announcement_time": "2024-10-11 00:00:00",
                "announcement_date": "2024-10-11",
                "time_precision": "DATE_ONLY",
                "announcement_title": "可转债转股结果暨股份变动公告",
                "document_type": "PERIODIC_CONVERSION",
                "pdf_url": "https://example.test/a.pdf",
            }])
            metadata.to_csv(metadata_path, index=False, encoding="utf-8-sig")
            old = pd.DataFrame([{
                **{column: "" for column in OBSERVATION_COLUMNS},
                "source_announcement_id": "1221359014",
                "bond_code": "999999",
                "parse_status": "PARSED",
                "parse_version": "old_parser",
            }])
            old.to_csv(observations_path, index=False, encoding="utf-8-sig")

            with (
                patch(
                    "src.data.fetch_balance_history._download_pdf",
                    return_value=b"%PDF-fake",
                ),
                patch(
                    "src.data.fetch_balance_history._extract_pdf_text",
                    return_value=SAMPLE_TEXT,
                ),
            ):
                _, observations = parse_documents(
                    metadata_path=metadata_path,
                    observations_path=observations_path,
                    pdf_dir=pdf_dir,
                    sleep_sec=0,
                    workers=1,
                )

            self.assertEqual(len(observations), 1)
            self.assertEqual(observations.iloc[0]["bond_code"], "113064")
            self.assertEqual(
                observations.iloc[0]["parse_version"],
                PARSE_VERSION,
            )


class BalanceCoverageAuditTest(unittest.TestCase):
    def test_gate_fails_when_historical_or_delisted_coverage_is_missing(self):
        observations = pd.DataFrame([{
            **{column: "" for column in OBSERVATION_COLUMNS},
            "source_announcement_id": "a",
            "bond_code": "123001",
            "effective_date": "2024-03-31",
            "first_public_at": "2024-04-02 18:00:00",
            "outstanding_balance_yuan": "500000000",
            "parse_status": "PARSED",
            "parse_version": PARSE_VERSION,
        }])
        universe = pd.DataFrame([
            {
                "bond_code": "123001",
                "conv_start_date": "2024-01-01",
                "last_trade_date": "",
            },
            {
                "bond_code": "123002",
                "conv_start_date": "2024-01-01",
                "last_trade_date": "2024-06-30",
            },
        ])

        audit = audit_balance_coverage(
            observations,
            universe,
            as_of="2024-12-31",
            min_coverage=0.8,
        )

        self.assertEqual(audit["historical_bond_count"], 2)
        self.assertEqual(audit["historical_covered_bond_count"], 1)
        self.assertEqual(audit["delisted_bond_count"], 1)
        self.assertEqual(audit["delisted_covered_bond_count"], 0)
        self.assertFalse(audit["gate_pass"])

    def test_effective_date_after_publication_is_rejected(self):
        observations = pd.DataFrame([{
            **{column: "" for column in OBSERVATION_COLUMNS},
            "source_announcement_id": "a",
            "bond_code": "123001",
            "effective_date": "2024-04-03",
            "first_public_at": "2024-04-02 18:00:00",
            "outstanding_balance_yuan": "500000000",
            "parse_status": "PARSED",
            "parse_version": PARSE_VERSION,
        }])
        universe = pd.DataFrame([{
            "bond_code": "123001",
            "conv_start_date": "2024-01-01",
            "last_trade_date": "",
        }])

        audit = audit_balance_coverage(
            observations,
            universe,
            as_of="2024-12-31",
        )

        self.assertEqual(audit["chronology_violation_count"], 1)
        self.assertEqual(audit["valid_observation_count"], 0)
        self.assertFalse(audit["gate_pass"])

    def test_audit_lag_allows_quarterly_announcement_after_period_end(self):
        observations = pd.DataFrame([{
            **{column: "" for column in OBSERVATION_COLUMNS},
            "source_announcement_id": "a",
            "bond_code": "123001",
            "effective_date": "2024-03-31",
            "first_public_at": "2024-04-02 18:00:00",
            "outstanding_balance_yuan": "500000000",
            "parse_status": "PARSED",
            "parse_version": PARSE_VERSION,
        }])
        universe = pd.DataFrame([{
            "bond_code": "123001",
            "conv_start_date": "2024-01-01",
            "last_trade_date": "",
        }])

        no_lag = audit_balance_coverage(
            observations,
            universe,
            as_of="2024-06-30",
            panel_start="2024-01-01",
            freshness_days=120,
            audit_lag_days=0,
        )
        with_lag = audit_balance_coverage(
            observations,
            universe,
            as_of="2024-06-30",
            panel_start="2024-01-01",
            freshness_days=120,
            audit_lag_days=15,
        )

        self.assertEqual(
            no_lag["quarterly_coverage"][0]["coverage"],
            0.0,
        )
        self.assertEqual(
            with_lag["quarterly_coverage"][0]["coverage"],
            1.0,
        )


if __name__ == "__main__":
    unittest.main()
