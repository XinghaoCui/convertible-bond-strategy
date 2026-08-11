from __future__ import annotations

import datetime as dt
import json
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src.data.exchange_announcements import (
    SZSE_SEARCH_TERMS,
    _call_with_wall_deadline,
    _read_response_with_deadline,
    fetch_sse_announcements,
    fetch_szse_announcements,
)
from src.data.fetch_redemption_announcements import (
    QUERY_VERSION,
    _read_cache,
    _source_coverage_state,
    run,
)


class ExchangeFetcherTest(unittest.TestCase):
    def test_request_deadline_covers_work_before_response_body(self):
        release = threading.Event()
        try:
            with self.assertRaisesRegex(TimeoutError, "request exceeded"):
                _call_with_wall_deadline(
                    lambda: release.wait(timeout=1.0),
                    wall_seconds=0.01,
                )
        finally:
            release.set()

    def test_response_reader_enforces_wall_clock_deadline(self):
        class TrickleResponse:
            def read(self, _size):
                return b"x"

        with patch(
            "src.data.exchange_announcements.time.monotonic",
            side_effect=[0.0, 0.0, 46.0],
        ):
            with self.assertRaisesRegex(TimeoutError, "wall deadline"):
                _read_response_with_deadline(TrickleResponse())

    def test_response_reader_returns_complete_chunks_before_deadline(self):
        class ChunkedResponse:
            def __init__(self):
                self.chunks = iter([b'{"ok":', b"true}", b""])

            def read(self, _size):
                raise AssertionError("buffer-filling read must not be used")

            def read1(self, _size):
                return next(self.chunks)

        with patch(
            "src.data.exchange_announcements.time.monotonic",
            return_value=0.0,
        ):
            payload = _read_response_with_deadline(ChunkedResponse())

        self.assertEqual(payload, b'{"ok":true}')

    def test_sse_fetches_every_page_and_builds_official_links(self):
        calls: list[tuple[str, dict[str, object]]] = []

        def requester(method, _url, data):
            calls.append((method, dict(data)))
            page = int(data["pageHelp.pageNo"])
            rows = [
                {
                    "security_Code": "603733", "SECURITY_NAME": "仙鹤股份",
                    "title": "关于实施鹤21转债赎回暨摘牌的公告",
                    "SSEDate": "2026-07-13", "ORG_BULLETIN_ID": f"id{index}",
                    "URL": f"/disclosure/{index}.pdf",
                }
                for index in ([1, 2] if page == 1 else [3])
            ]
            return {"result": rows, "pageHelp": {"total": 3}}

        with patch("src.data.exchange_announcements.SSE_PAGE_SIZE", 2):
            frame = fetch_sse_announcements(
                dt.date(2026, 7, 1), dt.date(2026, 7, 13), requester=requester,
            )

        self.assertEqual(len(calls), 2)
        self.assertTrue(all(method == "GET" for method, _ in calls))
        self.assertEqual(len(frame), 3)
        self.assertTrue(frame["公告链接"].str.startswith("https://static.sse.com.cn/").all())
        self.assertTrue(frame["source"].eq("SSE").all())
        self.assertEqual(frame.attrs["request_count"], 2)

    def test_sse_splits_ranges_to_the_official_three_month_limit(self):
        calls = []

        def requester(_method, _url, data):
            calls.append((data["beginDate"], data["endDate"]))
            return {"result": [], "pageHelp": {"total": 0}}

        fetch_sse_announcements(
            dt.date(2026, 1, 1), dt.date(2026, 4, 5), requester=requester,
        )
        self.assertEqual(calls, [("2026-01-01", "2026-03-31"),
                                 ("2026-04-01", "2026-04-05")])

    def test_sse_requires_declared_integer_total(self):
        for page_help in ({}, {"total": "1"}, {"total": True}):
            with self.subTest(page_help=page_help):
                with self.assertRaisesRegex(RuntimeError, "total"):
                    fetch_sse_announcements(
                        dt.date(2026, 7, 1),
                        dt.date(2026, 7, 1),
                        requester=lambda *_: {"result": [], "pageHelp": page_help},
                    )

    def test_sse_business_error_cannot_masquerade_as_empty_result(self):
        payload = {
            "success": False,
            "message": "business query failed",
            "result": [],
            "pageHelp": {"total": 0},
        }
        with self.assertRaisesRegex(RuntimeError, "business error"):
            fetch_sse_announcements(
                dt.date(2026, 7, 1),
                dt.date(2026, 7, 1),
                requester=lambda *_: payload,
            )

    def test_sse_total_change_and_duplicate_record_fail_closed(self):
        row = {
            "security_Code": "603733", "SECURITY_NAME": "issuer",
            "title": "notice", "SSEDate": "2026-07-13",
            "ORG_BULLETIN_ID": "one", "URL": "/disclosure/one.pdf",
        }

        def total_changes(_method, _url, data):
            total = 2 if int(data["pageHelp.pageNo"]) == 1 else 3
            return {"result": [row], "pageHelp": {"total": total}}

        with patch("src.data.exchange_announcements.SSE_PAGE_SIZE", 1):
            with self.assertRaisesRegex(RuntimeError, "total changed"):
                fetch_sse_announcements(
                    dt.date(2026, 7, 1), dt.date(2026, 7, 1),
                    requester=total_changes,
                )
            with self.assertRaisesRegex(RuntimeError, "duplicate"):
                fetch_sse_announcements(
                    dt.date(2026, 7, 1), dt.date(2026, 7, 1),
                    requester=lambda *_: {"result": [row], "pageHelp": {"total": 2}},
                )

    def test_szse_filters_to_cb_issuers_paginates_and_deduplicates_keywords(self):
        universe = pd.DataFrame([
            {"bond_code": "123999", "stock_code": "300740"},
            {"bond_code": "113632", "stock_code": "603733"},
        ])
        calls: list[dict[str, object]] = []

        def row(index: int) -> dict:
            return {
                "annId": index, "title": f"水羊股份：关于水羊转债赎回的第{index}次公告",
                "publishTime": "2026-07-13 00:00:00",
                "attachPath": f"/disc/finalpage/{index}.PDF",
                "secCode": ["300740"], "secName": ["水羊股份"],
            }

        def requester(method, _url, data):
            self.assertEqual(method, "POST")
            calls.append(dict(data))
            term = data["searchKey"][0]
            page = int(data["pageNum"])
            if term == "转债":
                return {"announceCount": 3,
                        "data": [row(1), row(2)] if page == 1 else [row(3)]}
            return {"announceCount": 1, "data": [row(1)]}

        with patch("src.data.exchange_announcements.SZSE_PAGE_SIZE", 2):
            frame = fetch_szse_announcements(
                dt.date(2026, 7, 1), dt.date(2026, 7, 13), universe,
                requester=requester,
            )

        self.assertEqual(len(calls), len(SZSE_SEARCH_TERMS) + 1)
        self.assertEqual({call["searchKey"][0] for call in calls}, set(SZSE_SEARCH_TERMS))
        self.assertTrue(all(call["stock"] == ["300740"] for call in calls))
        self.assertEqual(len(frame), 3)
        self.assertTrue(frame["公告链接"].str.startswith(
            "https://disc.static.szse.cn/download/disc/"
        ).all())
        self.assertTrue(frame["source"].eq("SZSE").all())

    def test_szse_searches_turn2_and_cash_settlement_titles(self):
        universe = pd.DataFrame([
            {"bond_code": "127033", "stock_code": "002822"},
        ])

        def requester(_method, _url, data):
            term = data["searchKey"][0]
            rows = []
            if term == "转2":
                rows = [{
                    "annId": 1,
                    "title": "关于中装转2现金清偿的公告",
                    "publishTime": "2026-02-11",
                    "attachPath": "/disc/settlement.PDF",
                    "secCode": ["002822"],
                    "secName": ["中装建设"],
                }]
            return {"announceCount": len(rows), "data": rows}

        frame = fetch_szse_announcements(
            dt.date(2026, 2, 1),
            dt.date(2026, 2, 20),
            universe,
            requester=requester,
        )

        self.assertEqual(len(frame), 1)
        self.assertIn("中装转2现金清偿", frame.iloc[0]["公告标题"])
        self.assertNotIn("清偿", SZSE_SEARCH_TERMS)

    def test_szse_keeps_distinct_attachments_for_same_announcement(self):
        universe = pd.DataFrame([
            {"bond_code": "123999", "stock_code": "300740"},
        ])

        def requester(_method, _url, data):
            term = data["searchKey"][0]
            attachments = {
                "转债": ("/disc/notice.PDF", "水羊转债赎回公告"),
                "可转换": ("/disc/appendix.PDF", "水羊转债赎回公告附件"),
            }
            if term not in attachments:
                return {"announceCount": 0, "data": []}
            attachment, title = attachments[term]
            return {"announceCount": 1, "data": [{
                "annId": 7,
                "title": title,
                "publishTime": "2026-07-13",
                "attachPath": attachment,
                "secCode": ["300740"],
                "secName": ["水羊股份"],
            }]}

        frame = fetch_szse_announcements(
            dt.date(2026, 7, 1),
            dt.date(2026, 7, 13),
            universe,
            requester=requester,
        )

        self.assertEqual(len(frame), 2)
        self.assertEqual(set(frame["source_announcement_id"]), {
            "7:/disc/notice.PDF",
            "7:/disc/appendix.PDF",
        })

    def test_szse_same_attachment_conflict_fails_closed(self):
        universe = pd.DataFrame([
            {"bond_code": "123999", "stock_code": "300740"},
        ])

        def requester(_method, _url, data):
            term = data["searchKey"][0]
            if term == "转债":
                title = "水羊转债赎回公告"
            elif term == "可转换":
                title = "水羊转债赎回实施公告"
            else:
                return {"announceCount": 0, "data": []}
            return {"announceCount": 1, "data": [{
                "annId": 8,
                "title": title,
                "publishTime": "2026-07-13",
                "attachPath": "/disc/notice.PDF",
                "secCode": ["300740"],
                "secName": ["水羊股份"],
            }]}

        with self.assertRaisesRegex(RuntimeError, "conflicting content"):
            fetch_szse_announcements(
                dt.date(2026, 7, 1),
                dt.date(2026, 7, 13),
                universe,
                requester=requester,
            )

    def test_szse_pagination_keeps_distinct_attachments(self):
        universe = pd.DataFrame([
            {"bond_code": "123999", "stock_code": "300740"},
        ])

        def requester(_method, _url, data):
            if data["searchKey"][0] != "转债":
                return {"announceCount": 0, "data": []}
            page = int(data["pageNum"])
            attachment = "/disc/one.PDF" if page == 1 else "/disc/two.PDF"
            return {"announceCount": 2, "data": [{
                "annId": 9,
                "title": "水羊转债赎回公告",
                "publishTime": "2026-07-13",
                "attachPath": attachment,
                "secCode": ["300740"],
                "secName": ["水羊股份"],
            }]}

        with patch("src.data.exchange_announcements.SZSE_PAGE_SIZE", 1):
            frame = fetch_szse_announcements(
                dt.date(2026, 7, 1),
                dt.date(2026, 7, 13),
                universe,
                requester=requester,
            )

        self.assertEqual(len(frame), 2)
        self.assertEqual(set(frame["source_announcement_id"]), {
            "9:/disc/one.PDF",
            "9:/disc/two.PDF",
        })

    def test_repeated_szse_page_fails_closed(self):
        universe = pd.DataFrame([{"bond_code": "123999", "stock_code": "300740"}])
        duplicate = {
            "annId": 1, "title": "水羊转债赎回公告",
            "publishTime": "2026-07-13", "attachPath": "/disc/one.PDF",
            "secCode": ["300740"], "secName": ["水羊股份"],
        }

        def requester(_method, _url, _data):
            return {"announceCount": 2, "data": [duplicate]}

        with patch("src.data.exchange_announcements.SZSE_PAGE_SIZE", 1):
            with self.assertRaisesRegex(RuntimeError, "duplicate"):
                fetch_szse_announcements(
                    dt.date(2026, 7, 1), dt.date(2026, 7, 13), universe,
                    requester=requester,
                )

    def test_szse_requires_declared_integer_announce_count(self):
        universe = pd.DataFrame([{"bond_code": "123999", "stock_code": "300740"}])
        for payload in ({"data": []}, {"announceCount": "0", "data": []},
                        {"announceCount": False, "data": []}):
            with self.subTest(payload=payload):
                with self.assertRaisesRegex(RuntimeError, "announceCount"):
                    fetch_szse_announcements(
                        dt.date(2026, 7, 1), dt.date(2026, 7, 1), universe,
                        requester=lambda *_: payload,
                    )

    def test_szse_business_error_cannot_masquerade_as_empty_result(self):
        universe = pd.DataFrame([
            {"bond_code": "123999", "stock_code": "300740"},
        ])
        for error_state in (
            {"status": "error"},
            {"status": False},
            {"code": -1},
        ):
            with self.subTest(error_state=error_state):
                payload = {
                    **error_state,
                    "message": "business query failed",
                    "announceCount": 0,
                    "data": [],
                }
                with self.assertRaisesRegex(RuntimeError, "business error"):
                    fetch_szse_announcements(
                        dt.date(2026, 7, 1),
                        dt.date(2026, 7, 1),
                        universe,
                        requester=lambda *_: payload,
                    )

    def test_szse_total_change_fails_closed(self):
        universe = pd.DataFrame([{"bond_code": "123999", "stock_code": "300740"}])
        row = {
            "annId": 1, "title": "notice", "publishTime": "2026-07-13",
            "attachPath": "/disc/one.PDF", "secCode": ["300740"],
            "secName": ["issuer"],
        }

        def requester(_method, _url, data):
            total = 2 if int(data["pageNum"]) == 1 else 3
            return {"announceCount": total, "data": [row]}

        with patch("src.data.exchange_announcements.SZSE_PAGE_SIZE", 1):
            with self.assertRaisesRegex(RuntimeError, "total changed"):
                fetch_szse_announcements(
                    dt.date(2026, 7, 1), dt.date(2026, 7, 1), universe,
                    requester=requester,
                )


class MultiSourceGuardTest(unittest.TestCase):
    @staticmethod
    def _universe(path: Path) -> None:
        pd.DataFrame([{
            "bond_code": "113632", "bond_name": "鹤21转债",
            "stock_code": "603733", "stock_name": "仙鹤股份",
            "redeem_status": "", "last_trade_date": "2026-07-21",
        }]).to_csv(path, index=False)

    @staticmethod
    def _raw(source: str) -> pd.DataFrame:
        return pd.DataFrame([{
            "代码": "603733", "简称": "仙鹤股份",
            "公告标题": "关于实施鹤21转债赎回暨摘牌的公告",
            "公告时间": "2026-07-13", "公告链接": f"https://example.test/{source}",
            "source": source, "source_announcement_id": f"{source}-1",
        }])

    def test_exchange_source_can_block_before_cninfo_and_jsl(self):
        today = dt.date(2026, 7, 14)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            universe = root / "universe.csv"
            self._universe(universe)
            guard = run(
                universe, root / "guard.csv", root / "cache.csv", today=today,
                coverage_path=root / "coverage.json",
                source_fetchers={
                    "CNINFO": lambda *_: pd.DataFrame(),
                    "SSE": lambda *_: self._raw("SSE"),
                    "SZSE": lambda *_: pd.DataFrame(),
                },
            )
            coverage = json.loads((root / "coverage.json").read_text(encoding="utf-8"))

        self.assertEqual(guard.iloc[0]["risk_action"], "EXIT_BLOCK_BUY")
        self.assertEqual(guard.iloc[0]["announcement_source"], "SSE")
        self.assertEqual(guard.iloc[0]["jsl_status"], "")
        self.assertEqual(coverage["query_version"], QUERY_VERSION)
        self.assertEqual(set(coverage["sources"]), {"CNINFO", "SSE", "SZSE"})

    def test_direct_exchange_evidence_wins_tie_and_keeps_cross_confirmation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            universe = root / "universe.csv"
            self._universe(universe)
            guard = run(
                universe, root / "guard.csv", root / "cache.csv",
                today=dt.date(2026, 7, 14), coverage_path=root / "coverage.json",
                source_fetchers={
                    "CNINFO": lambda *_: self._raw("CNINFO"),
                    "SSE": lambda *_: self._raw("SSE"),
                    "SZSE": lambda *_: pd.DataFrame(),
                },
            )

        self.assertEqual(guard.iloc[0]["announcement_source"], "SSE")
        self.assertEqual(guard.iloc[0]["evidence_sources"], "CNINFO,SSE")

    def test_one_source_failure_does_not_commit_any_artifact(self):
        initial = {"query_version": "old", "complete": True}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            universe = root / "universe.csv"
            coverage = root / "coverage.json"
            self._universe(universe)
            coverage.write_text(json.dumps(initial), encoding="utf-8")

            def fail(*_args):
                raise RuntimeError("sse unavailable")

            with patch("src.data.fetch_redemption_announcements.time.sleep") as sleep:
                with self.assertRaisesRegex(RuntimeError, "sse unavailable"):
                    run(
                        universe, root / "guard.csv", root / "cache.csv",
                        today=dt.date(2026, 7, 14), coverage_path=coverage,
                        source_fetchers={
                            "CNINFO": lambda *_: pd.DataFrame(),
                            "SSE": fail,
                            "SZSE": lambda *_: pd.DataFrame(),
                        },
                    )
            self.assertEqual(sleep.call_count, 2)
            self.assertEqual(json.loads(coverage.read_text(encoding="utf-8")), initial)
            self.assertFalse((root / "guard.csv").exists())
            self.assertFalse((root / "cache.csv").exists())

    def test_transient_source_failure_retries_then_commits(self):
        today = dt.date(2026, 7, 14)
        attempts = {"CNINFO": 0}

        def flaky_cninfo(*_args):
            attempts["CNINFO"] += 1
            if attempts["CNINFO"] < 3:
                raise RuntimeError("temporary empty response")
            return pd.DataFrame()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            universe = root / "universe.csv"
            self._universe(universe)
            with patch("src.data.fetch_redemption_announcements.time.sleep") as sleep:
                run(
                    universe, root / "guard.csv", root / "cache.csv",
                    today=today, coverage_path=root / "coverage.json",
                    source_fetchers={
                        "CNINFO": flaky_cninfo,
                        "SSE": lambda *_: pd.DataFrame(),
                        "SZSE": lambda *_: pd.DataFrame(),
                    },
                )
            coverage = json.loads(
                (root / "coverage.json").read_text(encoding="utf-8")
            )

        self.assertEqual(attempts["CNINFO"], 3)
        self.assertEqual([call.args[0] for call in sleep.call_args_list], [1.0, 3.0])
        self.assertEqual(coverage["covered_through"], today.isoformat())
        self.assertTrue(coverage["complete"])

    def test_wrapper_upgrade_keeps_each_source_versioned_coverage(self):
        coverage = {
            "query_version": "older_wrapper",
            "sources": {
                "CNINFO": {
                    "query_version": "cninfo_market_v1",
                    "coverage_start": "2025-11-14",
                    "covered_through": "2026-08-02",
                    "complete": True,
                }
            },
        }
        state = _source_coverage_state(coverage, "CNINFO")
        self.assertEqual(state["covered_through"], "2026-08-02")
        self.assertEqual(state["query_version"], "cninfo_market_v1")

    def test_cached_titles_are_reclassified_without_overwriting_unknowns(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "cache.csv"
            pd.DataFrame([
                {
                    "bond_code": "127033",
                    "announcement_title": "关于中装转2现金清偿的公告",
                    "official_status": "UNKNOWN",
                    "source": "SZSE",
                },
                {
                    "bond_code": "123999",
                    "announcement_title": "人工核验但标题无法自动分类",
                    "official_status": "OFFICIAL_REDEEM",
                    "source": "CNINFO",
                },
            ]).to_csv(path, index=False)

            cache = _read_cache(path)

        statuses = cache.set_index("bond_code")["official_status"]
        self.assertEqual(statuses["127033"], "OFFICIAL_DEFAULT")
        self.assertEqual(statuses["123999"], "OFFICIAL_REDEEM")


if __name__ == "__main__":
    unittest.main()
