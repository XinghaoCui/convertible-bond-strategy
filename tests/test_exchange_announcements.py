from __future__ import annotations

import datetime as dt
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from src.data.exchange_announcements import (
    SZSE_SEARCH_TERMS, fetch_sse_announcements, fetch_szse_announcements,
)
from src.data.fetch_redemption_announcements import QUERY_VERSION, run


class ExchangeFetcherTest(unittest.TestCase):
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

        self.assertEqual(len(calls), 3)
        self.assertEqual({call["searchKey"][0] for call in calls}, set(SZSE_SEARCH_TERMS))
        self.assertTrue(all(call["stock"] == ["300740"] for call in calls))
        self.assertEqual(len(frame), 3)
        self.assertTrue(frame["公告链接"].str.startswith(
            "https://disc.static.szse.cn/download/disc/"
        ).all())
        self.assertTrue(frame["source"].eq("SZSE").all())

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
            with self.assertRaisesRegex(RuntimeError, "分页重复"):
                fetch_szse_announcements(
                    dt.date(2026, 7, 1), dt.date(2026, 7, 13), universe,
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
            self.assertEqual(json.loads(coverage.read_text(encoding="utf-8")), initial)
            self.assertFalse((root / "guard.csv").exists())
            self.assertFalse((root / "cache.csv").exists())


if __name__ == "__main__":
    unittest.main()
