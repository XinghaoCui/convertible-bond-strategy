from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.data.corporate_actions import apply_permanent_blocks, executable_actions, load_history
from src.data.fetch_corporate_action_history import (
    EVENT_COLUMNS,
    HISTORY_QUERY_VERSION,
    build_event_rows,
    classify_stage,
    run,
)
from src.data.fetch_redemption_announcements import classify_title


class CorporateActionClassificationTest(unittest.TestCase):
    def test_extended_event_families_and_stages(self):
        self.assertEqual(classify_title("可转债回售实施的提示性公告"), "OFFICIAL_PUT")
        self.assertEqual(classify_title("可转债未能按期兑付及违约处置公告"), "OFFICIAL_DEFAULT")
        self.assertEqual(classify_title("可转换公司债券2026年付息公告"), "OFFICIAL_COUPON")
        self.assertEqual(
            classify_stage("关于实施甲转债赎回暨摘牌的第一次提示性公告", "OFFICIAL_REDEEM"),
            "IMPLEMENTATION",
        )
        self.assertEqual(
            classify_stage("关于不提前赎回甲转债的公告", "OFFICIAL_NO_REDEEM"),
            "DECISION",
        )


class CorporateActionHistoryCheckpointTest(unittest.TestCase):
    @staticmethod
    def _universe(path: Path) -> None:
        pd.DataFrame([{
            "bond_code": "110001", "bond_name": "甲转债",
            "stock_code": "600001", "stock_name": "甲公司",
        }]).to_csv(path, index=False)

    @staticmethod
    def _raw(start: str) -> pd.DataFrame:
        return pd.DataFrame([{
            "代码": "600001", "简称": "甲公司",
            "公告标题": "关于提前赎回甲转债的公告",
            "公告时间": pd.Timestamp(start).strftime("%Y-%m-%d"),
            "公告链接": (
                "http://www.cninfo.com.cn/new/disclosure/detail?"
                f"stockCode=600001&announcementId=12{start}&orgId=x"
            ),
        }])

    def test_chunks_commit_and_resume_without_refetch(self):
        calls = []

        def fetch(keyword, start, end):
            calls.append((keyword, start, end))
            return self._raw(start) if keyword == "赎回" else pd.DataFrame()

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            universe = root / "universe.csv"
            self._universe(universe)
            kwargs = dict(
                start="2026-01-01", end="2026-01-04", keywords=("赎回", "到期"),
                chunk_days=2, fetcher=fetch, universe_path=universe,
                raw_path=root / "raw.csv", event_path=root / "events.csv",
                coverage_path=root / "coverage.json",
            )
            first = run(**kwargs)
            call_count = len(calls)
            second = run(**kwargs)
            state = json.loads((root / "coverage.json").read_text(encoding="utf-8"))

        self.assertEqual(call_count, 4)
        self.assertEqual(len(calls), call_count)
        self.assertEqual(len(first), 2)
        self.assertEqual(len(second), 2)
        self.assertTrue(state["complete"])
        self.assertEqual(state["covered_through"], "2026-01-04")
        self.assertEqual(state["query_version"], HISTORY_QUERY_VERSION)

    def test_failed_second_chunk_does_not_advance_checkpoint(self):
        def fetch(keyword, start, end):
            if start == "20260103" and keyword == "赎回":
                raise RuntimeError("network down")
            return self._raw(start) if keyword == "赎回" else pd.DataFrame()

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            universe = root / "universe.csv"
            self._universe(universe)
            with self.assertRaisesRegex(RuntimeError, "network down"):
                run(
                    start="2026-01-01", end="2026-01-04", keywords=("赎回", "到期"),
                    chunk_days=2, fetcher=fetch, universe_path=universe,
                    raw_path=root / "raw.csv", event_path=root / "events.csv",
                    coverage_path=root / "coverage.json",
                )
            state = json.loads((root / "coverage.json").read_text(encoding="utf-8"))

        self.assertEqual(state["covered_through"], "2026-01-02")
        self.assertFalse(state["complete"])

    def test_all_keyword_empty_window_fails_closed(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            universe = root / "universe.csv"
            self._universe(universe)
            with self.assertRaisesRegex(RuntimeError, "全部为空"):
                run(
                    start="2026-01-01", end="2026-01-02", keywords=("赎回",),
                    fetcher=lambda *_: pd.DataFrame(), universe_path=universe,
                    raw_path=root / "raw.csv", event_path=root / "events.csv",
                    coverage_path=root / "coverage.json",
                )
            self.assertFalse((root / "coverage.json").exists())


class CorporateActionStrictIdentityTest(unittest.TestCase):
    def test_ambiguous_document_never_becomes_executable(self):
        raw = pd.DataFrame([{
            "source_stock_code": "600001", "source_stock_name": "甲公司",
            "announcement_id": "1234567890", "announcement_date": "2026-01-02",
            "announcement_title": "关于提前赎回可转换公司债券的公告",
            "announcement_url": "https://example.test/1234567890.PDF",
            "query_keyword": "赎回", "fetched_at": "2026-01-02T20:00:00",
        }])
        universe = pd.DataFrame([
            {"bond_code": "110001", "bond_name": "甲转债", "stock_code": "600001", "stock_name": "甲公司"},
            {"bond_code": "110002", "bond_name": "甲转2", "stock_code": "600001", "stock_name": "甲公司"},
        ])
        events = build_event_rows(raw, universe, "2026-01-02T20:00:00")

        self.assertTrue(events["status"].eq("REVIEW_ONLY").all())
        self.assertTrue(executable_actions(events).empty)

    def test_formal_event_blocks_from_known_date(self):
        events = pd.DataFrame([{
            **{column: "" for column in EVENT_COLUMNS},
            "event_id": "e1", "announcement_id": "1", "bond_code": "110001",
            "event_type": "OFFICIAL_REDEEM", "action": "EXIT_BLOCK_BUY",
            "known_at": "2026-01-02", "match_state": "MATCHED", "status": "ACTIVE",
        }])
        idx = pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-05"])
        eligible = pd.DataFrame(True, index=idx, columns=["110001", "110002"])

        out = apply_permanent_blocks(eligible, events)

        self.assertTrue(bool(out.loc[idx[0], "110001"]))
        self.assertFalse(bool(out.loc[idx[1], "110001"]))
        self.assertFalse(bool(out.loc[idx[2], "110001"]))
        self.assertTrue(out["110002"].all())

    def test_result_stage_is_audit_only_not_executable(self):
        events = pd.DataFrame([{
            **{column: "" for column in EVENT_COLUMNS},
            "event_id": "e1", "announcement_id": "1", "bond_code": "110001",
            "event_type": "OFFICIAL_REDEEM", "event_stage": "RESULT",
            "action": "EXIT_BLOCK_BUY", "known_at": "2026-01-02",
            "match_state": "MATCHED", "status": "ACTIVE",
        }])

        self.assertTrue(executable_actions(events).empty)

    def test_complete_history_must_cover_backtest_start(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            events = root / "events.csv"
            coverage = root / "coverage.json"
            pd.DataFrame(columns=EVENT_COLUMNS).to_csv(events, index=False)
            coverage.write_text(json.dumps({
                "coverage_start": "2020-01-01",
                "covered_through": "2026-01-01",
                "complete": True,
                "query_version": HISTORY_QUERY_VERSION,
            }), encoding="utf-8")

            with self.assertRaisesRegex(RuntimeError, "未覆盖回测起点"):
                load_history(
                    events, require_complete=True, start="2019-01-01",
                    through="2025-12-31", coverage_path=coverage,
                )


if __name__ == "__main__":
    unittest.main()
