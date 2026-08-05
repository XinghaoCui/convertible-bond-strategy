from __future__ import annotations

import json
import hashlib
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.data.corporate_actions import (
    apply_permanent_blocks,
    executable_actions,
    load_history,
    load_verified_last_trade_dates,
)
from src.data.fetch_corporate_action_history import (
    EVENT_COLUMNS,
    HISTORY_QUERY_VERSION,
    build_event_rows,
    classify_stage,
    rebuild_events_from_cache,
    run,
)
from src.data.fetch_redemption_announcements import classify_title


class CorporateActionClassificationTest(unittest.TestCase):
    def test_last_trade_loader_accepts_only_official_verified_dates(self):
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "guard.csv"
            pd.DataFrame([
                {
                    "bond_code": "110001", "last_trade_date": "2026-07-31",
                    "verification_state": "OFFICIAL",
                },
                {
                    "bond_code": "110002", "last_trade_date": "2026-07-30",
                    "verification_state": "SNAPSHOT_ONLY",
                },
                {
                    "bond_code": "110003", "last_trade_date": "",
                    "verification_state": "OFFICIAL",
                },
            ]).to_csv(path, index=False)

            result = load_verified_last_trade_dates(path)

        self.assertEqual(result, {"110001": pd.Timestamp("2026-07-31")})

    def test_extended_event_families_and_stages(self):
        self.assertEqual(classify_title("可转债回售实施的提示性公告"), "OFFICIAL_PUT")
        self.assertEqual(classify_title("可转债未能按期兑付及违约处置公告"), "OFFICIAL_DEFAULT")
        self.assertEqual(classify_title("关于中装转2现金清偿的公告"), "OFFICIAL_DEFAULT")
        self.assertEqual(
            classify_title("关于全筑转债根据重整计划清偿暨摘牌的公告"),
            "OFFICIAL_DEFAULT",
        )
        self.assertEqual(classify_title("可转换公司债券2026年付息公告"), "OFFICIAL_COUPON")
        self.assertEqual(
            classify_title("关于甲转债赎回实施的第一次提示性公告"),
            "OFFICIAL_REDEEM",
        )
        self.assertEqual(
            classify_title("关于赎回甲转债的公告"),
            "OFFICIAL_REDEEM",
        )
        self.assertEqual(
            classify_title("关于甲转债到期摘牌及本息兑付的公告"),
            "OFFICIAL_MATURITY_REDEMPTION",
        )
        self.assertEqual(
            classify_stage("关于实施甲转债赎回暨摘牌的第一次提示性公告", "OFFICIAL_REDEEM"),
            "IMPLEMENTATION",
        )
        self.assertEqual(
            classify_stage("关于不提前赎回甲转债的公告", "OFFICIAL_NO_REDEEM"),
            "DECISION",
        )
        self.assertEqual(
            classify_stage("关于甲转债赎回结果的公告", "OFFICIAL_REDEEM"),
            "RESULT",
        )
        self.assertEqual(
            classify_stage("关于甲转债到期兑付结果公告", "OFFICIAL_MATURITY_REDEMPTION"),
            "RESULT",
        )
        self.assertEqual(
            classify_stage("关于甲转2现金清偿的公告", "OFFICIAL_DEFAULT"),
            "IMPLEMENTATION",
        )
        self.assertEqual(
            classify_stage(
                "关于甲转债到期兑付及摘牌的公告",
                "OFFICIAL_MATURITY_REDEMPTION",
            ),
            "IMPLEMENTATION",
        )
        self.assertEqual(
            classify_stage(
                "关于甲转债到期赎回及摘牌的公告",
                "OFFICIAL_MATURITY_REDEMPTION",
            ),
            "IMPLEMENTATION",
        )
        self.assertEqual(
            classify_stage(
                "关于甲转债到期摘牌及本息兑付的公告",
                "OFFICIAL_MATURITY_REDEMPTION",
            ),
            "IMPLEMENTATION",
        )
        self.assertEqual(
            classify_stage(
                "关于赎回“甲转债”的公告",
                "OFFICIAL_REDEEM",
            ),
            "IMPLEMENTATION",
        )

    def test_cash_management_product_redemption_is_not_cb_maturity(self):
        false_positive_titles = [
            "关于使用可转换公司债券部分闲置募集资金进行现金管理到期赎回的公告",
            "关于使用可转换公司债券部分闲置募集资金购买理财产品到期赎回的公告",
            "关于使用部分可转换公司债券闲置募集资金进行委托理财到期赎回的公告",
        ]
        for title in false_positive_titles:
            with self.subTest(title=title):
                self.assertEqual(classify_title(title), "UNKNOWN")
        self.assertEqual(
            classify_title("关于“甲转债”到期兑付暨摘牌的公告"),
            "OFFICIAL_MATURITY_REDEMPTION",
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
        self.assertEqual(state["matched_events"], 2)
        self.assertIn("raw_sha256", state)
        self.assertIn("event_sha256", state)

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

    def test_rebuild_updates_event_count_and_hash_in_coverage(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            universe = root / "universe.csv"
            raw = root / "raw.csv"
            events = root / "events.csv"
            coverage = root / "coverage.json"
            self._universe(universe)
            pd.DataFrame([{
                "source_stock_code": "600001",
                "source_stock_name": "甲公司",
                "announcement_id": "1234567890",
                "announcement_date": "2026-01-02",
                "announcement_title": "关于提前赎回甲转债的公告",
                "announcement_url": (
                    "http://www.cninfo.com.cn/new/disclosure/detail?"
                    "stockCode=600001&announcementId=1234567890"
                ),
                "query_keyword": "赎回",
                "fetched_at": "2026-01-02T20:00:00",
            }]).to_csv(raw, index=False)
            coverage.write_text(json.dumps({
                "coverage_start": "2026-01-01",
                "covered_through": "2026-01-02",
                "complete": True,
                "query_version": HISTORY_QUERY_VERSION,
            }), encoding="utf-8")

            rebuilt = rebuild_events_from_cache(
                universe_path=universe,
                raw_path=raw,
                event_path=events,
                coverage_path=coverage,
            )
            state = json.loads(coverage.read_text(encoding="utf-8"))
            event_hash = hashlib.sha256(events.read_bytes()).hexdigest()

        self.assertEqual(len(rebuilt), 1)
        self.assertEqual(state["matched_events"], 1)
        self.assertEqual(state["event_sha256"], event_hash)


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

    def test_complete_history_rejects_tampered_event_file(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            universe = root / "universe.csv"
            raw = root / "raw.csv"
            events = root / "events.csv"
            coverage = root / "coverage.json"
            CorporateActionHistoryCheckpointTest._universe(universe)
            CorporateActionHistoryCheckpointTest._raw("20260101").to_csv(
                root / "source.csv",
                index=False,
            )

            def fetch(keyword, start, end):
                if keyword == "赎回":
                    return CorporateActionHistoryCheckpointTest._raw(start)
                return pd.DataFrame()

            run(
                start="2026-01-01",
                end="2026-01-02",
                keywords=("赎回",),
                fetcher=fetch,
                universe_path=universe,
                raw_path=raw,
                event_path=events,
                coverage_path=coverage,
            )
            frame = pd.read_csv(events, dtype=str)
            frame.loc[0, "announcement_title"] = "被篡改"
            frame.to_csv(events, index=False)

            with self.assertRaisesRegex(RuntimeError, "哈希"):
                load_history(
                    events,
                    require_complete=True,
                    start="2026-01-01",
                    through="2026-01-02",
                    coverage_path=coverage,
                    raw_path=raw,
                )


if __name__ == "__main__":
    unittest.main()
