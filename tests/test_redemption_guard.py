from __future__ import annotations

import datetime as dt
import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.data.fetch_redemption_announcements import (
    CNINFO_QUERY_VERSION, QUERY_VERSION, SOURCE_QUERY_VERSIONS, build_guard,
    classify_title, run, _disambiguate_cached_companions,
)
from src.data.fetch_cb_list import _validate_jsl_snapshot
from src.paper_trading.redemption_guard import (
    apply_to_eligibility, apply_to_target, enrich, load_guard,
)
from src.paper_trading.generate_signals import (
    _orders, _redemption_requires_regeneration, _redemption_revision,
)


class TestOfficialClassification(unittest.TestCase):
    def test_redeem_and_no_redeem_are_distinguished(self):
        self.assertEqual(classify_title("关于提前赎回鹤21转债的公告"), "OFFICIAL_REDEEM")
        self.assertEqual(classify_title("关于不提前赎回宏微转债的公告"), "OFFICIAL_NO_REDEEM")
        self.assertEqual(classify_title("国投转债到期兑付暨摘牌公告"),
                         "OFFICIAL_MATURITY_REDEMPTION")
        self.assertEqual(classify_title("科华转债即将到期及停止交易的提示性公告"),
                         "OFFICIAL_MATURITY_REDEMPTION")
        self.assertEqual(classify_title("预计满足可转债赎回条件的提示性公告"), "CONDITION_NOTICE")


class TestGuardPolicy(unittest.TestCase):
    def setUp(self):
        self.universe = pd.DataFrame([{
            "bond_code": "113632", "bond_name": "鹤21转债", "stock_code": "603733",
            "stock_name": "仙鹤股份", "redeem_status": "已公告强赎",
            "last_trade_date": "2026-07-21",
        }])
        self.official = pd.DataFrame([{
            "stock_code": "603733", "bond_code": "113632", "bond_name": "鹤21转债",
            "announcement_date": "2026-06-25", "announcement_title": "关于提前赎回鹤21转债的公告",
            "announcement_url": "https://example.test/cninfo", "official_status": "OFFICIAL_REDEEM",
            "fetched_at": "2026-07-11T09:00:00",
        }])
        self.as_of = pd.Timestamp("2026-07-11")

    def test_risky_status_blocks_even_without_official_record(self):
        guard = build_guard(
            self.universe, self.official.iloc[0:0], as_of=self.as_of,
        )
        self.assertEqual(guard.iloc[0]["risk_action"], "EXIT_BLOCK_BUY")
        self.assertEqual(guard.iloc[0]["verification_state"], "UNVERIFIED")

    def test_live_guard_removes_target_and_current_day_eligibility(self):
        guard = build_guard(self.universe, self.official, as_of=self.as_of)
        day = pd.Timestamp("2026-07-10")
        eligible = pd.DataFrame([[True, True]], index=[day], columns=["113632", "110001"])
        filtered = apply_to_eligibility(eligible, day, guard)
        self.assertFalse(bool(filtered.loc[day, "113632"]))
        target = apply_to_target(pd.Series({"113632": 0.5, "110001": 0.5}), guard)
        self.assertNotIn("113632", target.index)

    def test_enrich_carries_official_evidence(self):
        guard = build_guard(self.universe, self.official, as_of=self.as_of)
        marked = enrich(pd.DataFrame([{"bond_code": "113632", "shares": 40}]), guard)
        self.assertEqual(marked.iloc[0]["official_status"], "OFFICIAL_REDEEM")
        self.assertEqual(marked.iloc[0]["announcement_url"], "https://example.test/cninfo")

    def test_official_no_redeem_overrides_condition_only_status(self):
        universe = self.universe.copy()
        universe["redeem_status"] = "已满足强赎条件"
        official = self.official.copy()
        official["official_status"] = "OFFICIAL_NO_REDEEM"
        official["announcement_title"] = "关于不提前赎回鹤21转债的公告"
        guard = build_guard(universe, official, as_of=self.as_of)
        self.assertEqual(guard.iloc[0]["risk_action"], "ALLOW_OFFICIAL_NO_REDEEM")

    def test_cached_no_redeem_never_unblocks_after_fetch_failure(self):
        universe = self.universe.copy()
        universe["redeem_status"] = "已满足强赎条件"
        official = self.official.copy()
        official["official_status"] = "OFFICIAL_NO_REDEEM"
        official["announcement_date"] = "2026-07-10"
        guard = build_guard(
            universe, official, fetch_errors={"113632"}, as_of=pd.Timestamp("2026-07-11")
        )
        self.assertEqual(guard.iloc[0]["risk_action"], "EXIT_BLOCK_BUY")
        self.assertEqual(guard.iloc[0]["verification_state"], "CACHED")

    def test_stale_no_redeem_announcement_expires_closed(self):
        universe = self.universe.copy()
        universe["redeem_status"] = "已满足强赎条件"
        official = self.official.copy()
        official["official_status"] = "OFFICIAL_NO_REDEEM"
        official["announcement_date"] = "2026-05-01"
        guard = build_guard(universe, official, as_of=pd.Timestamp("2026-07-11"))
        self.assertEqual(guard.iloc[0]["risk_action"], "EXIT_BLOCK_BUY")

    def test_official_blocking_statuses_block_even_when_jsl_is_clean(self):
        universe = self.universe.copy()
        universe["redeem_status"] = ""
        for official_status in (
            "OFFICIAL_REDEEM", "OFFICIAL_MATURITY_REDEMPTION", "CONDITION_NOTICE",
        ):
            with self.subTest(official_status=official_status):
                official = self.official.copy()
                official["official_status"] = official_status
                guard = build_guard(universe, official, as_of=self.as_of)
                self.assertEqual(len(guard), 1)
                self.assertEqual(guard.iloc[0]["risk_action"], "EXIT_BLOCK_BUY")
                self.assertEqual(guard.iloc[0]["jsl_status"], "")

    def test_stale_condition_notice_does_not_independently_block_clean_jsl(self):
        universe = self.universe.copy()
        universe["redeem_status"] = ""
        official = self.official.copy()
        official["official_status"] = "CONDITION_NOTICE"
        official["announcement_date"] = "2026-05-01"
        guard = build_guard(universe, official, as_of=pd.Timestamp("2026-07-11"))
        self.assertTrue(guard.empty)

    def test_live_guard_requires_current_cninfo_and_jsl_coverage(self):
        today = dt.date(2026, 7, 13)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            guard_path = root / "guard.csv"
            coverage_path = root / "coverage.json"
            universe_path = root / "universe.csv"
            pd.DataFrame(columns=["bond_code", "risk_action"]).to_csv(
                guard_path, index=False,
            )
            pd.DataFrame([{"snapshot_date": today.isoformat()}]).to_csv(
                universe_path, index=False,
            )
            coverage_path.write_text(json.dumps({
                "coverage_start": "2026-01-01",
                "covered_through": today.isoformat(),
                "checked_at": "2026-07-13T09:35:00",
                "query_version": QUERY_VERSION,
                "complete": True,
                "row_count": 0,
                "sources": {
                    source: {
                        "coverage_start": "2026-01-01",
                        "covered_through": today.isoformat(),
                        "checked_at": "2026-07-13T09:35:00",
                        "query_version": version,
                        "complete": True,
                    }
                    for source, version in SOURCE_QUERY_VERSIONS.items()
                },
            }), encoding="utf-8")
            loaded = load_guard(
                guard_path, require_fresh=True, as_of=today,
                coverage_path=coverage_path, universe_path=universe_path,
            )
            self.assertTrue(loaded.empty)

            stale = json.loads(coverage_path.read_text(encoding="utf-8"))
            stale["covered_through"] = "2026-07-12"
            coverage_path.write_text(json.dumps(stale), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "官方源"):
                load_guard(
                    guard_path, require_fresh=True, as_of=today,
                    coverage_path=coverage_path, universe_path=universe_path,
                )

            stale["covered_through"] = today.isoformat()
            stale["sources"]["SSE"]["covered_through"] = "2026-07-12"
            coverage_path.write_text(json.dumps(stale), encoding="utf-8")
            with self.assertRaisesRegex(RuntimeError, "上交所"):
                load_guard(
                    guard_path, require_fresh=True, as_of=today,
                    coverage_path=coverage_path, universe_path=universe_path,
                )

            stale["sources"]["SSE"]["covered_through"] = today.isoformat()
            coverage_path.write_text(json.dumps(stale), encoding="utf-8")
            pd.DataFrame([{"snapshot_date": "2026-07-12"}]).to_csv(
                universe_path, index=False,
            )
            with self.assertRaisesRegex(RuntimeError, "集思录"):
                load_guard(
                    guard_path, require_fresh=True, as_of=today,
                    coverage_path=coverage_path, universe_path=universe_path,
                )

    def test_new_alert_overrides_existing_signal_guard(self):
        guard = build_guard(self.universe, self.official, as_of=self.as_of)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            pd.DataFrame([{"bond_code": "113632", "target_weight": 0.05}]).to_csv(
                path / "orders.csv", index=False
            )
            self.assertTrue(_redemption_requires_regeneration(path, guard))
            self.assertTrue(_redemption_revision(guard).startswith("redeem_"))

    def test_unversioned_risk_reissue_is_migrated_once(self):
        guard = build_guard(self.universe, self.official, as_of=self.as_of)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            pd.DataFrame([{
                "bond_code": "113632", "target_weight": 0.0,
                "order_id": "2026-07-10_s_113632",
            }]).to_csv(path / "orders.csv", index=False)
            pd.DataFrame([{
                "bond_code": "113632", "order_id": "2026-07-10_s_113632",
            }]).to_csv(path / "redemption_alerts.csv", index=False)
            self.assertTrue(_redemption_requires_regeneration(path, guard))

            revision = _redemption_revision(guard)
            pd.DataFrame([{
                "bond_code": "113632", "order_id": f"2026-07-10_s_113632_{revision}",
            }]).to_csv(path / "redemption_alerts.csv", index=False)
            self.assertFalse(_redemption_requires_regeneration(path, guard))

    def test_order_revision_is_part_of_legacy_order_id(self):
        panel = pd.DataFrame([{"bond_code": "113632", "bond_name": "鹤21转债", "bond_price": 120.0}])
        panel = panel.set_index("bond_code")
        orders = _orders(
            pd.Series(dtype=float), pd.Series({"113632": 0.05}), panel, 100_000.0,
            "baseline_buffer", pd.Timestamp("2026-07-10"), "redeem_ab12cd34",
        )
        self.assertTrue(orders.iloc[0]["order_id"].endswith("_redeem_ab12cd34"))


class TestFetchWorkflow(unittest.TestCase):
    @staticmethod
    def _row(**updates):
        row = {
            "bond_code": "113632", "bond_name": "鹤21转债", "stock_code": "603733",
            "stock_name": "仙鹤股份", "redeem_status": "已公告强赎",
            "last_trade_date": "2026-07-21",
        }
        row.update(updates)
        return row

    @staticmethod
    def _write_universe(path: Path, rows: list[dict]) -> None:
        pd.DataFrame(rows).to_csv(path, index=False)

    def test_empty_or_collapsed_jsl_snapshot_fails_closed(self):
        with self.assertRaises(RuntimeError):
            _validate_jsl_snapshot(pd.DataFrame(), previous_count=318)
        collapsed = pd.DataFrame({
            "bond_code": [f"11{i:04d}" for i in range(100)],
            "redeem_status": [""] * 100,
            "maturity_date": ["2030-01-01"] * 100,
        })
        with self.assertRaises(RuntimeError):
            _validate_jsl_snapshot(collapsed, previous_count=318)

    def test_legacy_ambiguous_companion_cache_is_narrowed_by_named_notice(self):
        frame = pd.DataFrame([
            {
                "source": "SZSE", "stock_code": "000703", "bond_code": "127022",
                "source_announcement_id": "doc-1",
                "announcement_date": "2026-03-03", "official_status": "OFFICIAL_REDEEM",
                "match_state": "MATCHED", "match_method": "BOND_NAME", "match_detail": "",
            },
            {
                "source": "SZSE", "stock_code": "000703", "bond_code": "127022",
                "source_announcement_id": "doc-2",
                "announcement_date": "2026-03-03", "official_status": "OFFICIAL_REDEEM",
                "match_state": "AMBIGUOUS", "match_method": "ISSUER_AMBIGUOUS",
                "match_detail": "候选转债:127022,127067",
            },
            {
                "source": "SZSE", "stock_code": "000703", "bond_code": "127067",
                "source_announcement_id": "doc-2",
                "announcement_date": "2026-03-03", "official_status": "OFFICIAL_REDEEM",
                "match_state": "AMBIGUOUS", "match_method": "ISSUER_AMBIGUOUS",
                "match_detail": "候选转债:127022,127067",
            },
        ])
        cleaned = _disambiguate_cached_companions(frame)
        self.assertEqual(set(cleaned["bond_code"]), {"127022"})
        companion = cleaned.iloc[1]
        self.assertEqual(companion["match_state"], "MATCHED")
        self.assertEqual(companion["match_method"], "SAME_DAY_EXPLICIT")

    def test_legacy_sse_name_collision_is_narrowed_by_official_url_issuer(self):
        url = "https://static.sse.com.cn/disclosure/600061_20260702_K4VY.pdf"
        frame = pd.DataFrame([
            {
                "source": "SSE", "source_announcement_id": "doc-1",
                "stock_code": "600061", "bond_code": "110073",
                "announcement_url": url, "announcement_date": "2026-07-02",
                "official_status": "OFFICIAL_MATURITY_REDEMPTION",
                "match_state": "AMBIGUOUS", "match_method": "BOND_NAME",
                "match_detail": "候选转债:110013,110073",
            },
            {
                "source": "SSE", "source_announcement_id": "doc-1",
                "stock_code": "600886", "bond_code": "110013",
                "announcement_url": url, "announcement_date": "2026-07-02",
                "official_status": "OFFICIAL_MATURITY_REDEMPTION",
                "match_state": "AMBIGUOUS", "match_method": "BOND_NAME",
                "match_detail": "候选转债:110013,110073",
            },
        ])
        cleaned = _disambiguate_cached_companions(frame)
        self.assertEqual(list(cleaned["bond_code"]), ["110073"])
        self.assertEqual(cleaned.iloc[0]["match_state"], "MATCHED")
        self.assertEqual(cleaned.iloc[0]["match_method"], "SOURCE_URL_ISSUER")

    def test_healthy_jsl_snapshot_passes_coverage_guard(self):
        healthy = pd.DataFrame({
            "bond_code": [f"11{i:04d}" for i in range(300)],
            "redeem_status": [""] * 300,
            "maturity_date": ["2030-01-01"] * 300,
        })
        _validate_jsl_snapshot(healthy, previous_count=318)

    def test_market_scan_calls_legacy_fetcher_once_with_blank_symbol(self):
        today = dt.date(2026, 7, 13)
        raw = pd.DataFrame([
            {"代码": "603733", "简称": "仙鹤股份", "公告标题": "关于提前赎回鹤21转债的公告",
             "公告时间": "2026-07-12", "公告链接": "https://example.test/one"},
            {"代码": "000001", "简称": "平安银行", "公告标题": "关于提前赎回平银转债的公告",
             "公告时间": "2026-07-12", "公告链接": "https://example.test/two"},
        ])
        calls = []

        def fetcher(symbol, start, end):
            calls.append((symbol, start, end))
            return raw

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            universe = root / "universe.csv"
            self._write_universe(universe, [
                self._row(),
                self._row(bond_code="127010", bond_name="平银转债", stock_code="000001",
                          stock_name="平安银行"),
            ])
            guard = run(
                universe, root / "guard.csv", root / "cache.csv",
                fetcher=fetcher, today=today, coverage_path=root / "coverage.json",
            )

        expected_start = (today - dt.timedelta(days=240)).strftime("%Y%m%d")
        self.assertEqual(calls, [("", expected_start, "20260713")])
        self.assertEqual(set(guard["bond_code"]), {"113632", "127010"})

    def test_empty_market_result_commits_successful_coverage(self):
        today = dt.date(2026, 7, 13)
        calls = []

        def market_fetcher(start, end):
            calls.append((start, end))
            return pd.DataFrame()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            universe = root / "universe.csv"
            coverage_path = root / "coverage.json"
            self._write_universe(universe, [self._row()])
            guard = run(
                universe, root / "guard.csv", root / "cache.csv",
                today=today, market_fetcher=market_fetcher, coverage_path=coverage_path,
            )
            coverage = json.loads(coverage_path.read_text(encoding="utf-8"))

        expected_start = (today - dt.timedelta(days=240)).strftime("%Y%m%d")
        self.assertEqual(calls, [(expected_start, "20260713")])
        self.assertEqual(guard.iloc[0]["verification_state"], "UNVERIFIED")
        self.assertEqual(coverage["coverage_start"], (today - dt.timedelta(days=240)).isoformat())
        self.assertEqual(coverage["covered_through"], "2026-07-13")
        self.assertEqual(coverage["query_version"], QUERY_VERSION)
        self.assertTrue(coverage["complete"])
        self.assertEqual(coverage["row_count"], 0)
        self.assertIn("checked_at", coverage)

    def test_market_failure_does_not_advance_coverage(self):
        initial = {
            "coverage_start": "2026-01-01", "covered_through": "2026-07-10",
            "checked_at": "2026-07-10T20:00:00", "query_version": CNINFO_QUERY_VERSION,
            "complete": True, "row_count": 4,
        }

        def fail(_start, _end):
            raise RuntimeError("cninfo unavailable")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            universe = root / "universe.csv"
            coverage_path = root / "coverage.json"
            self._write_universe(universe, [self._row()])
            coverage_path.write_text(json.dumps(initial), encoding="utf-8")
            before = coverage_path.read_bytes()
            with self.assertRaisesRegex(RuntimeError, "cninfo unavailable"):
                run(
                    universe, root / "guard.csv", root / "cache.csv",
                    today=dt.date(2026, 7, 13), market_fetcher=fail,
                    coverage_path=coverage_path,
                )
            self.assertEqual(coverage_path.read_bytes(), before)
            self.assertFalse((root / "guard.csv").exists())
            self.assertFalse((root / "cache.csv").exists())

    def test_weekend_overlap_uses_three_calendar_days(self):
        initial = {
            "coverage_start": "2026-01-01", "covered_through": "2026-07-10",
            "checked_at": "2026-07-10T20:00:00", "query_version": CNINFO_QUERY_VERSION,
            "complete": True, "row_count": 2,
        }
        calls = []

        def market_fetcher(start, end):
            calls.append((start, end))
            return pd.DataFrame()

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            universe = root / "universe.csv"
            coverage_path = root / "coverage.json"
            self._write_universe(universe, [self._row()])
            coverage_path.write_text(json.dumps(initial), encoding="utf-8")
            run(
                universe, root / "guard.csv", root / "cache.csv",
                today=dt.date(2026, 7, 13), market_fetcher=market_fetcher,
                coverage_path=coverage_path,
            )
            coverage = json.loads(coverage_path.read_text(encoding="utf-8"))

        self.assertEqual(calls, [("20260707", "20260713")])
        self.assertEqual(coverage["coverage_start"], "2026-01-01")
        self.assertEqual(coverage["covered_through"], "2026-07-13")

    def test_unique_issuer_fallback_and_ambiguity_are_explicit(self):
        raw = pd.DataFrame([{
            "代码": "603733", "简称": "仙鹤股份",
            "公告标题": "关于提前赎回可转换公司债券的公告",
            "公告时间": "2026-07-12", "公告链接": "https://example.test/generic",
        }])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            universe = root / "unique.csv"
            self._write_universe(universe, [self._row(redeem_status="")])
            unique_guard = run(
                universe, root / "unique_guard.csv", root / "unique_cache.csv",
                today=dt.date(2026, 7, 13), market_fetcher=lambda *_: raw,
                coverage_path=root / "unique_coverage.json",
            )
            unique_cache = pd.read_csv(root / "unique_cache.csv", dtype=str).fillna("")
            self.assertEqual(unique_cache.iloc[0]["match_method"], "UNIQUE_ISSUER")
            self.assertEqual(unique_guard.iloc[0]["verification_state"], "OFFICIAL")

            ambiguous = root / "ambiguous.csv"
            self._write_universe(ambiguous, [
                self._row(redeem_status=""),
                self._row(bond_code="113699", bond_name="仙鹤转2", redeem_status=""),
            ])
            ambiguous_guard = run(
                ambiguous, root / "ambiguous_guard.csv", root / "ambiguous_cache.csv",
                today=dt.date(2026, 7, 13), market_fetcher=lambda *_: raw,
                coverage_path=root / "ambiguous_coverage.json",
            )
            ambiguous_cache = pd.read_csv(root / "ambiguous_cache.csv", dtype=str).fillna("")

        self.assertEqual(set(ambiguous_guard["bond_code"]), {"113632", "113699"})
        self.assertTrue(ambiguous_guard["verification_state"].eq("AMBIGUOUS").all())
        self.assertTrue(ambiguous_guard["reason"].str.contains("歧义").all())
        self.assertTrue(ambiguous_cache["match_state"].eq("AMBIGUOUS").all())

    def test_named_same_day_notice_disambiguates_generic_companion_files(self):
        raw = pd.DataFrame([
            {
                "代码": "603733", "简称": "仙鹤股份",
                "公告标题": "关于提前赎回鹤21转债的公告",
                "公告时间": "2026-07-12", "公告链接": "https://example.test/main",
            },
            {
                "代码": "603733", "简称": "仙鹤股份",
                "公告标题": "关于提前赎回可转换公司债券的法律意见书",
                "公告时间": "2026-07-12", "公告链接": "https://example.test/legal",
            },
        ])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            universe = root / "universe.csv"
            self._write_universe(universe, [
                self._row(redeem_status=""),
                self._row(bond_code="113699", bond_name="仙鹤转2", redeem_status=""),
            ])
            guard = run(
                universe, root / "guard.csv", root / "cache.csv",
                today=dt.date(2026, 7, 13), market_fetcher=lambda *_: raw,
                coverage_path=root / "coverage.json",
            )
            cache = pd.read_csv(root / "cache.csv", dtype=str).fillna("")

        self.assertEqual(set(guard["bond_code"]), {"113632"})
        self.assertEqual(set(cache["bond_code"]), {"113632"})
        legal = cache[cache["announcement_url"].eq("https://example.test/legal")]
        self.assertEqual(legal.iloc[0]["match_method"], "SAME_DAY_EXPLICIT")
        self.assertEqual(legal.iloc[0]["match_state"], "MATCHED")

    def test_duplicate_bond_name_is_narrowed_by_issuer_code(self):
        raw = pd.DataFrame([{
            "代码": "600061", "简称": "国投资本",
            "公告标题": "国投资本关于国投转债到期兑付暨摘牌的公告",
            "公告时间": "2026-07-12", "公告链接": "https://example.test/600061",
        }])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            universe = root / "universe.csv"
            self._write_universe(universe, [
                self._row(bond_code="110073", bond_name="国投转债", stock_code="600061",
                          stock_name="国投资本", redeem_status=""),
                self._row(bond_code="110013", bond_name="国投转债", stock_code="600886",
                          stock_name="国投电力", redeem_status=""),
            ])
            guard = run(
                universe, root / "guard.csv", root / "cache.csv",
                today=dt.date(2026, 7, 13), market_fetcher=lambda *_: raw,
                coverage_path=root / "coverage.json",
            )
            cache = pd.read_csv(root / "cache.csv", dtype=str).fillna("")

        self.assertEqual(set(guard["bond_code"]), {"110073"})
        self.assertEqual(set(cache["bond_code"]), {"110073"})
        self.assertEqual(cache.iloc[0]["match_state"], "MATCHED")

    def test_official_fetch_writes_guard_and_cache(self):
        raw = pd.DataFrame([{
            "公告标题": "关于提前赎回鹤21转债的公告", "公告时间": "2026-06-25",
            "公告链接": "https://example.test/cninfo",
        }])
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            universe = root / "universe.csv"
            pd.DataFrame([{
                "bond_code": "113632", "bond_name": "鹤21转债", "stock_code": "603733",
                "stock_name": "仙鹤股份", "redeem_status": "已公告强赎",
                "last_trade_date": "2026-07-21",
            }]).to_csv(universe, index=False)
            guard = run(universe, root / "guard.csv", root / "cache.csv",
                        fetcher=lambda *_: raw)
            self.assertEqual(guard.iloc[0]["verification_state"], "OFFICIAL")
            self.assertTrue((root / "guard.csv").exists())
            self.assertTrue((root / "cache.csv").exists())


if __name__ == "__main__":
    unittest.main()
