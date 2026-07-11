from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.data.fetch_redemption_announcements import (
    build_guard, classify_title, run,
)
from src.paper_trading.redemption_guard import (
    apply_to_eligibility, apply_to_target, enrich,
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

    def test_risky_status_blocks_even_without_official_record(self):
        guard = build_guard(self.universe, self.official.iloc[0:0])
        self.assertEqual(guard.iloc[0]["risk_action"], "EXIT_BLOCK_BUY")
        self.assertEqual(guard.iloc[0]["verification_state"], "UNVERIFIED")

    def test_live_guard_removes_target_and_current_day_eligibility(self):
        guard = build_guard(self.universe, self.official)
        day = pd.Timestamp("2026-07-10")
        eligible = pd.DataFrame([[True, True]], index=[day], columns=["113632", "110001"])
        filtered = apply_to_eligibility(eligible, day, guard)
        self.assertFalse(bool(filtered.loc[day, "113632"]))
        target = apply_to_target(pd.Series({"113632": 0.5, "110001": 0.5}), guard)
        self.assertNotIn("113632", target.index)

    def test_enrich_carries_official_evidence(self):
        guard = build_guard(self.universe, self.official)
        marked = enrich(pd.DataFrame([{"bond_code": "113632", "shares": 40}]), guard)
        self.assertEqual(marked.iloc[0]["official_status"], "OFFICIAL_REDEEM")
        self.assertEqual(marked.iloc[0]["announcement_url"], "https://example.test/cninfo")

    def test_official_no_redeem_overrides_condition_only_status(self):
        universe = self.universe.copy()
        universe["redeem_status"] = "已满足强赎条件"
        official = self.official.copy()
        official["official_status"] = "OFFICIAL_NO_REDEEM"
        official["announcement_title"] = "关于不提前赎回鹤21转债的公告"
        guard = build_guard(universe, official)
        self.assertEqual(guard.iloc[0]["risk_action"], "ALLOW_OFFICIAL_NO_REDEEM")

    def test_new_alert_overrides_existing_signal_guard(self):
        guard = build_guard(self.universe, self.official)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            pd.DataFrame([{"bond_code": "113632", "target_weight": 0.05}]).to_csv(
                path / "orders.csv", index=False
            )
            self.assertTrue(_redemption_requires_regeneration(path, guard))
            self.assertTrue(_redemption_revision(guard).startswith("redeem_"))

    def test_unversioned_risk_reissue_is_migrated_once(self):
        guard = build_guard(self.universe, self.official)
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
