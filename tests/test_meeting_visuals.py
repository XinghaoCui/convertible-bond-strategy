from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from src.config import REPO_ROOT
from src.reports.build_meeting_visuals import load_meeting_data, run


class MeetingVisualDataTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.data = load_meeting_data(REPO_ROOT)

    def test_attribution_and_monitor_values_match_structured_reports(self) -> None:
        attribution = self.data["attribution"]
        self.assertAlmostEqual(
            attribution["naive_rate_effect_pp_per_10bp"], 0.3848469213, places=8
        )
        self.assertAlmostEqual(
            attribution["controlled_rate_effect_pp_per_10bp"],
            -0.2600641032,
            places=8,
        )
        self.assertEqual(self.data["monitor"]["status"], "WATCH")
        self.assertEqual(
            [row["strategy_return_pct"] for row in self.data["monitor"]["windows"]],
            [-1.63, -7.98, 1.29],
        )
        self.assertEqual(self.data["monitor"]["cutoff"], "2026-07-24")

    def test_low_premium_and_event_preview_are_kept_separate(self) -> None:
        holdout = self.data["low_premium"]["rows"][2]
        self.assertEqual(holdout["period"], "2025+")
        self.assertAlmostEqual(holdout["low_premium"]["cagr_pct"], 22.28)
        preview = self.data["low_premium"]["event_preview"]["low_premium"]
        self.assertAlmostEqual(preview["plain"], 24.71)
        self.assertAlmostEqual(preview["event_aware"], 3.26)

    def test_master_statuses_keep_account_results_blocked(self) -> None:
        master = self.data["master"]
        self.assertEqual(master["total"], 50)
        self.assertEqual(master["status_counts"]["BLOCKED_TERMINAL_DATA"], 46)
        self.assertEqual(master["status_counts"]["BLOCKED_DATA"], 2)
        self.assertEqual(master["status_counts"]["BLOCKED_TERMINAL_LABEL"], 1)
        self.assertEqual(master["status_counts"]["WAIT_DATA"], 1)
        self.assertEqual(self.data["balance"]["status"], "WAIT_DATA")

    def test_factor_pipeline_stops_before_account_promotion(self) -> None:
        self.assertEqual(
            [row["value"] for row in self.data["factor_pipeline"]], [49, 8, 2, 0]
        )
        self.assertEqual(len(self.data["selected_factors"]), 6)
        self.assertEqual(len(self.data["liquidity"]["rows"]), 7)

    def test_amihud_cost_comparison_keeps_redemption_boundary_explicit(self) -> None:
        comparison = self.data["amihud_cost"]
        self.assertAlmostEqual(
            comparison["metrics"]["amihud"]["10bp"]["cagr_pct"],
            15.39,
        )
        self.assertAlmostEqual(
            comparison["metrics"]["double_low"]["50bp"]["sharpe"],
            1.11,
        )
        self.assertAlmostEqual(
            comparison["metrics"]["benchmark"]["cagr_pct"],
            7.31,
        )
        filters = {
            row["rule"]: row["included"]
            for row in comparison["redemption_filter_audit"]
        }
        self.assertEqual(filters["逐时点官方强赎公告禁买/退出"], "否")
        self.assertEqual(filters["接近强赎触发线的约10%缓冲过滤"], "否")
        self.assertEqual(filters["强赎、到期等终止现金"], "部分")
        self.assertEqual(
            comparison["protocol"]["research_status"],
            "HISTORICAL_PROXY_BLOCKED_TERMINAL_DATA",
        )

    def test_run_writes_html_and_six_pngs(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            outputs = run(
                assets_dir=root / "assets",
                html_path=root / "meeting.html",
            )
            self.assertEqual(len(outputs), 7)
            self.assertTrue(outputs["html"].exists())
            self.assertGreater(outputs["html"].stat().st_size, 100_000)
            html_text = outputs["html"].read_text(encoding="utf-8")
            self.assertIn("可转债策略研究进度", html_text)
            self.assertIn("WAIT_DATA", html_text)
            self.assertIn("BLOCKED_TERMINAL_DATA", html_text)
            for key, path in outputs.items():
                self.assertTrue(path.exists(), key)
                self.assertGreater(path.stat().st_size, 10_000, key)


if __name__ == "__main__":
    unittest.main()
