import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from src.backtest.run_factor_library_ic import (
    FACTOR_META,
    terminal_gated_factor,
)
from src.backtest.run_factor_master_table import (
    HISTORICAL_CONCLUSIONS,
    _atomic_write_bundle,
    _backtest_summary,
    _ic_payload,
    _run_factor_accounts,
    _row_for_csv,
    account_score_coverage,
    account_terminal_data_gate,
    account_segments,
    current_conclusion,
    factor_ic_data_status,
    factor_data_requirements,
    json_safe,
    opportunity_label_audit,
    parse_factor_archive,
    show_optional,
)
from src.strategy.microstructure_pattern_factors import (
    UnresolvedTerminalLabelsError,
)


class FactorArchiveTest(unittest.TestCase):
    def test_archive_has_one_complete_definition_per_factor(self):
        archive = parse_factor_archive()

        self.assertEqual(set(archive), set(FACTOR_META))
        self.assertEqual(len(archive), 49)
        for record in archive.values():
            self.assertTrue(record["公式"])
            self.assertTrue(record["原理"])
            self.assertTrue(record["风险"])
            self.assertTrue(record["状态"])

    def test_data_requirements_are_factor_specific(self):
        amihud = factor_data_requirements("cb_amihud_120")
        option = factor_data_requirements("iv_realized_vol_gap_20")
        issue = factor_data_requirements("issue_size")

        self.assertIn("转债日成交量", amihud)
        self.assertIn("10年期国债收益率", option)
        self.assertIn("逐日债底", option)
        self.assertIn("发行规模快照", issue)

    def test_research_value_factors_have_explicit_conclusions(self):
        expected = {
            "double_low",
            "low_price",
            "low_premium",
            "debt_floor_ratio",
            "deep_value",
            "cb_lowvol_60",
            "cb_amplitude_20",
            "cb_reversal_5",
            "cb_amihud_120",
            "cb_dollar_volume_stability_60",
        }

        self.assertTrue(expected.issubset(HISTORICAL_CONCLUSIONS))

    def test_terminal_gated_factor_is_fail_closed_by_default(self):
        template = pd.DataFrame([[1.0]], index=[pd.Timestamp("2024-01-01")])

        with self.assertRaises(UnresolvedTerminalLabelsError):
            terminal_gated_factor(
                "blocked",
                lambda: (_ for _ in ()).throw(
                    UnresolvedTerminalLabelsError(
                        signal_date=pd.Timestamp("2024-01-01"),
                        count=1,
                        samples=["2023-12-01/123456"],
                    )
                ),
                template,
            )

    def test_terminal_gated_factor_keeps_explicit_blocked_batch_row(self):
        template = pd.DataFrame(
            [[1.0, 2.0]],
            index=[pd.Timestamp("2024-01-01")],
            columns=["a", "b"],
        )
        blocked = {}

        result = terminal_gated_factor(
            "blocked",
            lambda: (_ for _ in ()).throw(
                UnresolvedTerminalLabelsError(
                    signal_date=pd.Timestamp("2024-01-01"),
                    count=1,
                    samples=["2023-12-01/123456"],
                )
            ),
            template,
            blocked,
        )

        self.assertTrue(result.isna().all().all())
        self.assertIn("unresolved long-missing", blocked["blocked"])


class FactorAccountSummaryTest(unittest.TestCase):
    def test_global_terminal_gate_blocks_incomplete_event_categories(self):
        gate, _, _ = account_terminal_data_gate(
            pd.date_range("2018-09-01", "2026-07-24", freq="D"),
        )

        self.assertEqual(gate["status"], "BLOCKED_TERMINAL_DATA")
        self.assertIn("default_recovery", gate["required_categories"])
        self.assertNotIn("default_recovery", gate["available_categories"])

    def test_blocked_current_conclusion_cannot_promote_historical_candidate(self):
        conclusion = current_conclusion(
            "BLOCKED_TERMINAL_DATA",
            "COMBINATION_CANDIDATE",
        )

        self.assertIn("BLOCKED_TERMINAL_DATA", conclusion)
        self.assertIn("仅留档", conclusion)
        self.assertNotIn("本轮统一测试完成", conclusion)

    def test_missing_ic_is_blocked_as_data_failure(self):
        status = factor_ic_data_status(None)

        self.assertEqual(status["status"], "BLOCKED_IC")

    def test_json_safe_replaces_non_finite_values(self):
        payload = json_safe({"nan": float("nan"), "inf": float("inf")})

        self.assertEqual(payload, {"nan": None, "inf": None})
        json.dumps(payload, allow_nan=False)

    def test_zero_is_not_rendered_as_na(self):
        self.assertEqual(show_optional(0.0), "0.0")

    @patch("src.backtest.run_factor_master_table.run_cb_backtest")
    def test_terminal_block_discards_all_computed_cost_metrics(self, run_backtest):
        dates = pd.to_datetime([
            "2022-12-30",
            "2023-01-03",
            "2024-12-31",
            "2025-01-02",
            "2025-01-03",
        ])
        run_backtest.return_value = SimpleNamespace(
            nav=pd.Series([1.0, 1.01, 1.05, 1.06, 1.07], index=dates),
            turnover=pd.Series(0.01, index=dates),
            holdings_count=pd.Series(20, index=dates),
            params={
                "terminal_evidence_status": "degraded",
                "terminal_evidence_issues": [
                    "123456:formal_exit_unresolved",
                ],
                "unresolved_terminal_positions": {
                    "123456": ["formal_exit_unresolved"],
                },
            },
        )
        columns = [f"{number:06d}" for number in range(20)]
        frame = pd.DataFrame(
            [[float(number) for number in range(20)]],
            index=[pd.Timestamp("2022-12-30")],
            columns=columns,
        )
        eligible = pd.DataFrame(True, index=frame.index, columns=frame.columns)

        result = _run_factor_accounts(
            frame,
            frame,
            frame,
            eligible,
            frame,
            pd.DataFrame(),
            {},
        )

        self.assertEqual(result["status"], "BLOCKED_TERMINAL")
        self.assertEqual(result["costs"], {})
        self.assertEqual(result["discarded_cost_results"], 3)

    @patch("src.backtest.run_factor_master_table.run_cb_backtest")
    def test_unverified_terminal_status_blocks_even_without_issues(self, run_backtest):
        dates = pd.to_datetime([
            "2022-12-30",
            "2023-01-03",
            "2024-12-31",
            "2025-01-02",
        ])
        run_backtest.return_value = SimpleNamespace(
            nav=pd.Series([1.0, 1.01, 1.02, 1.03], index=dates),
            turnover=pd.Series(0.01, index=dates),
            holdings_count=pd.Series(20, index=dates),
            params={
                "terminal_evidence_status": "degraded",
                "terminal_evidence_issues": [],
                "unresolved_terminal_positions": {},
            },
        )
        columns = [f"{number:06d}" for number in range(20)]
        frame = pd.DataFrame(
            [[float(number) for number in range(20)]],
            index=[pd.Timestamp("2022-12-30")],
            columns=columns,
        )
        eligible = pd.DataFrame(True, index=frame.index, columns=frame.columns)

        result = _run_factor_accounts(
            frame, frame, frame, eligible, frame, pd.DataFrame(), {},
        )

        self.assertEqual(result["status"], "BLOCKED_TERMINAL")
        self.assertEqual(result["costs"], {})
        self.assertTrue(any("degraded" in item for item in result["terminal_issues"]))

    @patch("src.backtest.run_factor_master_table.run_cb_backtest")
    def test_sparse_weekly_score_blocks_account(self, run_backtest):
        columns = [f"{number:06d}" for number in range(20)]
        dates = pd.to_datetime(["2023-01-06", "2023-01-13"])
        score = pd.DataFrame(
            [range(20), [*range(19), float("nan")]],
            index=dates,
            columns=columns,
            dtype=float,
        )
        eligible = pd.DataFrame(True, index=dates, columns=columns)

        audit = account_score_coverage(score, eligible)
        result = _run_factor_accounts(
            score, score, score, eligible, score, pd.DataFrame(), {},
        )

        self.assertEqual(audit["status"], "BLOCKED_FACTOR_COVERAGE")
        self.assertEqual(result["status"], "BLOCKED_FACTOR_COVERAGE")
        self.assertEqual(result["costs"], {})
        run_backtest.assert_not_called()

    def test_ic_payload_contains_only_json_serializable_stage_statistics(self):
        signal_dates = pd.to_datetime([
            "2022-12-23",
            "2022-12-30",
            "2023-01-06",
            "2025-01-03",
        ])
        codes = [f"{index:06d}" for index in range(25)]
        records = []
        for week, signal_date in enumerate(signal_dates):
            for position, code in enumerate(codes):
                records.append({
                    "signal_date": signal_date,
                    "entry_date": signal_date + pd.Timedelta(days=3),
                    "exit_date": signal_date + pd.Timedelta(days=10),
                    "bond_code": code,
                    "score": float(position),
                    "forward_return": float(position + week) / 1000.0,
                })
        base_rows = pd.DataFrame(records)
        score = pd.DataFrame(
            [
                [float(position) for position in range(25)]
                for _ in signal_dates
            ],
            index=signal_dates,
            columns=codes,
        )

        payload = _ic_payload(base_rows, score)

        self.assertEqual(set(payload), {"diagnostics"})
        json.dumps(payload)

    def test_segments_keep_period_anchor(self):
        dates = pd.to_datetime([
            "2022-12-29",
            "2022-12-30",
            "2023-01-03",
            "2024-12-31",
            "2025-01-02",
            "2025-01-03",
        ])
        nav = pd.Series(
            [1.0, 1.01, 1.02, 1.10, 1.11, 1.12],
            index=dates,
        )
        turnover = pd.Series(0.01, index=dates)

        result = account_segments(nav, turnover)

        self.assertEqual(
            result["historical_validation_2023_2024"]["start"],
            "2022-12-30",
        )
        self.assertEqual(
            result["historical_holdout_2025_plus"]["start"],
            "2024-12-31",
        )

    def test_blocked_account_does_not_publish_proxy_metrics(self):
        account = {
            "status": "BLOCKED_TERMINAL",
            "costs": {},
            "terminal_issues": ["123456:formal_exit_unresolved"],
        }

        summary = _backtest_summary(account, 20)

        self.assertEqual(summary, "BLOCKED_TERMINAL(终值证据未通过)")
        self.assertNotIn("CAGR", summary)

    def test_missing_exit_labels_are_explicitly_degraded(self):
        rows = pd.DataFrame({"forward_return": [0.01, float("nan"), 0.02]})

        audit = opportunity_label_audit(rows)

        self.assertEqual(audit["status"], "DEGRADED_MISSING_EXIT_LABELS")
        self.assertEqual(audit["missing"], 1)
        self.assertAlmostEqual(audit["coverage_pct"], 66.666667)

    def test_atomic_bundle_replaces_files_without_partial_temp(self):
        import tempfile
        from pathlib import Path

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            first = root / "a.txt"
            second = root / "b.txt"
            _atomic_write_bundle([
                (first, "one", "utf-8"),
                (second, "two", "utf-8"),
            ])

            self.assertEqual(first.read_text(encoding="utf-8"), "one")
            self.assertEqual(second.read_text(encoding="utf-8"), "two")
            self.assertFalse(any(root.glob(".*.tmp")))

    def test_wait_data_row_is_serializable_without_account_metrics(self):
        factor = {
            "label": "动态余额20日冲击",
            "family": "供给/转股",
            "principle": "余额下降可能表示供给收缩。",
            "formula": "log(balance_t / balance_t_minus_20)",
            "sorting_direction": "数值越负越优（尚未验证）",
            "required_data": "逐时点余额；首次公开时间",
            "known_risk": "数据闸门未通过",
            "ic": None,
            "rank_corr_with_double_low_2023_plus": None,
            "incremental_ic_vs_double_low_2023_plus": None,
            "account": {"status": "WAIT_DATA", "costs": {}},
            "test_status": "WAIT_DATA",
            "historical_conclusion": "WAIT_DATA",
            "final_conclusion": "尚未验证",
        }

        row = _row_for_csv("balance_shock_20", factor)

        self.assertEqual(row["rank_ic_dev_val_holdout"], "WAIT_DATA")
        self.assertEqual(row["backtest_10bp"], "WAIT_DATA")
        self.assertEqual(row["test_status"], "WAIT_DATA")

    def test_non_wait_ic_failure_uses_blocked_marker(self):
        factor = {
            "label": "失败因子",
            "family": "测试",
            "principle": "测试",
            "formula": "x",
            "sorting_direction": "score越小越优",
            "required_data": "测试",
            "known_risk": "测试",
            "ic": None,
            "rank_corr_with_double_low_2023_plus": None,
            "incremental_ic_vs_double_low_2023_plus": None,
            "account": {
                "status": "BLOCKED_IC",
                "costs": {},
                "errors": ["IC computation failed"],
                "terminal_issues": [],
            },
            "test_status": "BLOCKED_IC",
            "historical_conclusion": "NO_PROMOTION",
            "final_conclusion": "BLOCKED_IC",
        }

        row = _row_for_csv("failed", factor)

        self.assertEqual(row["rank_ic_dev_val_holdout"], "BLOCKED_IC")
        self.assertEqual(row["coverage_dev_val_holdout_pct"], "BLOCKED_IC")


if __name__ == "__main__":
    unittest.main()
