import unittest
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd

from src.backtest.run_stock_classic_factor_scan import (
    FACTOR_NAMES,
    _run_strict_accounts,
    account_research_allowed,
    apply_batch_fdr,
    batch_statistical_veto,
    markdown_table,
)


def _diagnostic(p, q=None, spread_p=0.01):
    return {
        "rank_ic_hac_p": p,
        "rank_ic_fdr_q_batch": q,
        "q1_minus_q5_hac_p": spread_p,
    }


class StockClassicFactorScanTest(unittest.TestCase):
    def test_batch_fdr_covers_exactly_frozen_candidates(self):
        results = {
            name: {
                "diagnostics": {
                    "historical_validation_2023_2024": _diagnostic(0.01),
                    "historical_holdout_2025_plus": _diagnostic(0.02),
                }
            }
            for name in FACTOR_NAMES
        }

        apply_batch_fdr(results)

        for result in results.values():
            self.assertEqual(
                result["diagnostics"]["historical_validation_2023_2024"][
                    "rank_ic_fdr_q_batch"
                ],
                0.01,
            )
            self.assertEqual(
                result["diagnostics"]["historical_holdout_2025_plus"][
                    "rank_ic_fdr_q_batch"
                ],
                0.02,
            )

    def test_statistical_veto_uses_batch_q_and_spread_p(self):
        result = {
            "diagnostics": {
                "historical_validation_2023_2024": _diagnostic(
                    0.01, q=0.05, spread_p=0.04,
                ),
                "historical_holdout_2025_plus": _diagnostic(
                    0.01, q=0.08, spread_p=0.09,
                ),
            }
        }

        veto = batch_statistical_veto(result)

        self.assertTrue(veto["passed"])
        self.assertEqual(veto["kind"], "PREREGISTERED_BATCH_FDR_VETO")
        self.assertEqual(veto["fdr_scope"], list(FACTOR_NAMES))

    def test_batch_fdr_does_not_shrink_when_candidates_are_missing(self):
        results = {
            name: {
                "diagnostics": {
                    "historical_validation_2023_2024": _diagnostic(
                        0.04 if index == 0 else None,
                    ),
                    "historical_holdout_2025_plus": _diagnostic(
                        0.04 if index == 0 else None,
                    ),
                }
            }
            for index, name in enumerate(FACTOR_NAMES)
        }

        apply_batch_fdr(results)

        first = results[FACTOR_NAMES[0]]["diagnostics"]
        self.assertEqual(
            first["historical_validation_2023_2024"]["rank_ic_fdr_q_batch"],
            0.20,
        )
        self.assertEqual(
            first["historical_holdout_2025_plus"]["rank_ic_fdr_q_batch"],
            0.20,
        )

    def test_account_requires_both_gates(self):
        self.assertTrue(
            account_research_allowed({"passed": True}, {"passed": True})
        )
        self.assertFalse(
            account_research_allowed({"passed": False}, {"passed": True})
        )
        self.assertFalse(
            account_research_allowed({"passed": True}, {"passed": False})
        )

    def test_markdown_table_needs_no_optional_dependency(self):
        rendered = markdown_table(pd.DataFrame([{"a": "x|y", "b": None}]))

        self.assertIn("x\\|y", rendered)
        self.assertIn("NA", rendered)

    @patch("src.backtest.run_stock_classic_factor_scan.account_segments")
    @patch("src.backtest.run_stock_classic_factor_scan.run_cb_backtest")
    @patch("src.backtest.run_stock_classic_factor_scan.load_formal_terminal_context")
    def test_strict_accounts_use_all_terminal_sidecars(
        self,
        load_context,
        run_backtest,
        segments,
    ):
        dates = pd.to_datetime(["2024-01-05", "2024-01-08"])
        columns = [f"{number:06d}" for number in range(20)]
        raw = pd.DataFrame(
            [range(20), range(20)],
            index=dates,
            columns=columns,
            dtype=float,
        )
        eligible = pd.DataFrame(True, index=dates, columns=columns)
        actions = pd.DataFrame([{"event_id": "x"}])
        recoveries = {"123456": {"amount": 100.0}}
        last_trade = {"123456": pd.Timestamp("2024-01-05")}
        load_context.return_value = {
            "corporate_actions": actions,
            "account_dependent_recovery": recoveries,
            "last_trade_date": last_trade,
            "terminal_gate": {"gate_status": "READY"},
        }
        run_backtest.return_value = SimpleNamespace(
            nav=pd.Series([1.0, 1.01], index=dates),
            turnover=pd.Series([0.0, 0.1], index=dates),
        )
        segments.return_value = {"full": {"cagr_pct": 1.0}}

        result = _run_strict_accounts(
            raw,
            raw,
            raw,
            eligible,
            raw,
        )

        self.assertEqual(
            result["status"], "HISTORICAL_CONTINUOUS_WEIGHT_TESTED",
        )
        self.assertFalse(result["executable_account"])
        self.assertEqual(set(result["costs"]), {"10bp", "20bp", "50bp"})
        self.assertEqual(run_backtest.call_count, 3)
        for call in run_backtest.call_args_list:
            self.assertTrue(call.kwargs["freeze_targets"])
            self.assertEqual(call.kwargs["terminal_evidence_mode"], "strict")
            self.assertEqual(call.kwargs["terminal_account_capital_cny"], 100_000)
            self.assertIs(call.kwargs["corporate_actions"], actions)
            self.assertIs(call.kwargs["account_dependent_recovery"], recoveries)
            self.assertIs(call.kwargs["last_trade_date"], last_trade)

    @patch("src.backtest.run_stock_classic_factor_scan.run_cb_backtest")
    @patch(
        "src.backtest.run_stock_classic_factor_scan.load_formal_terminal_context",
        side_effect=RuntimeError("terminal evidence missing"),
    )
    def test_strict_accounts_fail_closed_before_backtest(
        self,
        load_context,
        run_backtest,
    ):
        dates = pd.to_datetime(["2024-01-05"])
        raw = pd.DataFrame([[1.0]], index=dates, columns=["123456"])
        eligible = pd.DataFrame(True, index=dates, columns=raw.columns)

        result = _run_strict_accounts(raw, raw, raw, eligible, raw)

        self.assertEqual(result["status"], "BLOCKED_TERMINAL_DATA")
        self.assertEqual(result["costs"], {})
        self.assertIn("terminal evidence missing", result["errors"][0])
        run_backtest.assert_not_called()


if __name__ == "__main__":
    unittest.main()
