from __future__ import annotations

import unittest

import pandas as pd

from src.backtest.engine import run_backtest
from src.data.build_terminal_account_dependent_recovery import (
    EVIDENCE_STATUS,
    SOURCE_COLUMNS,
    build_account_dependent_recovery,
)


DATES = pd.to_datetime(
    ["2024-01-01", "2024-01-02", "2024-01-08", "2024-01-09", "2024-01-10"]
)


def _recovery(
    *,
    known_at: str = "2024-01-08",
    payment_date: str = "2024-01-09",
    threshold: str = "10000",
    claim_per_bond: str = "100.14",
) -> pd.DataFrame:
    row = {column: "" for column in SOURCE_COLUMNS}
    row.update({
        "bond_code": "128114",
        "bond_name": "正邦转债",
        "announcement_id": "1219044123",
        "known_at": known_at,
        "announcement_title": "清偿安排及摘牌公告",
        "announcement_url": (
            "https://static.cninfo.com.cn/finalpage/2024-01-31/1219044123.PDF"
        ),
        "pdf_sha256": "a" * 64,
        "aggregation_scope": "PER_CREDITOR",
        "cash_threshold_cny": threshold,
        "small_claim_cash_per_bond": claim_per_bond,
        "small_claim_rule": "FULL_GROSS_CLAIM_CASH_UP_TO_THRESHOLD",
        "excess_recovery_rule": "NON_CASH_ABOVE_THRESHOLD",
        "stock_terms": "8.70_SHARES_PER_CNY_100",
        "cash_payment_date": payment_date,
        "security_exit_date": payment_date,
        "evidence_status": EVIDENCE_STATUS,
        "reviewer": "reviewer",
        "reviewed_at": "2026-08-02T10:20:00+08:00",
        "review_notes": "Conditional cash tier only.",
    })
    return build_account_dependent_recovery(
        pd.DataFrame([row], columns=SOURCE_COLUMNS)
    )


def _inputs(weight: float) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    score = pd.DataFrame({"128114": 1.0}, index=DATES)
    price = pd.DataFrame({"128114": 100.0}, index=DATES)
    weights = pd.DataFrame({"128114": weight}, index=DATES)
    return score, price, weights


class AccountDependentRecoveryEngineTest(unittest.TestCase):
    def test_complete_claim_inside_cash_tier_settles_from_actual_account_size(self):
        score, price, weights = _inputs(0.05)
        result = run_backtest(
            score,
            price,
            price,
            freq="W",
            cost_bps=0,
            target_weight_wide=weights,
            freeze_targets=True,
            corporate_actions=pd.DataFrame(),
            account_dependent_recovery=_recovery(),
            terminal_account_capital_cny=100_000,
            terminal_evidence_mode="strict",
        )

        event = result.params["account_dependent_recovery_audit"][0]
        self.assertEqual(event["date"], "2024-01-09")
        self.assertAlmostEqual(event["actual_bonds"], 50.0)
        self.assertAlmostEqual(event["total_claim_cny"], 5007.0)
        self.assertAlmostEqual(event["cash_received_cny"], 5007.0)
        self.assertAlmostEqual(result.nav.loc[pd.Timestamp("2024-01-09")], 1.00007)
        self.assertEqual(
            result.params["account_dependent_recovery_failures"], {}
        )

    def test_announcement_is_not_used_on_the_same_day(self):
        score, price, weights = _inputs(0.05)
        result = run_backtest(
            score,
            price,
            price,
            freq="W",
            cost_bps=0,
            target_weight_wide=weights,
            freeze_targets=True,
            corporate_actions=pd.DataFrame(),
            account_dependent_recovery=_recovery(
                known_at="2024-01-09", payment_date="2024-01-08"
            ),
            terminal_account_capital_cny=100_000,
            terminal_evidence_mode="strict",
        )

        self.assertAlmostEqual(result.nav.loc[pd.Timestamp("2024-01-09")], 1.0)
        self.assertAlmostEqual(result.nav.loc[pd.Timestamp("2024-01-10")], 1.00007)
        self.assertEqual(
            result.params["account_dependent_recovery_audit"][0]["date"],
            "2024-01-10",
        )

    def test_claim_above_cash_tier_fails_closed(self):
        score, price, weights = _inputs(1.0)
        with self.assertRaisesRegex(RuntimeError, "account_cash_tier_exceeded"):
            run_backtest(
                score,
                price,
                price,
                freq="W",
                cost_bps=0,
                target_weight_wide=weights,
                freeze_targets=True,
                corporate_actions=pd.DataFrame(),
                account_dependent_recovery=_recovery(threshold="50000"),
                terminal_account_capital_cny=100_000,
                terminal_evidence_mode="strict",
            )

    def test_known_exit_with_payment_after_sample_remains_blocked(self):
        score, price, weights = _inputs(0.05)
        price.loc[pd.Timestamp("2024-01-09"):, "128114"] = float("nan")
        with self.assertRaisesRegex(RuntimeError, "formal_exit_unresolved"):
            run_backtest(
                score,
                price,
                price,
                freq="W",
                cost_bps=0,
                target_weight_wide=weights,
                freeze_targets=True,
                corporate_actions=pd.DataFrame(),
                account_dependent_recovery=_recovery(
                    known_at="2024-01-08", payment_date="2024-02-01"
                ),
                terminal_account_capital_cny=100_000,
                terminal_evidence_mode="strict",
            )

    def test_strict_mode_requires_explicit_account_capital(self):
        score, price, weights = _inputs(0.05)
        with self.assertRaisesRegex(RuntimeError, "missing_terminal_account_capital"):
            run_backtest(
                score,
                price,
                price,
                freq="W",
                cost_bps=0,
                target_weight_wide=weights,
                freeze_targets=True,
                corporate_actions=pd.DataFrame(),
                account_dependent_recovery=_recovery(),
                terminal_evidence_mode="strict",
            )

    def test_invalid_account_capital_is_rejected(self):
        score, price, weights = _inputs(0.05)
        with self.assertRaisesRegex(ValueError, "terminal_account_capital_cny"):
            run_backtest(
                score,
                price,
                price,
                target_weight_wide=weights,
                corporate_actions=pd.DataFrame(),
                account_dependent_recovery=_recovery(),
                terminal_account_capital_cny=0,
            )


if __name__ == "__main__":
    unittest.main()
