from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.strategy.dynamic_balance_factor import (
    BALANCE_SHOCK_WINDOW,
    build_balance_shock_20,
    prepare_balance_events,
)


def _event(
    *,
    balance: float,
    effective_date: str,
    public_at: str,
    announcement_id: str,
    revision: str = "ORIGINAL",
    bond_code: str = "123001",
    time_precision: str = "DATETIME",
) -> dict:
    return {
        "bond_code": bond_code,
        "outstanding_balance_yuan": balance,
        "effective_date": effective_date,
        "first_public_at": public_at,
        "source_announcement_id": announcement_id,
        "revision_version": revision,
        "time_precision": time_precision,
    }


class DynamicBalanceFactorTest(unittest.TestCase):
    def setUp(self):
        self.calendar = pd.bdate_range("2024-01-02", periods=70)
        self.signal_date = self.calendar[45]
        self.anchor_date = self.calendar[
            45 - BALANCE_SHOCK_WINDOW
        ]

    def _base_events(self) -> pd.DataFrame:
        return pd.DataFrame([
            _event(
                balance=100_000_000,
                effective_date="2023-12-31",
                public_at="2024-01-02 18:00:00",
                announcement_id="BASE",
            ),
            _event(
                balance=80_000_000,
                effective_date="2024-02-15",
                public_at=(
                    self.calendar[40].strftime("%Y-%m-%d")
                    + " 18:00:00"
                ),
                announcement_id="CURRENT",
            ),
        ])

    def _build(
        self,
        *,
        events: pd.DataFrame | None = None,
        signal_dates=None,
        **kwargs,
    ) -> pd.DataFrame:
        return build_balance_shock_20(
            self._base_events() if events is None else events,
            self.calendar,
            signal_dates=(
                [self.signal_date] if signal_dates is None else signal_dates
            ),
            **kwargs,
        )

    def test_fixed_formula_uses_calendar_position_t_minus_20(self):
        out = self._build()
        row = out.iloc[0]

        self.assertEqual(row["anchor_date"], self.anchor_date)
        self.assertAlmostEqual(
            float(row["balance_shock_20"]),
            np.log(80_000_000 / 100_000_000),
        )
        self.assertEqual(float(row["current_balance_yuan"]), 80_000_000)
        self.assertEqual(float(row["lag_balance_yuan"]), 100_000_000)
        self.assertTrue(bool(row["pit_available"]))
        self.assertTrue(bool(row["factor_eligible"]))

    def test_weekend_announcement_is_available_on_next_calendar_session(self):
        calendar = pd.to_datetime([
            "2024-01-05",
            "2024-01-08",
            "2024-01-09",
        ])
        events = pd.DataFrame([
            _event(
                balance=90,
                effective_date="2024-01-06",
                public_at="2024-01-06 11:00:00",
                announcement_id="WEEKEND",
            )
        ])

        prepared = prepare_balance_events(events, calendar)

        self.assertEqual(
            prepared.iloc[0]["available_from"],
            pd.Timestamp("2024-01-08"),
        )
        self.assertEqual(
            prepared.iloc[0]["publication_session"],
            "NON_TRADING_DAY",
        )

    def test_intraday_and_after_close_both_wait_until_next_trading_day(self):
        calendar = pd.bdate_range("2024-01-08", periods=4)
        events = pd.DataFrame([
            _event(
                balance=100,
                effective_date="2024-01-05",
                public_at="2024-01-08 10:30:00",
                announcement_id="INTRADAY",
            ),
            _event(
                balance=90,
                effective_date="2024-01-08",
                public_at="2024-01-08 18:30:00",
                announcement_id="AFTER_CLOSE",
            ),
        ])

        prepared = prepare_balance_events(events, calendar).set_index(
            "source_announcement_id"
        )

        self.assertEqual(
            prepared.loc["INTRADAY", "publication_session"],
            "TRADING_DAY_INTRADAY",
        )
        self.assertEqual(
            prepared.loc["AFTER_CLOSE", "publication_session"],
            "TRADING_DAY_AFTER_CLOSE",
        )
        self.assertEqual(
            prepared.loc["INTRADAY", "available_from"],
            pd.Timestamp("2024-01-09"),
        )
        self.assertEqual(
            prepared.loc["AFTER_CLOSE", "available_from"],
            pd.Timestamp("2024-01-09"),
        )

    def test_same_period_revision_preserves_versions_and_updates_when_known(self):
        revision_day = self.calendar[35]
        use_day = self.calendar[36]
        events = pd.DataFrame([
            _event(
                balance=100,
                effective_date="2023-12-31",
                public_at="2024-01-02 18:00:00",
                announcement_id="ORIGINAL",
                revision="ORIGINAL",
            ),
            _event(
                balance=95,
                effective_date="2023-12-31",
                public_at=revision_day.strftime("%Y-%m-%d") + " 18:00:00",
                announcement_id="CORRECTION",
                revision="CORRECTED",
            ),
        ])

        prepared = prepare_balance_events(events, self.calendar)
        before = build_balance_shock_20(
            events,
            self.calendar,
            signal_dates=[revision_day],
        ).iloc[0]
        after = build_balance_shock_20(
            events,
            self.calendar,
            signal_dates=[use_day],
        ).iloc[0]

        self.assertEqual(len(prepared), 2)
        self.assertEqual(
            before["current_source_announcement_id"],
            "ORIGINAL",
        )
        self.assertEqual(
            after["current_source_announcement_id"],
            "CORRECTION",
        )
        self.assertEqual(after["current_revision_version"], "CORRECTED")
        self.assertEqual(float(after["current_balance_yuan"]), 95)

    def test_late_old_period_revision_cannot_replace_newer_known_period(self):
        newer_public_day = self.calendar[25]
        old_revision_day = self.calendar[35]
        signal_day = self.calendar[36]
        events = pd.DataFrame([
            _event(
                balance=100,
                effective_date="2023-12-31",
                public_at="2024-01-02 18:00:00",
                announcement_id="OLD_ORIGINAL",
            ),
            _event(
                balance=80,
                effective_date="2024-01-31",
                public_at=(
                    newer_public_day.strftime("%Y-%m-%d")
                    + " 18:00:00"
                ),
                announcement_id="NEWER_PERIOD",
            ),
            _event(
                balance=90,
                effective_date="2023-12-31",
                public_at=(
                    old_revision_day.strftime("%Y-%m-%d")
                    + " 18:00:00"
                ),
                announcement_id="LATE_OLD_CORRECTION",
                revision="CORRECTED",
            ),
        ])

        row = build_balance_shock_20(
            events,
            self.calendar,
            signal_dates=[signal_day],
        ).iloc[0]

        self.assertEqual(
            row["current_source_announcement_id"],
            "NEWER_PERIOD",
        )
        self.assertEqual(float(row["current_balance_yuan"]), 80)
        self.assertEqual(
            row["current_effective_date"],
            pd.Timestamp("2024-01-31"),
        )

    def test_future_event_cannot_change_historical_factor_or_lineage(self):
        before = self._build().iloc[0]
        future_events = pd.concat([
            self._base_events(),
            pd.DataFrame([
                _event(
                    balance=1,
                    effective_date=self.calendar[55].strftime("%Y-%m-%d"),
                    public_at=(
                        self.calendar[56].strftime("%Y-%m-%d")
                        + " 10:30:00"
                    ),
                    announcement_id="FUTURE",
                )
            ]),
        ], ignore_index=True)

        after = self._build(events=future_events).iloc[0]

        self.assertEqual(
            float(after["balance_shock_20"]),
            float(before["balance_shock_20"]),
        )
        self.assertEqual(
            after["current_source_announcement_id"],
            before["current_source_announcement_id"],
        )
        self.assertEqual(
            after["lag_source_announcement_id"],
            before["lag_source_announcement_id"],
        )

    def test_missing_t_minus_20_balance_fails_closed_with_reason(self):
        late_public_day = self.calendar[30]
        events = pd.DataFrame([
            _event(
                balance=80,
                effective_date="2024-02-01",
                public_at=(
                    late_public_day.strftime("%Y-%m-%d")
                    + " 18:00:00"
                ),
                announcement_id="TOO_LATE_FOR_ANCHOR",
            )
        ])

        row = self._build(events=events).iloc[0]

        self.assertTrue(bool(row["pit_available"]) is False)
        self.assertTrue(np.isnan(row["balance_shock_20"]))
        self.assertEqual(
            row["factor_exclusion_reason"],
            "MISSING_T_MINUS_20_BALANCE",
        )

    def test_selected_quarantined_event_blocks_instead_of_falling_back(self):
        events = self._base_events()
        quarantine = pd.DataFrame([{
            "source_announcement_id": "CURRENT",
            "revision_version": "ORIGINAL",
            "quarantined": True,
            "quarantine_reason": "UNRESOLVED_BALANCE_CONFLICT",
        }])

        row = self._build(
            events=events,
            quarantine_mask=quarantine,
        ).iloc[0]

        self.assertEqual(
            row["current_source_announcement_id"],
            "CURRENT",
        )
        self.assertEqual(float(row["current_balance_yuan"]), 80_000_000)
        self.assertTrue(bool(row["quarantined"]))
        self.assertFalse(bool(row["factor_eligible"]))
        self.assertTrue(np.isnan(row["balance_shock_20"]))
        self.assertEqual(
            row["quarantine_reason"],
            "UNRESOLVED_BALANCE_CONFLICT",
        )
        self.assertEqual(
            row["factor_exclusion_reason"],
            "QUARANTINED_CURRENT_EVENT",
        )

    def test_embedded_quarantine_column_is_applied_automatically(self):
        events = self._base_events()
        events["quarantined"] = events[
            "source_announcement_id"
        ].eq("CURRENT")
        events["quarantine_reason"] = np.where(
            events["quarantined"],
            "UNRESOLVED_BALANCE_CONFLICT",
            "",
        )

        row = self._build(events=events).iloc[0]

        self.assertEqual(
            row["current_source_announcement_id"],
            "CURRENT",
        )
        self.assertTrue(bool(row["quarantined"]))
        self.assertFalse(bool(row["factor_eligible"]))
        self.assertEqual(
            row["factor_exclusion_reason"],
            "QUARANTINED_CURRENT_EVENT",
        )

    def test_quarantined_t_minus_20_event_blocks_without_fallback(self):
        events = self._base_events()
        quarantine = pd.DataFrame([{
            "bond_code": "123001",
            "source_announcement_id": "BASE",
            "effective_date": "2023-12-31",
            "revision_version": "ORIGINAL",
            "quarantined": True,
            "quarantine_reason": "BAD_ANCHOR_EVENT",
        }])

        row = self._build(
            events=events,
            quarantine_mask=quarantine,
        ).iloc[0]

        self.assertEqual(row["lag_source_announcement_id"], "BASE")
        self.assertEqual(float(row["lag_balance_yuan"]), 100_000_000)
        self.assertTrue(bool(row["quarantined"]))
        self.assertFalse(bool(row["factor_eligible"]))
        self.assertTrue(np.isnan(row["balance_shock_20"]))
        self.assertEqual(
            row["factor_exclusion_reason"],
            "QUARANTINED_T_MINUS_20_EVENT",
        )

    def test_sample_quarantine_blocks_only_requested_signal_sample(self):
        quarantine = pd.DataFrame([{
            "bond_code": "123001",
            "signal_date": self.signal_date,
            "quarantined": True,
            "quarantine_reason": "INTERVAL_AUDIT_PENDING",
        }])

        row = self._build(sample_quarantine=quarantine).iloc[0]

        self.assertTrue(bool(row["pit_available"]))
        self.assertFalse(bool(row["factor_eligible"]))
        self.assertTrue(np.isnan(row["balance_shock_20"]))
        self.assertEqual(
            row["factor_exclusion_reason"],
            "QUARANTINED_SAMPLE",
        )

    def test_quarantine_mask_cannot_silently_miss_event_rows(self):
        events = self._base_events()
        quarantine = pd.DataFrame([{
            "source_announcement_id": "TYPO_DOES_NOT_EXIST",
            "quarantined": True,
            "quarantine_reason": "MUST_NOT_BYPASS",
        }])

        with self.assertRaisesRegex(ValueError, "unmatched quarantined keys"):
            self._build(
                events=events,
                quarantine_mask=quarantine,
            )

    def test_quarantine_mask_rejects_missing_flags(self):
        events = self._base_events()
        quarantine = pd.DataFrame([{
            "source_announcement_id": "CURRENT",
            "quarantined": pd.NA,
        }])

        with self.assertRaisesRegex(ValueError, "must not contain missing"):
            self._build(
                events=events,
                quarantine_mask=quarantine,
            )

    def test_next_day_suspension_does_not_change_pit_factor(self):
        plain = self._build().iloc[0]
        context = pd.DataFrame([{
            "bond_code": "123001",
            "signal_date": self.signal_date,
            "next_day_tradable": False,
            "execution_reason": "NEXT_DAY_SUSPENDED",
            "return_label_available": True,
            "terminal_cash_status": "NOT_TERMINAL",
        }])

        row = self._build(usability_context=context).iloc[0]

        self.assertEqual(
            float(row["balance_shock_20"]),
            float(plain["balance_shock_20"]),
        )
        self.assertEqual(
            row["current_source_announcement_id"],
            plain["current_source_announcement_id"],
        )
        self.assertFalse(bool(row["execution_usable"]))
        self.assertEqual(
            row["execution_exclusion_reason"],
            "NEXT_DAY_SUSPENDED",
        )
        self.assertTrue(bool(row["label_usable"]))

    def test_long_missing_price_degrades_label_without_changing_factor(self):
        plain = self._build().iloc[0]
        context = pd.DataFrame([{
            "bond_code": "123001",
            "signal_date": self.signal_date,
            "next_day_tradable": True,
            "return_label_available": False,
            "return_label_reason": "LONG_MISSING_PRICE",
            "terminal_cash_status": "NOT_TERMINAL",
        }])

        row = self._build(usability_context=context).iloc[0]

        self.assertEqual(
            float(row["balance_shock_20"]),
            float(plain["balance_shock_20"]),
        )
        self.assertTrue(bool(row["execution_usable"]))
        self.assertFalse(bool(row["label_usable"]))
        self.assertEqual(
            row["label_exclusion_reason"],
            "LONG_MISSING_PRICE",
        )

    def test_unconfirmed_terminal_cash_is_not_manufactured(self):
        context = pd.DataFrame([{
            "bond_code": "123001",
            "signal_date": self.signal_date,
            "next_day_tradable": False,
            "execution_reason": "TERMINATED",
            "return_label_available": True,
            "terminal_cash_status": "UNCONFIRMED",
        }])

        row = self._build(usability_context=context).iloc[0]

        self.assertTrue(bool(row["factor_eligible"]))
        self.assertFalse(bool(row["return_label_available"]))
        self.assertFalse(bool(row["label_usable"]))
        self.assertEqual(
            row["label_exclusion_reason"],
            "UNCONFIRMED_TERMINAL_CASH",
        )
        self.assertNotIn("terminal_cash_amount", row.index)
        self.assertNotIn("return_value", row.index)

    def test_signal_date_must_be_in_explicit_calendar(self):
        with self.assertRaisesRegex(ValueError, "members of trading_calendar"):
            self._build(signal_dates=["2024-01-06"])

    def test_non_positive_balance_is_rejected(self):
        events = pd.DataFrame([
            _event(
                balance=0,
                effective_date="2023-12-31",
                public_at="2024-01-02 18:00:00",
                announcement_id="INVALID",
            )
        ])

        with self.assertRaisesRegex(ValueError, "finite and positive"):
            prepare_balance_events(events, self.calendar)


if __name__ == "__main__":
    unittest.main()
