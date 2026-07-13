"""ML 双低重排序的时序、候选池、评分和权重契约。"""
from __future__ import annotations

import unittest

import numpy as np
import pandas as pd

from src.backtest.run_ml_reranker import _model, _prediction_diagnostics
from src.strategy import ml_reranker


class TestWeeklyDataset(unittest.TestCase):
    def setUp(self):
        self.idx = pd.date_range("2023-01-02", periods=20, freq="B")
        self.cols = ["110001", "110002", "110003"]
        self.raw = pd.DataFrame({
            "110001": np.arange(20) + 100.0,
            "110002": np.arange(20) + 110.0,
            "110003": np.arange(20) + 120.0,
        }, index=self.idx)
        self.open = pd.DataFrame(100.0, index=self.idx, columns=self.cols)
        self.close = self.open.copy()
        self.eligible = pd.DataFrame(True, index=self.idx, columns=self.cols)
        self.features = {name: self.raw.copy() for name in ml_reranker.FEATURE_COLUMNS
                         if name != "missing_frac"}

    def test_label_is_next_open_to_following_next_open(self):
        # 第一信号日 1/6，入口 1/9；下一信号日 1/13，退出 1/16。
        self.open.loc[pd.Timestamp("2023-01-09"), "110001"] = 100.0
        self.open.loc[pd.Timestamp("2023-01-16"), "110001"] = 110.0
        data = ml_reranker.build_weekly_dataset(
            self.raw, self.open, self.close, self.eligible, self.features,
            candidate_pool=3,
        )
        row = data[(data["signal_date"] == pd.Timestamp("2023-01-06"))
                   & (data["bond_code"] == "110001")].iloc[0]
        self.assertEqual(row["entry_date"], pd.Timestamp("2023-01-09"))
        self.assertEqual(row["exit_date"], pd.Timestamp("2023-01-16"))
        self.assertAlmostEqual(float(row["future_return"]), 0.10, places=8)

    def test_candidate_pool_and_eligibility_apply_on_signal_day(self):
        self.eligible.loc[:, "110001"] = False
        data = ml_reranker.build_weekly_dataset(
            self.raw, self.open, self.close, self.eligible, self.features,
            candidate_pool=1,
        )
        self.assertNotIn("110001", set(data["bond_code"]))
        self.assertEqual(data.groupby("signal_date")["bond_code"].count().max(), 1)

    def test_exit_open_missing_uses_only_prior_known_close(self):
        self.open.loc[pd.Timestamp("2023-01-16"), "110001"] = np.nan
        self.close.loc[pd.Timestamp("2023-01-13"), "110001"] = 80.0
        # This later close must not leak into a label intended for the open.
        self.close.loc[pd.Timestamp("2023-01-16"), "110001"] = 50.0
        data = ml_reranker.build_weekly_dataset(
            self.raw, self.open, self.close, self.eligible, self.features,
            candidate_pool=3,
        )
        row = data[(data["signal_date"] == pd.Timestamp("2023-01-06"))
                   & (data["bond_code"] == "110001")].iloc[0]
        self.assertAlmostEqual(float(row["future_return"]), -0.20, places=8)
        self.assertTrue(bool(row["used_exit_fallback"]))


class TestLeakageGuard(unittest.TestCase):
    def test_training_requires_label_end_strictly_before_cutoff(self):
        data = pd.DataFrame({
            "exit_date": pd.to_datetime(["2021-12-31", "2022-01-01", "2022-01-02", None]),
            "target_rank": [0.1, 0.2, 0.3, 0.4],
        })
        mask = ml_reranker.strict_train_mask(data, "2022-01-01")
        self.assertEqual(mask.tolist(), [True, False, False, False])

    def test_validation_label_must_end_inside_validation_year(self):
        data = pd.DataFrame({
            "signal_date": pd.to_datetime(["2022-12-23", "2022-12-30", "2023-01-06"]),
            "exit_date": pd.to_datetime(["2022-12-30", "2023-01-06", "2023-01-13"]),
            "target_rank": [0.1, 0.2, 0.3],
        })
        mask = ml_reranker.validation_mask(data, 2022)
        self.assertEqual(mask.tolist(), [True, False, False])

    def test_models_keep_all_missing_feature_columns(self):
        x = pd.DataFrame(np.nan, index=range(8), columns=ml_reranker.FEATURE_COLUMNS)
        y = np.linspace(-0.5, 0.5, len(x))
        for name in ("ridge", "hgb"):
            model = _model(name)
            model.fit(x, y, model__sample_weight=np.ones(len(x)))
            pred = model.predict(x)
            self.assertEqual(len(pred), len(x))


class TestScoresAndWeights(unittest.TestCase):
    def test_higher_prediction_gets_better_lower_score(self):
        rows = pd.DataFrame({
            "signal_date": pd.to_datetime(["2023-01-06"] * 3),
            "bond_code": ["A", "B", "C"],
            "double_low": [1 / 3, 2 / 3, 1.0],
            "prediction": [0.1, 0.9, 0.2],
        })
        base, blend = ml_reranker.scores_from_predictions(rows, ["A", "B", "C"], ml_weight=0.3)
        self.assertLess(float(base.loc["2023-01-06", "A"]),
                        float(base.loc["2023-01-06", "B"]))
        # B 的 ML 预测最好，因此混合后相对纯双低得到改善。
        improvement_b = base.loc["2023-01-06", "B"] - blend.loc["2023-01-06", "B"]
        improvement_a = base.loc["2023-01-06", "A"] - blend.loc["2023-01-06", "A"]
        self.assertGreater(float(improvement_b), float(improvement_a))

    def test_non_signal_days_are_nan_hold_instructions(self):
        signals = pd.DataFrame(
            [[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]],
            index=pd.to_datetime(["2023-01-06", "2023-01-13"]),
            columns=["A", "B", "C"],
        )
        calendar = pd.date_range("2023-01-02", "2023-01-13", freq="B")
        weights = ml_reranker.signal_scores_to_weights(
            signals, calendar, n_hold=2, buffer_mult=1.0,
        )
        self.assertTrue(weights.loc[pd.Timestamp("2023-01-09")].isna().all())
        self.assertAlmostEqual(float(weights.loc[pd.Timestamp("2023-01-06")].sum()), 1.0)

    def test_mean_rank_ic(self):
        rows = pd.DataFrame({
            "signal_date": ["2023-01-06"] * 5,
            "prediction": [1, 2, 3, 4, 5],
            "future_return": [10, 20, 30, 40, 50],
        })
        result = ml_reranker.mean_rank_ic(rows)
        self.assertAlmostEqual(result["mean_ic"], 1.0)
        self.assertEqual(result["positive_rate_pct"], 100.0)

    def test_empty_predictions_return_empty_score_wides(self):
        base, blend = ml_reranker.scores_from_predictions(
            pd.DataFrame(), ["A", "B"], ml_weight=0.3,
        )
        self.assertEqual(base.shape, (0, 2))
        self.assertEqual(blend.shape, (0, 2))

    def test_unknown_bond_code_is_ignored(self):
        rows = pd.DataFrame({
            "signal_date": pd.to_datetime(["2023-01-06", "2023-01-06"]),
            "bond_code": ["A", "UNKNOWN"],
            "double_low": [0.2, 0.1],
            "prediction": [0.5, 0.9],
        })
        base, blend = ml_reranker.scores_from_predictions(rows, ["A"], ml_weight=0.3)
        self.assertTrue(pd.notna(base.loc[pd.Timestamp("2023-01-06"), "A"]))
        self.assertEqual(blend.columns.tolist(), ["A"])

    def test_buffered_diagnostic_excludes_unlabeled_final_signal(self):
        codes = [f"B{i:02d}" for i in range(20)]
        rows = []
        for day, future in (("2023-01-06", 0.01), ("2023-01-13", np.nan)):
            for i, code in enumerate(codes):
                rows.append({
                    "signal_date": pd.Timestamp(day),
                    "bond_code": code,
                    "prediction": float(20 - i),
                    "double_low": (i + 1) / 20,
                    "future_return": future,
                    "used_exit_fallback": False,
                })
        rows = pd.DataFrame(rows)
        weights = pd.DataFrame(
            1 / 20, index=pd.to_datetime(["2023-01-06", "2023-01-13"]), columns=codes,
        )
        diag = _prediction_diagnostics(rows, weights, weights)
        self.assertEqual(diag["gross_one_cycle_buffered_targets"]["n_dates"], 1)

    def test_buffered_diagnostic_never_fills_target_label_with_zero(self):
        codes = [f"B{i:02d}" for i in range(20)]
        rows = pd.DataFrame({
            "signal_date": [pd.Timestamp("2023-01-06")] * 20,
            "bond_code": codes,
            "prediction": np.arange(20, dtype=float),
            "double_low": np.arange(20, dtype=float) / 20,
            "future_return": [0.01] * 19 + [np.nan],
            "used_exit_fallback": False,
        })
        weights = pd.DataFrame(
            1 / 20, index=pd.to_datetime(["2023-01-06"]), columns=codes,
        )
        diag = _prediction_diagnostics(rows, weights, weights)
        buffered = diag["gross_one_cycle_buffered_targets"]
        self.assertEqual(buffered["n_target_dates"], 1)
        self.assertEqual(buffered["n_dates"], 0)
        self.assertEqual(buffered["n_excluded_incomplete_dates"], 1)
        self.assertEqual(buffered["base_label_coverage_pct"], 95.0)


if __name__ == "__main__":
    unittest.main()
