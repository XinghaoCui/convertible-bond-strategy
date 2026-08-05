import unittest
from unittest.mock import patch

import pandas as pd

from src.data.fetch_daily import _fetch_loop, run


class FetchDailyConcurrencyTest(unittest.TestCase):
    @patch("src.data.fetch_daily.polite_sleep")
    @patch("src.data.fetch_daily.save_daily")
    @patch("src.data.fetch_daily.daily_exists_fresh")
    def test_parallel_loop_preserves_skip_success_and_failure_counts(
        self, is_fresh, save_daily, _sleep,
    ):
        is_fresh.side_effect = lambda _kind, code, _floor: code == "000002"

        def fetcher(code):
            if code == "000003":
                raise RuntimeError("temporary source failure")
            if code == "000004":
                return pd.DataFrame()
            return pd.DataFrame({"date": ["2026-07-31"], "close": [10.0]})

        result = _fetch_loop(
            "stock",
            ["000001", "000002", "000003", "000004", "000005"],
            fetcher,
            refresh=False,
            fresh_floor="2026-07-31",
            workers=4,
        )

        self.assertEqual(result, (2, 1, ["000003", "000004"]))
        self.assertEqual(
            {call.args[1] for call in save_daily.call_args_list},
            {"000001", "000005"},
        )
        self.assertEqual(_sleep.call_count, 4)

    def test_run_rejects_worker_count_outside_guardrail(self):
        with self.assertRaisesRegex(ValueError, "workers must be between"):
            run(workers=0)
        with self.assertRaisesRegex(ValueError, "workers must be between"):
            run(workers=9)


if __name__ == "__main__":
    unittest.main()
