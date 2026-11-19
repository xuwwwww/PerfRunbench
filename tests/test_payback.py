from __future__ import annotations

import io
import json
import unittest
from contextlib import redirect_stdout

from perfrunbench.cli import main
from perfrunbench.payback import estimate_payback


class PaybackTest(unittest.TestCase):
    def test_search_longer_than_one_job_saving_pays_after_reuse(self) -> None:
        one = estimate_payback(baseline_minutes=10, tuned_minutes=8, search_minutes=3, jobs=1)
        two = estimate_payback(baseline_minutes=10, tuned_minutes=8, search_minutes=3, jobs=2)
        self.assertEqual(one["net_minutes_saved"], -1)
        self.assertEqual(two["net_minutes_saved"], 1)
        self.assertEqual(two["first_job_count_with_net_saving"], 2)

    def test_equal_time_only_breaks_even_then_saves(self) -> None:
        result = estimate_payback(baseline_minutes=10, tuned_minutes=8, search_minutes=2, jobs=1)
        self.assertFalse(result["pays_back_for_jobs"])
        self.assertEqual(result["first_job_count_with_net_saving"], 2)

    def test_slower_tuned_job_never_pays_back(self) -> None:
        result = estimate_payback(baseline_minutes=10, tuned_minutes=11, search_minutes=1, jobs=100)
        self.assertIsNone(result["first_job_count_with_net_saving"])

    def test_cli_json(self) -> None:
        out = io.StringIO()
        with redirect_stdout(out):
            code = main(["payback", "--baseline-minutes", "10", "--tuned-minutes", "8",
                         "--search-minutes", "3", "--jobs", "2", "--json"])
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out.getvalue())["net_minutes_saved"], 1)


if __name__ == "__main__":
    unittest.main()
