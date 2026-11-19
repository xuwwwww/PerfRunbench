"""Scenario arithmetic for deciding whether tuning time can be recovered.

Inputs are complete-job times supplied by the user. The calculation does not
infer job time from a short benchmark or claim that a cached setting is valid.
"""

from __future__ import annotations

from decimal import Decimal


def estimate_payback(*, baseline_minutes: float, tuned_minutes: float,
                     search_minutes: float, jobs: int) -> dict[str, str | float | int | None | bool]:
    baseline = Decimal(str(baseline_minutes))
    tuned = Decimal(str(tuned_minutes))
    search = Decimal(str(search_minutes))
    if not (baseline.is_finite() and tuned.is_finite() and search.is_finite()):
        raise ValueError("all times must be finite")
    if baseline <= 0 or tuned <= 0 or search < 0:
        raise ValueError("job times must be positive and search time must be nonnegative")
    if isinstance(jobs, bool) or not isinstance(jobs, int) or jobs < 1:
        raise ValueError("jobs must be a positive integer")

    saved_each = baseline - tuned
    total_baseline = baseline * jobs
    total_tuned = search + tuned * jobs
    first_saving_job = None
    if saved_each > 0:
        first_saving_job = int(search // saved_each) + 1

    return {
        "kind": "payback_scenario",
        "baseline_minutes_per_job": float(baseline),
        "tuned_minutes_per_job": float(tuned),
        "search_minutes": float(search),
        "jobs": jobs,
        "minutes_saved_per_job_before_search": float(saved_each),
        "baseline_total_minutes": float(total_baseline),
        "tune_then_reuse_total_minutes": float(total_tuned),
        "net_minutes_saved": float(total_baseline - total_tuned),
        "pays_back_for_jobs": total_tuned < total_baseline,
        "first_job_count_with_net_saving": first_saving_job,
    }
