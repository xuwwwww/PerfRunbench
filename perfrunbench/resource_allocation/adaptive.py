"""Bounded CPU/cache search with measured background-completion constraints."""
from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
from statistics import median
import time
from typing import Any, Callable

from perfrunbench.recommendation.schemas import atomic_write_json
from .schemas import Allocation, Window


@dataclass(frozen=True)
class AllocatorConfig:
    background_slowdown_limit: float = 0.15
    minimum_gain: float = 0.02
    windows_per_candidate: int = 3
    minimum_window_seconds: float = 2.0
    maximum_trial_candidates: int = 12
    budget_seconds: float = 300.0
    validation_windows: int = 3

    def validate(self) -> None:
        if any(isinstance(v, bool) or not isinstance(v, int) or v < 1 for v in
               (self.windows_per_candidate, self.maximum_trial_candidates, self.validation_windows)):
            raise ValueError("Candidate and window bounds must be positive integers")
        if self.windows_per_candidate < 3 or self.validation_windows < 3:
            raise ValueError("Three independent observation windows per candidate/validation are required")
        if not 0 <= self.minimum_gain < 1 or not 0 <= self.background_slowdown_limit:
            raise ValueError("Invalid objective or slowdown threshold")
        if any(not math.isfinite(v) for v in (self.minimum_gain, self.background_slowdown_limit,
                                              self.minimum_window_seconds, self.budget_seconds)):
            raise ValueError("All allocator thresholds must be finite")
        if self.minimum_window_seconds <= 0 or self.budget_seconds <= 0:
            raise ValueError("A positive observation duration and budget are required")


def run_allocator(*, session: Any, candidates: list[Allocation], observe: Callable[[Allocation, str, float], Window],
                  output: Path, config: AllocatorConfig = AllocatorConfig()) -> dict[str, Any]:
    """Apply real joint allocations, collect bounded windows and validate fresh work.

    `observe` owns workload-specific token, completion and correctness measurements.
    It must honor its timeout. The orchestration command itself must also run under
    the existing budget runner's process-tree timeout. The first candidate is the
    declared reference. Trial costs and harmful exploration windows are retained.
    A feasible final allocation is not a guarantee about earlier exploration.
    """
    config.validate()
    if not candidates or len({c.allocation_id for c in candidates}) != len(candidates):
        raise ValueError("A nonempty, unique declared candidate list is required")
    if output.exists():
        raise ValueError("Allocator output already exists")
    started = time.perf_counter()
    history = []
    control_seconds = 0.0
    accepted = candidates[0]
    best_rate = None
    feasible_found = False
    examined = []
    record: dict[str, Any] = {"schema_version": "1.0", "status": "running", "config": asdict(config),
        "reference": candidates[0].allocation_id, "candidates": [c.to_dict() for c in candidates], "history": history}

    def save() -> None:
        nonlocal control_seconds
        mark = time.perf_counter()
        record.update(control_seconds=control_seconds, elapsed_seconds=time.perf_counter() - started)
        atomic_write_json(output, record)
        control_seconds += time.perf_counter() - mark

    def apply(candidate: Allocation) -> None:
        nonlocal control_seconds
        mark = time.perf_counter()
        readback = session.apply(candidate)
        control_seconds += time.perf_counter() - mark
        history.append({"kind": "application", "allocation_id": candidate.allocation_id, "readback": readback})
        save()

    def window(candidate: Allocation, phase: str) -> Window:
        nonlocal control_seconds
        remaining = config.budget_seconds - (time.perf_counter() - started)
        if remaining <= 0:
            raise TimeoutError("Allocator elapsed-time budget exhausted")
        value = observe(candidate, phase, remaining)
        value.validate()
        if value.allocation_id != candidate.allocation_id or value.phase != phase:
            raise ValueError("Observation identity/phase mismatch")
        if value.duration_seconds < config.minimum_window_seconds:
            raise ValueError("Observation shorter than the registered minimum window")
        control_seconds += value.control_seconds
        history.append({"kind": "observation", **asdict(value), "throughput": value.throughput,
                        "background_slowdown": value.background_slowdown})
        save()
        if not value.correct or not value.measurement_valid:
            raise ValueError("Incorrect work or invalid measurements cannot drive allocation")
        return value

    save()
    try:
        for candidate in candidates[:config.maximum_trial_candidates]:
            apply(candidate)
            window(candidate, "settling")  # charged, excluded from candidate ranking
            windows = []
            for _ in range(config.windows_per_candidate):
                value = window(candidate, "probe")
                windows.append(value)
                if value.background_slowdown > config.background_slowdown_limit:
                    break  # stop a harmful candidate, preserve this observation
            feasible = len(windows) == config.windows_per_candidate and all(
                w.background_slowdown <= config.background_slowdown_limit for w in windows)
            rate = median(w.throughput for w in windows)
            examined.append({"allocation_id": candidate.allocation_id, "feasible": feasible,
                             "probe_throughput": rate, "probe_windows": len(windows)})
            if feasible and (best_rate is None or rate > best_rate * (1 + config.minimum_gain)):
                accepted, best_rate, feasible_found = candidate, rate, True
            else:
                apply(accepted)
            save()
        apply(accepted)
        window(accepted, "settling")
        record["pre_validation_seconds"] = time.perf_counter() - started
        validation = [window(accepted, "validation") for _ in range(config.validation_windows)]
        valid_final = feasible_found and all(w.background_slowdown <= config.background_slowdown_limit for w in validation)
        rejected_validation = None
        if not valid_final:
            rejected_validation = [asdict(w) for w in validation]
            apply(candidates[0])
            window(candidates[0], "settling")
            record["pre_validation_seconds"] = time.perf_counter() - started
            validation = [window(candidates[0], "validation") for _ in range(config.validation_windows)]
        record.update(status="validated" if valid_final else "no_validated_feasible_allocation",
            selected=accepted.allocation_id if valid_final else candidates[0].allocation_id,
            trials=examined, final_validation=[asdict(w) for w in validation],
            rejected_candidate_validation=rejected_validation,
            validation_is_fresh=True, transient_slowdown_included=True)
        save()
    except BaseException as exc:
        record.update(status="failed", error=f"{type(exc).__name__}: {exc}", trials=examined)
        try:
            apply(candidates[0])
        finally:
            save()
        raise
    # Final flush is included in the public end-to-end call duration by the caller.
    return record
