"""Repeated local command benchmarks backed by the existing run store."""

from __future__ import annotations

import json
import platform
import statistics
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

from perfrunbench.resource.budget import ResourceBudget
from perfrunbench.resource.run_state import write_json
from perfrunbench.resource.workload_runner import run_with_budget


def benchmark_command(
    command: list[str],
    *,
    warmup: int = 1,
    runs: int = 5,
    timeout_seconds: float = 300.0,
    output: str | Path | None = None,
) -> tuple[int, Path]:
    """Run an argv command repeatedly; preserve each trial's raw run artifacts."""
    if not command:
        raise ValueError("a command is required after --")
    if warmup < 0 or runs < 1 or timeout_seconds <= 0:
        raise ValueError("warmup must be >= 0, runs >= 1, and timeout > 0")
    target = Path(output) if output else Path("results/reports") / f"benchmark_{datetime.now():%Y%m%d_%H%M%S_%f}.json"
    if target.exists():
        raise FileExistsError(f"result already exists: {target}")

    trials: list[dict[str, Any]] = []
    status = "completed"
    return_code = 0
    for index in range(warmup + runs):
        phase = "warmup" if index < warmup else "measured"
        print(f"{phase} {index + 1 if phase == 'warmup' else index - warmup + 1}/{warmup if phase == 'warmup' else runs}", file=sys.stderr)
        return_code, run_dir = run_with_budget(
            command,
            ResourceBudget(enforce=False),
            capture_output=True,
            sample_interval_seconds=0.01,
            timeout_seconds=timeout_seconds,
        )
        summary = json.loads((run_dir / "resource_summary.json").read_text(encoding="utf-8"))
        seconds = summary.get("workload_wall_seconds")
        trial = {
            "phase": phase,
            "run_id": run_dir.name,
            "run_dir": str(run_dir.resolve()),
            "wall_seconds": seconds,
            "return_code": return_code,
        }
        trials.append(trial)
        if return_code != 0 or not isinstance(seconds, (int, float)):
            status = "failed"
            break

    values = [float(t["wall_seconds"]) for t in trials if t["phase"] == "measured" and t["return_code"] == 0]
    report: dict[str, Any] = {
        "schema_version": "1.0",
        "kind": "perfrunbench_command_benchmark",
        "status": status,
        "command": command,
        "warmup_requested": warmup,
        "runs_requested": runs,
        "timeout_seconds": timeout_seconds,
        "environment": {
            "platform": platform.platform(),
            "machine": platform.machine(),
            "python": sys.version.split()[0],
            "cwd": str(Path.cwd()),
        },
        "trials": trials,
        "statistics": _statistics(values) if status == "completed" else None,
    }
    write_json(target, report)
    print(f"Result: {target.resolve()}")
    if status == "completed":
        stats = report["statistics"]
        print(f"Median: {stats['median_seconds']:.6f} s  Mean: {stats['mean_seconds']:.6f} s  Runs: {runs}")
    else:
        print(f"Benchmark stopped after a failed {trials[-1]['phase']} run: {trials[-1]['run_dir']}", file=sys.stderr)
    return (0 if status == "completed" else return_code or 1), target


def compare_benchmarks(baseline: str | Path, candidate: str | Path) -> dict[str, Any]:
    """Return a descriptive comparison; do not infer statistical significance."""
    first = _load_complete_report(Path(baseline))
    second = _load_complete_report(Path(candidate))
    base = float(first["statistics"]["median_seconds"])
    new = float(second["statistics"]["median_seconds"])
    if base <= 0 or new <= 0:
        raise ValueError("benchmark median must be positive")
    return {
        "baseline": str(Path(baseline).resolve()),
        "candidate": str(Path(candidate).resolve()),
        "baseline_median_seconds": base,
        "candidate_median_seconds": new,
        "speedup": base / new,
        "time_change_percent": (new / base - 1) * 100,
        "same_platform": first["environment"].get("platform") == second["environment"].get("platform"),
        "interpretation": "descriptive_only",
    }


def _statistics(values: list[float]) -> dict[str, float | int]:
    if not values:
        raise ValueError("no measured runs")
    return {
        "count": len(values),
        "mean_seconds": statistics.mean(values),
        "median_seconds": statistics.median(values),
        "min_seconds": min(values),
        "max_seconds": max(values),
        "stdev_seconds": statistics.stdev(values) if len(values) > 1 else 0.0,
    }


def _load_complete_report(path: Path) -> dict[str, Any]:
    report = json.loads(path.read_text(encoding="utf-8"))
    if report.get("kind") != "perfrunbench_command_benchmark" or report.get("status") != "completed":
        raise ValueError(f"not a completed PerfRunbench command benchmark: {path}")
    if not isinstance(report.get("statistics"), dict):
        raise ValueError(f"benchmark statistics missing: {path}")
    return report
