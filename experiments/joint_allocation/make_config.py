"""Materialize a capability-bound prospective pilot policy configuration."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from perfrunbench.recommendation.schemas import atomic_write_json, file_sha256, stable_digest
from perfrunbench.resource_allocation.candidates import candidate_allocations, physical_cpu_pool


def build_config(cap: dict, *, server: Path, model: Path, tasks: Path, runtime_source_commit: str,
                 native_libraries: list[Path], port: int = 18993) -> dict:
    pool = physical_cpu_pool(cap, 16)
    plans = candidate_allocations(cap, pool, (1, 2, 4, 8, 12))
    half = round(cap["cbm_mask"].bit_count() * .5)
    quarter = round(cap["cbm_mask"].bit_count() * .25)
    three_quarters = round(cap["cbm_mask"].bit_count() * .75)
    schedule = {"shared_default": ["shared_default"], "cpu_placement": ["cpu_8_cache_shared"],
        "llc_only": [f"cpu_shared_cache_{half}"], "joint_fixed": [f"cpu_8_cache_{half}"],
        "adaptive_cpu": ["shared_default", "cpu_4_cache_shared", "cpu_8_cache_shared", "cpu_12_cache_shared"],
        "adaptive_joint": ["shared_default", f"cpu_4_cache_{three_quarters}", f"cpu_8_cache_{half}", f"cpu_12_cache_{quarter}"]}
    conditional = {}
    for workers, splits in ((2, (12, 8, 4)), (8, (8, 4, 2)), (16, (1, 2, 4))):
        conditional[str(workers)] = {"adaptive_cpu": ["shared_default", *[f"cpu_{n}_cache_shared" for n in splits]],
            "adaptive_joint": ["shared_default", *[f"cpu_{n}_cache_{ways}" for n, ways in zip(splits, (quarter, half, three_quarters))]]}
    if any(name not in {plan.allocation_id for plan in plans} for ids in schedule.values() for name in ids):
        raise ValueError("Cache geometry cannot represent the registered balanced trial schedule")
    return {"schema_version": "1.0", "server": str(server.resolve()), "server_sha256": file_sha256(server),
        "model": str(model.resolve()), "model_sha256": file_sha256(model), "runtime_source_commit": runtime_source_commit,
        "native_library_sha256": {str(path.resolve()): file_sha256(path) for path in native_libraries},
        "port": port, "threads": 16, "cpu_pool": pool, "llm_cpu_counts": [1, 2, 4, 8, 12], "tasks_path": str(tasks.resolve()),
        "resctrl_root": cap["resctrl_root"], "minimum_window_seconds": 2.0, "policy_timeout_seconds": 120.0,
        "seed": 20261118, "policy_candidates": schedule, "candidate_schedules_by_workers": conditional,
        "allocator": {"background_slowdown_limit": .15, "minimum_gain": .02, "windows_per_candidate": 3,
                      "minimum_window_seconds": 2.0, "maximum_trial_candidates": 4, "budget_seconds": 180.0, "validation_windows": 3}}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--capability", type=Path, required=True)
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--tasks", type=Path, required=True)
    parser.add_argument("--runtime-source-commit", required=True)
    parser.add_argument("--native-library", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Refusing to overwrite a policy config")
    config = build_config(json.loads(args.capability.read_text()), server=args.server, model=args.model,
        tasks=args.tasks, runtime_source_commit=args.runtime_source_commit, native_libraries=args.native_library)
    atomic_write_json(args.output, config)
    print(json.dumps({"output": str(args.output), "policy_digest": stable_digest(config)}))
