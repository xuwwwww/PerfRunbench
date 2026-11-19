"""Audit registered real joint-allocation trials. Targets never become outputs."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from statistics import mean, median

from perfrunbench.recommendation.schemas import atomic_write_json, stable_digest
from experiments.joint_allocation.protocol import POLICIES


def geomean(values):
    return math.exp(mean(math.log(value) for value in values)) if values else None


def analyze(registry_path: Path, results: Path, output: Path, overhead_summary: Path | None = None) -> dict:
    registry = json.loads(registry_path.read_text())
    if registry.get("registry_digest") != stable_digest({k: v for k, v in registry.items() if k != "registry_digest"}):
        raise ValueError("Registry integrity check failed")
    registered = {case["case_id"] for case in registry["cases"]}
    raw_rows, rows, attempts = [], {}, []
    for path in results.rglob("case.json"):
        data = json.loads(path.read_text())
        if data["case_id"] not in registered:
            raise ValueError(f"Unregistered case: {path}")
        attempts.append({"case_id": data["case_id"], "block": data.get("block"), "status": data["status"], "source": str(path)})
        if data["status"] != "completed":
            continue
        if data.get("result_origin") != "real_linux_hardware":
            raise ValueError(f"Fixture or unclassified results cannot enter the primary evaluation: {path}")
        if data.get("experiment_phase") != "primary":
            raise ValueError(f"Pilot measurements cannot enter the primary evaluation: {path}")
        if data["registry_digest"] != registry["registry_digest"]:
            raise ValueError(f"Run used a different frozen registry: {path}")
        for item in data["policies"]:
            key = (data["case_id"], data["block"], item["policy"])
            if key in rows:
                raise ValueError(f"Duplicate completed run: {key}")
            windows = item["windows"]
            valid = bool(windows and all(w["phase"] == "validation" and w["correct"] and w["measurement_valid"]
                                        and w["duration_seconds"] > 0 for w in windows))
            tokens = sum(w["output_tokens"] for w in windows)
            seconds = sum(w["duration_seconds"] for w in windows)
            slowdown = [mean(w["background_job_seconds"]) / w["isolated_background_seconds"] - 1 for w in windows]
            row = {"case_id": data["case_id"], "platform_id": data["platform_id"], "block": data["block"],
                "policy": item["policy"], "status": item["status"], "selected": item["selected"],
                "valid": valid, "throughput": tokens / seconds if valid and seconds > 0 else None,
                "background_slowdown": mean(slowdown) if valid else None,
                "policy_total_seconds": item["total_seconds"], "validation_seconds": seconds,
                "validation_control_seconds": sum(w["control_seconds"] for w in windows), "source": str(path)}
            rows[key] = row
            raw_rows.append(row)
    completed_cases = []
    comparisons = []
    for case_id in sorted(registered):
        keys = [(case_id, block, policy) for block in range(registry["blocks"]) for policy in POLICIES]
        if all(key in rows and rows[key]["valid"] for key in keys):
            completed_cases.append(case_id)
            for block in range(registry["blocks"]):
                default = rows[(case_id, block, "shared_default")]
                cpu = rows[(case_id, block, "adaptive_cpu")]
                cpu_static = rows[(case_id, block, "cpu_placement")]
                joint = rows[(case_id, block, "adaptive_joint")]
                comparisons.append({"case_id": case_id, "block": block,
                    "joint_vs_default": joint["throughput"] / default["throughput"],
                    "joint_vs_cpu_placement": joint["throughput"] / cpu["throughput"],
                    "joint_vs_static_cpu_placement": joint["throughput"] / cpu_static["throughput"],
                    "default_background_slowdown": default["background_slowdown"],
                    "joint_background_slowdown": joint["background_slowdown"]})
    full = len(completed_cases) == len(registered) == 192
    case_ratios = {case: {metric: geomean([r[metric] for r in comparisons if r["case_id"] == case])
                         for metric in ("joint_vs_default", "joint_vs_cpu_placement", "joint_vs_static_cpu_placement")} for case in completed_cases}
    # Partial comparisons are diagnostic, not silently promoted to the primary result.
    primary = {"inference_throughput_gain_percent": None, "versus_cpu_placement_gain_percent": None,
               "versus_static_cpu_placement_gain_percent": None,
               "worst_background_slowdown_default_percent": None, "worst_background_slowdown_joint_percent": None,
               "amortized_overhead_percent": None}
    if full:
        primary.update(inference_throughput_gain_percent=100 * (geomean([r["joint_vs_default"] for r in case_ratios.values()]) - 1),
            versus_cpu_placement_gain_percent=100 * (geomean([r["joint_vs_cpu_placement"] for r in case_ratios.values()]) - 1),
            versus_static_cpu_placement_gain_percent=100 * (geomean([r["joint_vs_static_cpu_placement"] for r in case_ratios.values()]) - 1),
            worst_background_slowdown_default_percent=100 * max(mean(r["default_background_slowdown"] for r in comparisons if r["case_id"] == case) for case in completed_cases),
            worst_background_slowdown_joint_percent=100 * max(mean(r["joint_background_slowdown"] for r in comparisons if r["case_id"] == case) for case in completed_cases))
    overhead_status = "requires_dedicated_matched_controller_on_off_measurements"
    if overhead_summary is not None:
        overhead = json.loads(overhead_summary.read_text())
        if overhead.get("status") == "measured" and not overhead.get("invalid_pairs") and all(overhead.get("platform_pair_counts", {}).get(platform, 0) >= 3
                                                       for platform in ("server_A", "server_B")):
            if full:
                primary["amortized_overhead_percent"] = overhead.get("amortized_median_percent")
            overhead_status = "measured_subset_full_case_cold_path_upper_bound_plus_recorded_discovery"
    result = {"schema_version": "1.0", "status": "complete" if full else "incomplete_no_primary_claim",
        "planned_cases": len(registered), "fully_matched_measured_cases": len(completed_cases),
        "attempt_count": len(attempts), "attempts": attempts, "primary_results": primary,
        "amortized_overhead_status": overhead_status,
        "scope": registry["workload_kind"], "registry_digest": registry["registry_digest"]}
    result["cpu_placement_comparator"] = "adaptive_cpu_with_same_prospective_trial_budget"
    result["worst_slowdown_definition"] = "maximum_over_scenarios_of_mean_repeated_fixed_cohort_completion_time_slowdown"
    output.mkdir(parents=True, exist_ok=True)
    atomic_write_json(output / "summary.json", result)
    if raw_rows:
        with (output / "policy_rows.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(raw_rows[0]))
            writer.writeheader()
            writer.writerows(raw_rows)
    if comparisons:
        with (output / "matched_comparisons.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(comparisons[0]))
            writer.writeheader()
            writer.writerows(comparisons)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--overhead-summary", type=Path)
    args = parser.parse_args()
    result = analyze(args.registry, args.results, args.output, args.overhead_summary)
    print(json.dumps({"status": result["status"], "matched_measured_cases": result["fully_matched_measured_cases"],
                      "primary_results": result["primary_results"]}, indent=2))
