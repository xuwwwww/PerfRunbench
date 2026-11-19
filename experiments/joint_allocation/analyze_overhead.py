"""Measured fixed-allocation monitoring overhead and observed-horizon amortization."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import median

from perfrunbench.recommendation.schemas import atomic_write_json, stable_digest


def analyze(results: Path, output: Path) -> dict:
    pairs = []
    missing = []
    seen = set()
    for path in results.rglob("case.json"):
        case = json.loads(path.read_text())
        if case.get("experiment_phase") != "overhead" or case.get("status") != "completed":
            continue
        if case.get("result_origin") != "real_linux_hardware":
            raise ValueError("Overhead analysis requires real hardware evidence")
        key = (case["case_id"], case["block"])
        if key in seen:
            raise ValueError("Duplicate completed overhead pair")
        seen.add(key)
        off = json.loads((path.parent / "controller_off/steady.json").read_text())
        on = json.loads((path.parent / "controller_on/steady.json").read_text())
        if off["selected"] != on["selected"] or off["requests"] != on["requests"]:
            raise ValueError("Matched overhead controls require identical allocation and request count")
        if any(not math.isfinite(row["full_call_seconds"]) or row["full_call_seconds"] <= 0 for row in (off, on)):
            raise ValueError("Finite positive full-call timing required")
        if any(row["requests"] != row["registered_requests"] or row["requests"] != row["window"]["request_count"] for row in (off, on)):
            raise ValueError("Actual overhead requests differ from the registered horizon")
        if not all(row["window"]["correct"] and row["window"]["measurement_valid"] for row in (off, on)):
            missing.append({"case_id": case["case_id"], "reason": "quality_or_measurement_failure"})
            continue
        pure = 100 * (on["full_call_seconds"] / off["full_call_seconds"] - 1)
        source = on.get("discovery_cost_source")
        preparation = None
        if source:
            evidence = on.get("discovery_cost_evidence")
            if not evidence or evidence != off.get("discovery_cost_evidence"):
                raise ValueError("Both controls require the same preserved discovery-cost evidence")
            record = evidence["record"]
            if stable_digest(record) != evidence["record_digest"]:
                raise ValueError("Discovery evidence payload digest mismatch")
            source_case = evidence["case_identity"]
            if source_case.get("result_origin") != "real_linux_hardware" or source_case.get("status") != "completed":
                raise ValueError("Discovery cost must come from a completed real-hardware case")
            if any(source_case.get(key) != case.get(key) for key in ("platform_id", "model_sha256", "server_sha256")):
                raise ValueError("Discovery cost belongs to a different platform/model/runtime")
            if record.get("status") != "validated" or record.get("selected") != on["selected"]:
                raise ValueError("Discovery-cost source does not validate this allocation")
            preparation = record.get("pre_validation_seconds")
            if preparation is not None and (not isinstance(preparation, (float, int)) or not math.isfinite(preparation) or preparation < 0):
                raise ValueError("Invalid recorded discovery cost")
        scoped_amortized = 100 * ((preparation + on["full_call_seconds"]) / off["full_call_seconds"] - 1) if preparation is not None else None
        common_case_path = max(0.0, case["total_seconds"] - off["full_call_seconds"] - on["full_call_seconds"])
        # Charge remaining wall time, including shared preparation and restoration,
        # as a conservative cold-path bound instead of silently omitting it.
        amortized = 100 * ((common_case_path + preparation + on["full_call_seconds"]) / off["full_call_seconds"] - 1) if preparation is not None else None
        pairs.append({"case_id": case["case_id"], "block": case["block"], "platform_id": case["platform_id"],
            "actual_requests_per_mode": on["requests"], "monitoring_percent": pure,
            "discovery_cost_seconds": preparation, "amortized_overhead_percent": amortized,
            "scoped_amortized_overhead_percent": scoped_amortized, "common_case_path_upper_seconds": common_case_path,
            "discovery_cost_source": source, "source": str(path)})
    measured_amortized = [row["amortized_overhead_percent"] for row in pairs if row["amortized_overhead_percent"] is not None]
    result = {"schema_version": "1.0", "status": "measured" if pairs else "unavailable_no_matched_measurements",
        "matched_pairs": len(pairs), "pairs": pairs, "invalid_pairs": missing,
        "monitoring_median_percent": median(row["monitoring_percent"] for row in pairs) if pairs else None,
        "amortized_median_percent": median(measured_amortized) if measured_amortized else None,
        "amortization_scope": "Full-case non-serving path plus recorded discovery and actual controller-on serving versus same-allocation controller-off serving",
        "limitation": "Conservatively includes common startup/warmup/cleanup. Frozen serving does not test repeated load-drift reactions"}
    result["platform_pair_counts"] = {platform: sum(row["platform_id"] == platform for row in pairs)
                                      for platform in {row["platform_id"] for row in pairs}}
    atomic_write_json(output, result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(analyze(args.results, args.output), indent=2))
