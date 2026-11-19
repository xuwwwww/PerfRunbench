"""Validate the gem5 corpus and estimate paired policy effects."""
import argparse
import configparser
import csv
import json
import math
from pathlib import Path
import random
import re
from statistics import mean, median

from experiment import (
    ARMS, CYCLE_TICKS, EPOCH_NS, FULL_LIMIT, GEM5_COMMIT, MIXED, SERVICE_CYCLES,
    WARM_EPOCHS, choose, expected_masks, scenarios,
)


def load(file):
    return json.loads(file.read_text())


def geometric(values):
    return math.exp(mean(math.log(value) for value in values))


def percentile(values, proportion):
    items = sorted(values)
    index = (len(items) - 1) * proportion
    left, right = math.floor(index), math.ceil(index)
    return items[left] + (items[right] - items[left]) * (index - left)


def interval(draws):
    return [percentile(draws, 0.025), percentile(draws, 0.975)]


def ratio_summary(values):
    rng = random.Random(20261118)
    draws = [geometric(rng.choices(values, k=len(values))) for _ in range(4000)]
    return {"ratio": geometric(values), "paired_case_bootstrap_95": interval(draws)}


def require(condition, context):
    if not condition:
        raise ValueError(context)


def read_arm(root, case, arm):
    path = root / "runs" / case.name / arm
    result = load(path / "result.json")
    execution = load(path / "execution.json")
    require(execution["finished"] and execution["return_code"] == 0, f"Failed arm: {path}")
    require((result["case"], result["arm"]) == (case.name, arm), f"Arm mismatch: {path}")
    require(result["result_origin"] == "gem5_classic_synthetic_timing_requests", f"Invalid origin: {path}")
    require(result["modeled_cost_scale"] == 1 and result["epoch_ticks"] == EPOCH_NS * 1000,
            f"Timing protocol differs: {path}")
    require(result["ticks_per_second"] == 10**12, f"Unexpected gem5 tick frequency: {path}")
    enabled, partition = MIXED.get(arm, (False, False))
    active = [0, 1] if arm in MIXED else [ARMS.index(arm) - len(MIXED)]
    config = configparser.ConfigParser(interpolation=None)
    config.read(path / "config.ini")
    cache = config["system.llc"]
    require(cache["type"] == "NoncoherentCache" and int(cache["size"]) == 65536
            and int(cache["assoc"]) == 8 and cache["partitioning_manager"] == "system.partition_manager",
            f"Cache configuration differs: {path}")
    require(config["system.partition_manager"]["type"] == "PrbPartitionManager"
            and config["system.way_policy"]["type"] == "PrbWayPolicy"
            and config.has_section("system.monitor") == enabled, f"Interface mismatch: {path}")
    stats = (path / "stats.txt").read_text()
    require("simTicks" in stats and "system.llc.demandAccesses" in stats,
            f"Missing gem5 timing or LLC statistics: {path}")
    rows = result["observations"]
    require(len(rows) == WARM_EPOCHS + case.post_epochs, f"Unexpected dwell: {path}")
    reported_ticks = re.findall(r"^simTicks\s+(\d+)", stats, re.MULTILINE)
    require(reported_ticks and int(reported_ticks[-1]) == len(rows) * result["epoch_ticks"],
            f"Gem5 timing statistics differ from the epoch ledger: {path}")
    ways, limit = (4 if partition else 0), FULL_LIMIT
    changed_masks, changed_limits = 0, 0
    epoch_ticks = result["epoch_ticks"]
    probe_sums = [0] * 4
    for index, item in enumerate(rows):
        context = f"{path}, epoch {index}"
        require(item["index"] == index and item["tick_end"] == (index + 1) * epoch_ticks
                and item["phase"] == ("warm" if index < WARM_EPOCHS else "after"), context)
        for role in [0, 1]:
            require((item["responses"][role] > 0 and item["response_latency_ticks"][role] > 0)
                    if role in active else (item["responses"][role] == item["response_latency_ticks"][role] == 0),
                    f"Invalid response cohort in {context}")
        counter_delta = item["telemetry_delta"]
        costs = {}
        if enabled and index:
            require(counter_delta is not None and len(counter_delta) == 4 and min(counter_delta) >= 0, context)
            probe_sums = [total + value for total, value in zip(probe_sums, counter_delta)]
            require(min(sum(counter_delta[:2]), sum(counter_delta[2:])) > 0, f"Unobserved stream: {context}")
            new_limit, new_ways = choose(counter_delta, partition, ways)
            costs = {key: SERVICE_CYCLES[key] for key in ("sample", "decide")}
            if new_limit != limit:
                costs["limit"] = SERVICE_CYCLES["limit"]
                changed_limits += index > WARM_EPOCHS
            if new_ways != ways:
                costs["mask"] = SERVICE_CYCLES["mask"]
                changed_masks += index > WARM_EPOCHS
            ways, limit = new_ways, new_limit
        else:
            require(counter_delta is None, context)
        require(item["masks"] == expected_masks(ways) and item["foreground_ways"] == ways
                and item["background_limit"] == limit and item["modeled_service"] == costs
                and item["control_delay_ticks"] == sum(costs.values()) * CYCLE_TICKS, context)
    if enabled:
        require(all(final >= sampled for final, sampled in zip(result["final_counters"], probe_sums))
                and all(sum(result["final_counters"][i:i+2]) > 0 for i in (0, 2)),
                f"LLC telemetry missing or rolled back: {path}")
        for role in (0, 1):
            for offset, kind in enumerate(("Hits", "Misses")):
                values = re.findall(rf"^system\.llc\.demand{kind}::clients{role}\s+(\d+)",
                                    stats, re.MULTILINE)
                observed = result["final_counters"][2 * role + offset]
                # Gem5 suppresses zero-valued demand subcounters in stats.txt.
                matched = int(values[-1]) == observed if values else observed == 0
                require(matched, f"LLC probe disagrees with gem5 stats: {path}")
    final = result["final_masks"]
    require(final[:2] == expected_masks(ways) and all(final[role+2] > 0 for role in active), str(path))
    post = rows[WARM_EPOCHS:]
    total = [sum(item["responses"][role] for item in post) for role in (0, 1)]
    require(all(sum(item["responses"][role] for item in rows) <= result["total_responses"][role]
                for role in (0, 1)), f"Epoch responses exceed completed requests: {path}")
    denominator = result["ticks_per_second"] / epoch_ticks
    return {
        "rates": [value * denominator / len(post) for value in total],
        "first_rates": [value * denominator for value in post[0]["responses"]],
        "last_rates": [value * denominator for value in post[-1]["responses"]],
        "latency_ns": [sum(item["response_latency_ticks"][role] for item in post) / total[role] / 1000
                       if total[role] else None for role in (0, 1)],
        "changed_masks": changed_masks, "changed_limits": changed_limits,
        "control_fraction": sum(item["control_delay_ticks"] for item in post) / (len(post) * epoch_ticks),
        "max_epoch_control_fraction": max(item["control_delay_ticks"] / epoch_ticks for item in post),
        "control_wall_ns": result["controller_wall_ns"],
        "host_wall_seconds": execution["host_wall_seconds"],
    }


def analyze(root, out):
    protocol = load(root / "protocol.json")
    registry = list(scenarios())
    require(protocol["purpose"] == "heldout" and protocol["gem5_commit"] == GEM5_COMMIT and
            [row["name"] for row in protocol["scenarios"]] == [c.name for c in registry],
            "Wrong corpus or incomplete case registry")
    require(protocol["arms"] == list(ARMS), "Wrong comparison arms")
    completion = load(root / "completion.json")
    require(completion["complete"] and completion["runs"] == 48 * 6, "Incomplete gem5 corpus")
    profiles = {c.name: {arm: read_arm(root, c, arm) for arm in ARMS} for c in registry}
    rows = []
    for case in registry:
        runs = profiles[case.name]
        solo = [runs["solo_foreground"]["rates"][0], runs["solo_background"]["rates"][1]]
        require(min(solo) > 0, f"Inactive matched solo reference: {case.name}")
        for name in MIXED:
            group = runs[name]
            fg, bg = group["rates"]
            rows.append({
                "case": case.name, "transition": case.transition, "arm": name,
                "foreground_responses_per_second": fg, "background_responses_per_second": bg,
                "responses_per_second": fg + bg, "weighted_speedup": fg / solo[0] + bg / solo[1],
                "foreground_slowdown": solo[0] / fg, "background_slowdown": solo[1] / bg,
                "foreground_mean_response_latency_ns": group["latency_ns"][0],
                "background_mean_response_latency_ns": group["latency_ns"][1],
                "first_foreground_rate": group["first_rates"][0], "last_foreground_rate": group["last_rates"][0],
                "control_fraction": group["control_fraction"], "max_epoch_control_fraction": group["max_epoch_control_fraction"],
                "changed_masks": group["changed_masks"], "changed_limits": group["changed_limits"],
                "control_wall_ns": group["control_wall_ns"], "host_wall_seconds": group["host_wall_seconds"],
            })
    indexed = {(r["case"], r["arm"]): r for r in rows}
    comparisons = {}
    for treatment in MIXED:
        for reference in MIXED:
            if treatment == reference or reference == "joint":
                continue
            comparisons[treatment + "_vs_" + reference] = {
                field: ratio_summary([indexed[c.name,treatment][field] / indexed[c.name,reference][field] for c in registry])
                for field in ("foreground_responses_per_second", "responses_per_second", "weighted_speedup",
                              "first_foreground_rate", "last_foreground_rate")
            }
    interactions = {
        field: ratio_summary([
            indexed[c.name,"joint"][field] * indexed[c.name,"shared"][field]
            / (indexed[c.name,"telemetry"][field] * indexed[c.name,"fixed_ways"][field])
            for c in registry
        ]) for field in ("foreground_responses_per_second", "responses_per_second", "weighted_speedup")
    }
    def p95(cases, policy):
        return percentile([indexed[c.name,policy][role + "_slowdown"] for c in cases for role in ("foreground","background")], .95)

    rng = random.Random(20261118)
    p95_ratio_draws = []
    for _ in range(4000):
        sample = rng.choices(registry, k=len(registry))
        p95_ratio_draws.append(p95(sample, "joint") / p95(sample, "shared"))
    joint = [r for r in rows if r["arm"] == "joint"]
    result = {
        "status": "complete", "heldout_transition_scenarios": len(registry), "gem5_executions": completion["runs"],
        "comparisons": comparisons, "telemetry_times_ways_interaction": interactions,
        "p95_slowdown_relative_to_solo": {name:p95(registry, name) for name in MIXED},
        "p95_joint_to_shared_ratio_bootstrap_95": interval(p95_ratio_draws),
        "joint_control_fraction": {
            "median": median(r["control_fraction"] for r in joint),
            "p95": percentile([r["control_fraction"] for r in joint], .95),
            "max_epoch": max(r["max_epoch_control_fraction"] for r in joint),
            "modeled_cycles": SERVICE_CYCLES,
            "controller_host_wall_fraction_median": median(
                r["control_wall_ns"] / 1e9 / r["host_wall_seconds"] for r in joint),
        },
        "transition_adaptation": {
            "scenarios_with_joint_way_update_after_transition_observation": sum(r["changed_masks"] > 0 for r in joint),
            "scenarios_with_joint_limit_update_after_transition_observation": sum(r["changed_limits"] > 0 for r in joint),
            "by_transition": {
                name: ratio_summary([indexed[c.name,"joint"]["foreground_responses_per_second"] /
                                     indexed[c.name,"shared"]["foreground_responses_per_second"]
                                     for c in registry if c.transition == name])
                for name in sorted({c.transition for c in registry})
            },
        },
        "scope": "Synthetic memory clients in gem5 classic timing model. Slowdown equals matched solo rate divided by mixed rate.",
    }
    out.mkdir(parents=True, exist_ok=True)
    with (out / "scenario_rows.csv").open("w", newline="") as out_csv:
        writer = csv.DictWriter(out_csv, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (out / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    data = analyze(args.root, args.out)
    print(json.dumps({key: value for key, value in data.items() if key != "comparisons"}, indent=2))
