"""Replay controller decisions and compare all registered capacity-probe arms."""
import argparse
from collections import Counter
import configparser
import csv
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import random
import re
from statistics import mean, median
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from analyze import geometric, interval, percentile, ratio_summary, require
from experiment import GEM5_COMMIT
from run import digest
sys.path.insert(0, str(HERE))
from policy import (
    ADAPTIVE, ARMS, PROBES, PROBE_INTERVAL, SAMPLE_NS, SERVICE_CYCLES,
    WARM_WINDOWS, WINDOW_NS, accept, candidate, expected_masks, rescued_roles,
    scenarios, smoke_scenarios,
)


def load(path):
    return json.loads(path.read_text())


def audit(root, case, arm):
    path = root / "runs" / case.name / arm
    data, execution = load(path / "result.json"), load(path / "execution.json")
    require(execution["complete"] and execution["return_code"] == 0, str(path))
    require(data["case"] == case.name and data["arm"] == arm
            and data["origin"] == "gem5_capacity_probes_synthetic", str(path))
    active = (0, 1) if not arm.startswith("solo_") else (ARMS.index(arm) - 6,)
    config = configparser.ConfigParser(interpolation=None)
    config.read(path / "config.ini")
    require(config["system.llc"]["type"] == "NoncoherentCache"
            and int(config["system.llc"]["size"]) == 65536
            and int(config["system.llc"]["assoc"]) == 8, str(path))
    require(config.has_section("system.monitor") == (arm in ADAPTIVE), str(path))
    require(config["system.partition_manager"]["type"] == "PrbPartitionManager"
            and config["system.way_policy"]["type"] == "PrbWayPolicy", str(path))
    stats = (path / "stats.txt").read_text()
    ticks = re.findall(r"^simTicks\s+(\d+)", stats, re.MULTILINE)
    rows = data["observations"]
    require(len(rows) == WARM_WINDOWS + case.post_epochs and data["window_ns"] == WINDOW_NS
            and int(ticks[-1]) == len(rows) * WINDOW_NS * 1000, str(path))
    if arm in ADAPTIVE:
        observed = data["final_counters"]
        for role in (0, 1):
            for offset, name in enumerate(("Hits", "Misses")):
                values = re.findall(rf"^system\.llc\.demand{name}::clients{role}\s+(\d+)", stats, re.MULTILINE)
                require(int(values[-1]) == observed[2*role+offset] if values else observed[2*role+offset] == 0,
                        "Telemetry differs from native cache stats: " + str(path))
    mask = 0 if arm in ("shared", "solo_foreground", "solo_background") else 4
    accepted, rejected, rescues, probe_ticks, capacity_probe_actions = 0, 0, 0, 0, 0
    action_index = 0
    post_actions = []
    for index, row in enumerate(rows):
        begin, end = index * WINDOW_NS * 1000, (index+1) * WINDOW_NS * 1000
        require(row["index"] == index and row["start"] == begin and row["end"] == end
                and row["phase"] == ("warm" if index < WARM_WINDOWS else "after"), str(path))
        require(all(row["responses"][role] > 0 if role in active else row["responses"][role] == 0
                    for role in (0, 1)), "Response cohort mismatch: " + str(path))
        saved = mask
        actions = []
        while action_index < len(data["actions"]) and data["actions"][action_index]["tick"] <= end:
            action = data["actions"][action_index]
            require(begin <= action["tick"] <= end and action["previous"] == mask, str(path))
            require(action["readback"] == expected_masks(action["ways"]), str(path))
            mask = action["ways"]
            actions.append(action)
            action_index += 1
        expected = arm in ADAPTIVE and index % PROBE_INTERVAL == 1
        decision = row["decision"]
        require(bool(decision) == expected, "Controller schedule differs: " + str(path))
        if decision:
            baseline, probe, trial = (decision[key] for key in ("restricted", "probe", "trial"))
            require(baseline["ways"] == saved and probe["ways"] == (0 if arm in PROBES else saved)
                    and trial["ways"] == decision["proposed"], str(path))
            previous_end = begin
            for item in (baseline, probe, trial):
                require(item["start"] >= previous_end and item["end"]-item["start"] == SAMPLE_NS*1000
                        and item["end"] <= end and min(item["counters"]) >= 0
                        and len(item["counters"]) == 4 and min(item["responses"]) > 0, str(path))
                previous_end = item["end"]
            visible = probe["counters"] if arm in ("full", "no_safeguard") else None
            proposed = candidate(baseline["counters"], saved, visible)
            keep = arm == "no_safeguard" or accept(baseline["responses"], trial["responses"])
            require(decision["proposed"] == proposed and decision["kept"] == keep
                    and decision["saved"] == saved and row["ways"] == (proposed if keep else saved), str(path))
            require(decision["rescued_roles"] == (rescued_roles(baseline["counters"], visible) if visible else []), str(path))
            # Six sample reads and two controller decisions are charged in every
            # trial, together with all actual runtime mask writes.
            expected_service = 500 * (6 * SERVICE_CYCLES["sample"] + 2 * SERVICE_CYCLES["decide"]
                                      + len(actions) * SERVICE_CYCLES["mask"])
            require(row["service_ticks"] == expected_service, "Uncharged service: " + str(path))
            capacity_probe_actions += sum(a["reason"] == "capacity_probe" for a in actions)
            if arm not in PROBES:
                require(not any(a["reason"] in ("capacity_probe", "restore_probe") for a in actions), str(path))
            if index >= WARM_WINDOWS:
                accepted += keep and proposed != saved
                rejected += not keep and proposed != saved
                rescues += bool(decision["rescued_roles"])
                if arm in PROBES:
                    probe_ticks += (18_000 * 1000)
        else:
            require(row["service_ticks"] == 0 and not actions, str(path))
        require(row["ways"] == mask, str(path))
        if index >= WARM_WINDOWS:
            post_actions.extend(actions)
    require(action_index == len(data["actions"]) and data["final_masks"][:2] == expected_masks(mask)
            and all(data["final_masks"][role+2] > 0 for role in active), str(path))
    post = rows[WARM_WINDOWS:]
    duration = case.post_epochs * WINDOW_NS / 1e9
    rates = [sum(row["responses"][role] for row in post) / duration for role in (0, 1)]
    return {
        "rates": rates, "accepted_changes": int(accepted), "rejected_changes": int(rejected),
        "reuse_rescues": rescues, "probe_actions": capacity_probe_actions,
        "control_fraction": sum(row["service_ticks"] for row in post) / (case.post_epochs*WINDOW_NS*1000),
        "probe_fraction": probe_ticks / (case.post_epochs*WINDOW_NS*1000),
        "controller_host_fraction": data["controller_host_ns"]/1e9/execution["host_wall_seconds"],
    }


def evaluate(root, output, smoke=False):
    protocol = load(root / "protocol.json")
    registry = smoke_scenarios() if smoke else list(scenarios())
    require(protocol["gem5_commit"] == GEM5_COMMIT and protocol["arms"] == list(ARMS)
            and protocol["scenarios"] == [asdict(c) for c in registry]
            and protocol["purpose"] == ("smoke" if smoke else "heldout"), "Wrong registry")
    for name, sha in protocol["sources"].items():
        require(digest(root / "measured_source" / name) == sha, "Measured source changed: " + name)
        require(digest(HERE.parent / name) == sha, "Evaluator sources differ from measured source: " + name)
    complete = load(root / "complete.json")
    require(complete["complete"] and complete["executions"] == len(registry)*len(ARMS), "Incomplete campaign")
    records = []
    for case in registry:
        runs = {arm: audit(root, case, arm) for arm in ARMS}
        isolated = [runs["solo_foreground"]["rates"][0], runs["solo_background"]["rates"][1]]
        require(min(isolated) > 0, case.name)
        for arm in ARMS[:6]:
            rate = runs[arm]["rates"]
            records.append({
                "case": case.name, "transition": case.transition, "arm": arm,
                "foreground_rate": rate[0], "background_rate": rate[1],
                "total_rate": sum(rate), "normalized_total_rate": sum(v/b for v,b in zip(rate,isolated)),
                "foreground_slowdown": isolated[0]/rate[0]-1, "background_slowdown": isolated[1]/rate[1]-1,
                **{k:v for k,v in runs[arm].items() if k!="rates"},
            })
    output.mkdir(parents=True, exist_ok=True)
    with (output / "case_rows.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, list(records[0]))
        writer.writeheader()
        writer.writerows(records)
    indexed = {(r["case"], r["arm"]):r for r in records}
    if smoke:
        result = {"status": "qualified", "runs": complete["executions"],
                  "verified": "Readback, original native counters, trial decision replay, rollback, full time and source identities"}
    else:
        comparisons = {}
        for reference in ("fixed", "shared", "no_probe", "probe_blind", "no_safeguard"):
            comparisons["full_vs_"+reference] = {
                field:ratio_summary([indexed[c.name,"full"][field]/indexed[c.name,reference][field] for c in registry])
                for field in ("foreground_rate", "background_rate", "total_rate", "normalized_total_rate")
            }
        worst = {}
        p95 = {}
        for arm in ARMS[:6]:
            pool = [(indexed[c.name,arm][role+"_slowdown"], c.name, role)
                    for c in registry for role in ("foreground","background")]
            value, case_name, role = max(pool)
            worst[arm] = {"fraction":value,"case":case_name,"role":role}
            p95[arm] = percentile([v[0] for v in pool],.95)
        raw_pairs=[indexed[c.name,"full"]["total_rate"]/indexed[c.name,"fixed"]["total_rate"] for c in registry]
        result = {
            "status":"complete", "scenarios":len(registry),"executions":complete["executions"],
            "comparisons":comparisons,"worst_slowdown":worst,"p95_slowdown_fraction":p95,
            "full_vs_fixed_scenarios":{"faster":sum(v>1 for v in raw_pairs),
                                      "slower":sum(v<1 for v in raw_pairs),"tied":sum(v==1 for v in raw_pairs)},
            "policy_actions":{arm: {
                key:sum(indexed[c.name,arm][key] for c in registry)
                for key in ("accepted_changes","rejected_changes","reuse_rescues","probe_actions")}
                for arm in ARMS[:6]},
            "control_cost_full":{"median_fraction":median(indexed[c.name,"full"]["control_fraction"] for c in registry),
                                 "max_fraction":max(indexed[c.name,"full"]["control_fraction"] for c in registry),
                                 "probe_fraction":sorted(set(indexed[c.name,"full"]["probe_fraction"] for c in registry)),
                                 "median_controller_host_fraction":median(indexed[c.name,"full"]["controller_host_fraction"] for c in registry)},
            "limits":["Finite deterministic synthetic traffic grid on one gem5 cache and memory model",
                      "Bootstrap resamples scenario ratios and describes this grid",
                      "Live lines filled during a probe persist after mask restoration",
                      "Throughput safeguard uses short sequential online windows and gives no global slowdown guarantee",
                      "Modeled service cycles and observed host call time have different denominators"],
        }
    (output / "summary.json").write_text(json.dumps(result,indent=2)+"\n")
    print(json.dumps(result,indent=2))
    return result


if __name__ == "__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    parser.add_argument("--smoke",action="store_true")
    args=parser.parse_args()
    evaluate(args.root,args.out,args.smoke)
