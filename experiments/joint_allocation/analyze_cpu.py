"""Matched analysis of the CPU-only campaign. Never fills absent results."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import random
from statistics import mean, median

from perfrunbench.recommendation.schemas import atomic_write_json, stable_digest
from experiments.joint_allocation.cpu_campaign import cells, choose, PROFILES, MODEL_SHA, SERVER_SHA


def gm(values: list[float]) -> float:
    return math.exp(mean(math.log(v) for v in values))


def interval(values: list[float]) -> list[float]:
    rng=random.Random(20261118)
    draws=sorted(gm(rng.choices(values,k=len(values))) for _ in range(4000))
    return [draws[100],draws[3899]]


def hierarchical_interval(groups: list[list[float]]) -> list[float]:
    rng=random.Random(20261118)
    draws=[]
    for _ in range(4000):
        selected=rng.choices(groups,k=len(groups))
        draws.append(gm([v for group in selected for v in rng.choices(group,k=len(group))]))
    draws.sort()
    return [draws[100],draws[3899]]


def analyze(root: Path, output: Path) -> dict:
    output.mkdir(parents=True,exist_ok=True)
    files=list((root/"heldout").glob("block*/*/cell.json"))
    matched=[]
    seen=set()
    rows=[]
    registered={case["id"]:case for case in cells("heldout")}
    for file in files:
        data=json.loads(file.read_text())
        if data.get("result_origin")!="real_Arm_LLM_public_synthetic_inputs" or data.get("phase")!="cpu_only_not_CAT":
            raise ValueError("Fixture or unrelated origin cannot enter CPU primary analysis")
        if data["case"]!=registered.get(data["case"]["id"]) or data["block"] not in range(3):
            raise ValueError("Unregistered CPU case or block")
        key=(data["case"]["id"],data["block"])
        if key in seen:raise ValueError("Duplicate completed cell")
        seen.add(key)
        if data["status"]!="completed":continue
        scoring=[r for r in data["rows"] if r["role"]=="scoring"]
        scored={r["threads"]:r for r in scoring}
        if len(scoring)!=len(scored):raise ValueError("Duplicate scoring profile")
        if set(scored)!=set(PROFILES):continue
        if not all(r["window"]["correct"] and r["window"]["measurement_valid"] for r in scored.values()):continue
        reference=8 if data["case"]["placement"]=="guard" else 16
        chosen=data["decision"]["threads"]
        probes=[r for r in data["rows"] if r["role"]=="decision_probe"]
        if len(probes)!=1:raise ValueError("Exactly one independent decision probe required")
        probe=probes[0]
        rates={n:r["window"]["output_tokens"]/r["window"]["duration_seconds"] for n,r in scored.items()}
        slow={n:mean(r["window"]["background_job_seconds"])/r["window"]["isolated_background_seconds"]-1 for n,r in scored.items()}
        matched.append({"case":data["case"],"block":data["block"],"selected":chosen,"rates":rates,
                        "slowdown":slow,"probe_seconds":probe["full_call_seconds"],
                        "decision_seconds":data["decision"]["decision_seconds"],"selected_window":scored[chosen]["window"],
                        "selected_full_call_seconds":scored[chosen]["full_call_seconds"],
                        "probe_queue":probe["scheduler"]["queue_fraction"]})
        rows.append({"case_id":data["case"]["id"],"block":data["block"],"placement":data["case"]["placement"],
            "family":data["case"]["family"],"workers":data["case"]["workers"],"input_tokens":data["case"]["input"],
            "output_tokens_per_request":data["case"]["output"],"selected_threads":chosen,
            "selector_vs_capacity":rates[chosen]/rates[reference],"selector_vs_fixed16":rates[chosen]/rates[16],
            "observed_best_regret_fraction":1-rates[chosen]/max(rates.values()),
            "selected_background_slowdown":slow[chosen],"probe_full_seconds":probe["full_call_seconds"],
            **{f"threads{n}_tokens_per_second":rates[n] for n in PROFILES}})
    complete=len(matched)==36*3 and len(seen)==36*3
    result={"scope":"36 resource/input configurations of one public model on one C7g host",
        "status":"complete" if complete else "incomplete_no_primary_claim","matched_cells":len(matched),
        "planned_cells":108,"planned_scenarios":36,"primary":None}
    if complete:
        protocol=json.loads((root/"protocol.json").read_text())
        if protocol.get("digest")!=stable_digest({k:v for k,v in protocol.items() if k!="digest"}):
            raise ValueError("Frozen CPU protocol digest mismatch")
        if protocol["model_sha256"]!=MODEL_SHA or protocol["server_sha256"]!=SERVER_SHA:
            raise ValueError("Unexpected model/runtime")
        model=json.loads((root/"selector-frozen.json").read_text())
        if model["protocol_digest"]!=protocol["digest"] or not model["frozen_before_heldout"]:
            raise ValueError("Selector must match the frozen protocol")
        if any(choose(row["case"],row["probe_queue"],model["examples"])["threads"]!=row["selected"] for row in matched):
            raise ValueError("Saved decisions do not replay from the frozen selector")
        # Pick a global fixed profile from training only.
        static=max(PROFILES,key=lambda n:gm([r["normalized_rates"][str(n)] for r in model["examples"]]))
        scenario_ratios=[]
        for case in cells("heldout"):
            subset=[r for r in matched if r["case"]["id"]==case["id"]]
            reference=8 if case["placement"]=="guard" else 16
            scenario_ratios.append({"case_id":case["id"],"vs_capacity":gm([r["rates"][r["selected"]]/r["rates"][reference] for r in subset]),
                "vs_static":gm([r["rates"][r["selected"]]/r["rates"][static] for r in subset]),
                "vs_fixed16":gm([r["rates"][r["selected"]]/r["rates"][16] for r in subset])})
        primary={"static_profile_threads_from_training":static,"summed_training_cell_seconds":model["training_total_seconds"]}
        for key in ("vs_capacity","vs_static","vs_fixed16"):
            values=[r[key] for r in scenario_ratios]
            denominator=lambda row: (8 if row["case"]["placement"]=="guard" else 16) if key=="vs_capacity" else static if key=="vs_static" else 16
            groups=[[r["rates"][r["selected"]]/r["rates"][denominator(r)] for r in matched if r["case"]["id"]==case["id"]]
                    for case in cells("heldout")]
            primary[key]={"geometric_speedup":gm(values),"descriptive_scenario_bootstrap_95":interval(values),
                "descriptive_hierarchical_scenario_repeat_bootstrap_95":hierarchical_interval(groups)}
        scenario_ablation=[]
        changed=0
        for case in cells("heldout"):
            subset=[r for r in matched if r["case"]["id"]==case["id"]]
            no_queue=choose(case,None,model["examples"])["threads"]
            changed+=sum(r["selected"]!=no_queue for r in subset)
            scenario_ablation.append([r["rates"][r["selected"]]/r["rates"][no_queue] for r in subset])
        primary["queue_probe_ablation"]={
            "changed_decisions":changed,"total_decisions":len(matched),
            "geometric_gross_rate_ratio":gm([v for group in scenario_ablation for v in group]),
            "descriptive_hierarchical_scenario_repeat_bootstrap_95":hierarchical_interval(scenario_ablation),
            "scope":"Post hoc replay without the queue feature, using the same frozen examples and measured scoring runs. Excludes probe cost."}
        primary["selector_vs_capacity_scenarios"]={
            "faster":sum(r["vs_capacity"]>1 for r in scenario_ratios),
            "slower":sum(r["vs_capacity"]<1 for r in scenario_ratios),
            "tied":sum(r["vs_capacity"]==1 for r in scenario_ratios)}
        primary["selected_thread_counts"]={str(n):sum(r["selected"]==n for r in matched) for n in PROFILES}
        primary["median_observed_best_regret_fraction"]=median(r["observed_best_regret_fraction"] for r in rows)
        primary["worst_background_slowdown"]={}
        for name in ("capacity_rule","selector"):
            scenario_slowdowns=[]
            for case in cells("heldout"):
                context=[r for r in matched if r["case"]["id"]==case["id"]]
                reference=8 if case["placement"]=="guard" else 16
                job_time_ratios=[1+r["slowdown"][r["selected"] if name=="selector" else reference] for r in context]
                scenario_slowdowns.append((gm(job_time_ratios)-1,case["id"]))
            worst,case_id=max(scenario_slowdowns)
            primary["worst_background_slowdown"][name]={"fraction":worst,"case_id":case_id}
        interactions=[];interaction_groups=[]
        fixed_interactions={n:[] for n in (4,8)}
        for family in ("register_compute","llc_capacity","memory_stream"):
            for workers in (4,16):
                for p,n in ((64,16),(512,16),(128,64)):
                    ratios=[];fixed_ratios={n:[] for n in (4,8)}
                    for block in range(3):
                        pair={r["case"]["placement"]:r for r in matched if r["case"]["family"]==family and
                            r["case"]["workers"]==workers and r["case"]["input"]==p and r["case"]["output"]==n and r["block"]==block}
                        s,g=pair["shared"],pair["guard"]
                        ratios.append((g["rates"][g["selected"]]/g["rates"][16])/(s["rates"][s["selected"]]/s["rates"][16]))
                        for threads in (4,8):
                            fixed_ratios[threads].append((g['rates'][threads]/g['rates'][16])/(s['rates'][threads]/s['rates'][16]))
                    interactions.append(gm(ratios))
                    interaction_groups.append(ratios)
                    for threads in (4,8):fixed_interactions[threads].append(fixed_ratios[threads])
        primary["guard_tuning_multiplicative_interaction"]={"ratio":gm(interactions),
            "descriptive_scenario_bootstrap_95":interval(interactions),"definition":"(tuned_guard/threads16_guard)/(tuned_shared/threads16_shared)"}
        primary["guard_tuning_multiplicative_interaction"]["descriptive_hierarchical_scenario_repeat_bootstrap_95"]=hierarchical_interval(interaction_groups)
        primary['fixed_profile_guard_interactions']={str(threads):{
            'ratio':gm([value for group in groups for value in group]),
            'descriptive_hierarchical_scenario_repeat_bootstrap_95':hierarchical_interval(groups),
            'definition':f'(guard_threads{threads}/guard_threads16)/(shared_threads{threads}/shared_threads16)'}
            for threads,groups in fixed_interactions.items()}
        costs=[]
        for horizon in (1,10,100,1000):
            ratios=[]
            for r in matched:
                w=r["selected_window"]
                apply_cost=max(0,r["selected_full_call_seconds"]-w["duration_seconds"])
                cold=r["probe_seconds"]+r["decision_seconds"]+model["training_total_seconds"]/36+apply_cost
                modeled_rate=w["output_tokens"]/(w["duration_seconds"]+cold/horizon)
                reference=8 if r["case"]["placement"]=="guard" else 16
                ratios.append(modeled_rate/r["rates"][reference])
            costs.append({"declared_future_windows":horizon,"modeled_geometric_speedup_vs_capacity":gm(ratios)})
        primary["modeled_cold_cost_reuse"]=costs
        primary["cost_scope"]="Measured default probe, decision and selected-profile excess full-call cost over useful time (startup, warmup, readback, output and cleanup), plus summed training-cell wall time shared equally over 36 contexts. Excludes global provisioning, initial capability/quality/pilot work, compilation and initial protocol setup. Scoring server startup/cleanup is excluded from gross steady useful rate but charged once in the modeled cold path. Horizons are modeled, not executed future reuse. This is a scoped partial-cost estimate, not all-inclusive deployment overhead."
        result["primary"]=primary
    if rows:
        with (output/"heldout_rows.csv").open("w",newline="") as handle:
            writer=csv.DictWriter(handle,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    atomic_write_json(output/"summary.json",result)
    return result


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--root",type=Path,required=True);parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args();print(json.dumps(analyze(args.root,args.output),indent=2))
