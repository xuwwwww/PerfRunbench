"""Analyze measured monitoring pairs and mechanism controls without imputations."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
from statistics import mean, median

from perfrunbench.recommendation.schemas import atomic_write_json


def estimate(values: list[float], blocks: list[int] | None = None) -> dict | None:
    if not values:return None
    rng=random.Random(20261118)
    if blocks is None:
        samples=sorted(mean(rng.choices(values,k=len(values))) for _ in range(4000))
    else:
        groups={block:[v for v,b in zip(values,blocks) if b==block] for block in set(blocks)}
        names=sorted(groups)
        samples=sorted(mean(v for b in rng.choices(names,k=len(names)) for v in groups[b]) for _ in range(4000))
    return {"pairs":len(values),"mean":mean(values),"median":median(values),
            "descriptive_paired_bootstrap_95":[samples[100],samples[3899]],
            "resampling_unit":"block" if blocks is not None else "paired_block_contrast"}


def analyze(root: Path, output: Path) -> dict:
    output.mkdir(parents=True,exist_ok=True)
    ledger=json.loads((root/"ledger.json").read_text())
    overhead=[r for r in ledger if r["kind"]=="overhead"]
    diagnostic=[r for r in ledger if r["kind"]=="diagnostic"]
    results={"scope":"Single C7g, one Qwen model, fifteen overhead pairs/mode and three diagnostic blocks",
             "overhead":{},"diagnostics":[],"contrasts":[],"invalid":[],"signal_issues":[]}
    keys=set()
    for r in ledger:
        key=(r["kind"],r["block"],tuple(r.get("shape",[])),r["mode"],r["threads"],r["background"])
        if key in keys:raise ValueError("Duplicate followup row")
        keys.add(key)
        if r["status"]!="ok":results["invalid"].append({k:r.get(k) for k in ("kind","block","mode","shape","threads","background","status")})
        if r.get('mode') in ('trace','combined') and r.get('trace',{}).get('status')!='ok':
            results['signal_issues'].append({'kind':r['kind'],'block':r['block'],'mode':r['mode'],
                'reason':'trace_quality','status':r.get('trace',{}).get('status')})
        if r.get('mode') in ('counters','combined'):
            missing=[event for event in ('cycles:u','instructions:u','cache-misses:u','r17:u','r4005:u')
                     if r.get('counters',{}).get(event,{}).get('status')!='ok']
            if missing:results['signal_issues'].append({'kind':r['kind'],'block':r['block'],'mode':r['mode'],'missing_events':missing})
    for mode in ("off","counters","trace","combined"):
        full=[];kernel=[];additional=[];full_blocks=[];extra_blocks=[]
        for row in overhead:
            if row["mode"]!=mode or row["status"]!="ok":continue
            base=next((r for r in overhead if r["mode"]=="bare" and r["block"]==row["block"] and r["shape"]==row["shape"] and r["status"]=="ok"),None)
            off=next((r for r in overhead if r["mode"]=="off" and r["block"]==row["block"] and r["shape"]==row["shape"] and r["status"]=="ok"),None)
            if base:
                full.append(100*(row["full_call_seconds"]/base["full_call_seconds"]-1))
                kernel.append(100*(row["useful"]["kernel_seconds"]/base["useful"]["kernel_seconds"]-1))
                full_blocks.append(row["block"])
            if off:
                additional.append(100*(row["full_call_seconds"]/off["full_call_seconds"]-1));extra_blocks.append(row["block"])
        results["overhead"][mode]={"full_call_vs_bare_percent":estimate(full,full_blocks),"kernel_vs_bare_percent":estimate(kernel,full_blocks),
                                    "full_call_vs_framework_off_percent":estimate(additional,extra_blocks)}
    def counter(row,event):
        item=row.get("counters",{}).get(event,{})
        return item.get("value") if item.get("status")=="ok" else None
    for row in diagnostic:
        if row["status"]!="ok":continue
        trace=row["trace"]
        queue=cpu=sleep=None
        if trace["status"]=="ok":
            q,c,s=(trace[k] for k in ("runqueue_delay_seconds","observed_cpu_seconds","futex_sleep_seconds"))
            total=q+c+s
            if total>0:
                queue=q/(q+c) if q+c>0 else None
                cpu,sleep=c/total,s/total
        instructions,cycles,l2,mem=(counter(row,event) for event in ("instructions:u","cycles:u","r17:u","r4005:u"))
        results["diagnostics"].append({"background":row["background"],"threads":row["threads"],"block":row["block"],
            "queue_fraction":queue,"cpu_fraction":cpu,"futex_sleep_fraction":sleep,
            "l2_refills_per_ki":l2/instructions*1000 if l2 is not None and instructions else None,
            "memory_stall_cycles_fraction":mem/cycles if mem is not None and cycles else None,
            "kernel_seconds":row["useful"]["kernel_seconds"],"trace_status":trace["status"]})
    for threads in (8,16):
        for left,right in (("same_compute","other_compute"),("other_cache","other_compute"),("other_stream","other_compute")):
            for feature in ("queue_fraction","futex_sleep_fraction","l2_refills_per_ki","memory_stall_cycles_fraction","kernel_seconds"):
                deltas=[]
                for block in range(3):
                    a=next((r[feature] for r in results["diagnostics"] if r["threads"]==threads and r["background"]==left and r["block"]==block),None)
                    b=next((r[feature] for r in results["diagnostics"] if r["threads"]==threads and r["background"]==right and r["block"]==block),None)
                    if a is not None and b is not None:deltas.append(a-b)
                results["contrasts"].append({"threads":threads,"contrast":left+" minus "+right,"feature":feature,"estimate":estimate(deltas)})
    timing_complete=len(overhead)==75 and len(diagnostic)==30 and not results["invalid"]
    results["status"]=("complete_timing_with_signal_limits" if results['signal_issues'] else "complete") if timing_complete else "incomplete_or_invalid_observations"
    results["limits"]=["Intervals describe a finite paired sequence on one host",
        "Diagnostic queue fraction uses CPU plus runnable-wait intervals. Futex-sleep fraction uses CPU plus wait plus observed futex-sleep intervals.",
        "PMU whole-call intervals and benchmark kernel intervals differ",
        "Generic misses are not shared-LLC misses; memory stalls are not exclusive DRAM attribution",
        "No cache allocation or CPU-service-matched causal rescue is established"]
    atomic_write_json(output/"summary.json",results)
    return results


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument('--root',type=Path,required=True);parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();print(json.dumps(analyze(args.root,args.output),indent=2))
