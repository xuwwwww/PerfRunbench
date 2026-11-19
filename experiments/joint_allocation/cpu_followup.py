"""Real Arm LLM monitoring cost and diagnostic interference controls."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import random
import signal
import shutil
import subprocess
import time
from typing import Iterator

from perfrunbench.contention.collector import collect, host_identity
from perfrunbench.contention.signals import parse_stat
from perfrunbench.recommendation.schemas import atomic_write_json, file_sha256
from perfrunbench.resource.workload_runner import _open_process, _terminate_process_tree

GUIDE="https://documentation-service.arm.com/static/66ace927882fec713ef4819f"


@contextmanager
def background(root: Path, output: Path, condition: str) -> Iterator[dict]:
    owned=[]
    handles=[]
    mask=list(range(8,16)) if condition=="same_compute" else list(range(8))
    family={"same_compute":"register_compute","other_compute":"register_compute",
            "other_cache":"llc_capacity","other_stream":"memory_stream"}.get(condition)
    try:
        if family:
            for i in range(8):
                handle=(output/f"job-{i}.jsonl").open("w");handles.append(handle)
                p=_open_process(["taskset","-c",",".join(map(str,mask)),str(root/"background-worker"),family,str(i)],
                    os.environ.copy(),new_process_group=False,stdout=handle,stderr=subprocess.PIPE)
                owned.append(p)
                ready_by=time.perf_counter()+2
                while os.sched_getaffinity(p.pid)!=set(mask) and time.perf_counter()<ready_by:
                    if p.poll() is not None:raise ValueError("Background exited before placement")
                    time.sleep(.01)
                if os.sched_getaffinity(p.pid)!=set(mask):raise ValueError("Background placement mismatch")
            time.sleep(.25)
        yield {"condition":condition,"family":family,"workers":len(owned),"cpus":mask if owned else [],
               "pids":[p.pid for p in owned]}
    finally:
        for p in reversed(owned):
            _terminate_process_tree(p,timeout_seconds=5);p.wait(timeout=10)
        for h in handles:h.close()


def target(root: Path, threads: int, shape=(512,16)) -> list[str]:
    return ["taskset","-c","8-15",str(root/"bin/llama-bench"),"-m",str(root/"qwen2.5-7b-instruct-q4_k_m.gguf"),
            "-pg",f"{shape[0]},{shape[1]}","-p","0","-n","0","-t",str(threads),"-r","1","-o","json",
            "-b","512","-ub","128","-fa","off","-ctk","f16","-ctv","f16"]


def useful(stdout: str, shape: tuple[int,int], threads: int) -> dict:
    rows=json.loads(stdout)
    if not isinstance(rows,list) or len(rows)!=1:raise ValueError("Expected one combined prompt/token benchmark row")
    row=rows[0]
    settings=(row.get('n_prompt'),row.get('n_gen'),row.get('n_threads'),row.get('n_batch'),row.get('n_ubatch'),row.get('flash_attn'))
    if settings!=(*shape,threads,512,128,0):raise ValueError(f"Native benchmark configuration differs: {settings}")
    if not row.get("avg_ns",0)>0 or not row.get("avg_ts",0)>0:raise ValueError("Invalid llama-bench timing")
    return {"rows":rows,"kernel_seconds":sum(r["avg_ns"] for r in rows)/1e9}


def main(root: Path, output: Path, deadline: float) -> None:
    if os.geteuid()!=0:raise ValueError("Use root on the dedicated experiment host for perf")
    output.mkdir(parents=True,exist_ok=False)
    identity=host_identity()
    if identity["machine"]!="aarch64" or identity["cpu"].get("CPU part")!="0xd40":
        raise ValueError("The raw-event mapping is restricted to verified Neoverse V1")
    protocol={"scope":"One real Arm LLM model on one C7g. Diagnostics, not CAT causality.",
        "identity":identity,"diagnostic_blocks":3,"overhead_blocks":5,
        "overhead_shapes":[[64,16],[512,16],[128,64]],"modes":["bare","off","counters","trace","combined"],
        "source_sha256":file_sha256(Path(__file__)),"collector_sha256":file_sha256(Path(__file__).parents[2]/"perfrunbench/contention/collector.py"),
        "model_sha256":file_sha256(root/"qwen2.5-7b-instruct-q4_k_m.gguf"),
        "bench_sha256":file_sha256(root/"bin/llama-bench"),
        "events":{"cache-misses:u":"generic Arm PMUv3 L1D refill mapping, not shared LLC misses",
                  "r17:u":"0x0017 L2D_CACHE_REFILL, core L2 refill",
                  "r4005:u":"0x4005 STALL_BACKEND_MEM, backend stall with pending outside-core L2 miss"},
        "event_definition":GUIDE,"interpretation_limits":["Memory stalls are not exclusive DRAM attribution",
            "Other-core memory pressure also changes bandwidth and package conditions",
            "PMU interval includes process setup and warmup; kernel timing is reported separately",
            "Active spinning is not measured as futex sleep"]}
    atomic_write_json(output/"protocol.json",protocol)
    probe=subprocess.run(["perf","stat","--no-big-num","-x",";","-e","{cycles:u,instructions:u,cache-misses:u,r17:u,r4005:u}",
                          "--","python3","-c","sum(i*i for i in range(500000))"],capture_output=True,text=True,timeout=30)
    events=parse_stat(probe.stderr)
    atomic_write_json(output/"event-probe.json",{"return_code":probe.returncode,"raw":probe.stderr,"parsed":events})
    counters_ok=all(events.get(e,{}).get("status")=="ok" for e in ("cycles:u","instructions:u","cache-misses:u","r17:u","r4005:u"))
    # Verify target arguments before collecting a complete paired sequence.
    command=target(root,8)
    preflight=subprocess.run(command,capture_output=True,text=True,timeout=180)
    (output/"bench-preflight.stdout").write_text(preflight.stdout)
    (output/"bench-preflight.stderr").write_text(preflight.stderr)
    if preflight.returncode:raise RuntimeError("llama-bench preflight failed")
    useful(preflight.stdout,(512,16),8)
    ledger=[]
    rng=random.Random(20261118)
    def measure(directory,threads,mode,shape=(512,16)):
        if shutil.disk_usage(root).free<2*1024**3:
            raise RuntimeError("Disk retrieval margin reached; checkpoint before further tracing")
        before=time.perf_counter();cmd=target(root,threads,shape)
        if mode=="bare":
            proc=subprocess.run(cmd,capture_output=True,text=True,timeout=180)
            execution=time.perf_counter()-before
            (directory/"stdout.txt").write_text(proc.stdout);(directory/"stderr.txt").write_text(proc.stderr)
            value={"status":"ok" if proc.returncode==0 else "failed","useful":useful(proc.stdout,shape,threads),
                   "execution_seconds":execution,"trace":{"status":"disabled"},"counters":{}}
        else:
            if mode in {"counters","combined"} and not counters_ok:
                return {"status":"unsupported_counters","full_call_seconds":time.perf_counter()-before}
            value=collect(cmd,directory/"runs",mode=mode,allow_system_trace=True,timeout_seconds=180,
                          memory_stall_event="r4005:u" if mode in {"counters","combined"} else None,
                          event_definition=GUIDE,extra_events=["r17:u"] if mode in {"counters","combined"} else None)
            path=Path(value["run_dir"])/"stdout.txt"
            if value["return_code"]==0:value["useful"]=useful(path.read_text(),shape,threads)
        value["full_call_seconds"]=time.perf_counter()-before
        return value
    overhead_conditions=[(shape,mode) for shape in protocol["overhead_shapes"] for mode in protocol["modes"]]
    for block in range(protocol["overhead_blocks"]):
        order=overhead_conditions.copy();rng.shuffle(order)
        for shape,mode in order:
            if time.time()+240>deadline:raise TimeoutError("Retrieval margin reached")
            directory=output/f"overhead-{block}-{shape[0]}-{shape[1]}-{mode}";directory.mkdir()
            row=measure(directory,8,mode,shape)
            row.update(kind="overhead",block=block,shape=shape,mode=mode,threads=8,background="idle")
            ledger.append(row);atomic_write_json(output/"ledger.json",ledger)
            print(json.dumps({k:row[k] for k in ("kind","block","mode","status")}),flush=True)
    # Separate diagnostic study. Never pool instrumented runs into useful-rate primary estimates.
    conditions=[(b,t) for b in ("idle","same_compute","other_compute","other_cache","other_stream") for t in (8,16)]
    for block in range(3):
        order=conditions.copy();rng.shuffle(order)
        for condition,threads in order:
            if time.time()+240>deadline:raise TimeoutError("Retrieval margin reached")
            directory=output/f"diagnostic-{block}-{condition}-t{threads}";directory.mkdir()
            with background(root,directory,condition) as placement:
                diagnostic_mode="combined" if counters_ok else "trace"
                row=measure(directory,threads,diagnostic_mode)
                row.update(kind="diagnostic",block=block,mode=diagnostic_mode,threads=threads,
                           background=condition,placement=placement)
            # Validate all produced job results after stopping owned workers.
            for path in directory.glob("job-*.jsonl"):
                jobs=[json.loads(line) for line in path.read_text().splitlines()]
                if not jobs or len({j["checksum"] for j in jobs})!=1:raise ValueError("Invalid diagnostic background work")
            ledger.append(row);atomic_write_json(output/"ledger.json",ledger)
            print(json.dumps({k:row[k] for k in ("kind","block","background","threads","status")}),flush=True)
    atomic_write_json(output/"complete.json",{"complete":True,"observations":len(ledger)})


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--root",type=Path,required=True);parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--deadline",type=float,required=True);args=parser.parse_args()
    def interrupt(sig,frame):raise KeyboardInterrupt(f"Received signal {sig}")
    for sig in (signal.SIGINT,signal.SIGTERM):signal.signal(sig,interrupt)
    main(args.root.resolve(),args.output.resolve(),args.deadline)
