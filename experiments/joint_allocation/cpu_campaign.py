"""Frozen CPU-only LLM campaign, separate from the hardware-CAT registry."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import itertools
import json
import math
import os
from pathlib import Path
import random
import signal
import subprocess
import time
from statistics import mean

from experiments.joint_allocation.driver import completion, observe
from experiments.joint_allocation.protocol import task_bank
from experiments.joint_allocation.run_case import isolated_baseline, wait_server
from perfrunbench.recommendation.schemas import atomic_write_json, file_sha256, stable_digest
from perfrunbench.resource.workload_runner import _open_process, _terminate_process_tree
from perfrunbench.resource_allocation.resctrl import LinuxControl

MODEL_SHA = "1875fb29e8c91c86615c00e92d8b4114e56bc24359adb5a8db8b36452fae4a49"
SERVER_SHA = "3378e0dce6f44c47aca983b792335e7482ec840890772041145d374ec26114c5"
PROFILES = (4, 8, 16)
TRAIN_SHAPES = ((96, 16), (384, 32))
HELDOUT_SHAPES = ((64, 16), (512, 16), (128, 64))
FAMILIES = ("register_compute", "llc_capacity", "memory_stream")


def api(url: str, route: str, body: dict) -> dict:
    import urllib.request
    request = urllib.request.Request(url + route, data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=120) as response:
        return json.loads(response.read())


def sched_snapshot(pids: list[int]) -> dict:
    rows = {}
    for pid in pids:
        for task in Path(f"/proc/{pid}/task").iterdir():
            try:
                run, wait, slices = map(int, (task / "schedstat").read_text().split())
                rows[task.name] = [run, wait, slices]
            except FileNotFoundError:
                continue
    return rows


def sched_delta(before: dict, after: dict) -> dict:
    common = before.keys() & after.keys()
    run = sum(max(0, after[key][0] - before[key][0]) for key in common)
    wait = sum(max(0, after[key][1] - before[key][1]) for key in common)
    return {"on_cpu_seconds": run / 1e9, "runnable_wait_seconds": wait / 1e9,
            "queue_fraction": wait / (run + wait) if run + wait else None,
            "common_threads": len(common), "new_threads": sorted(after.keys() - before.keys())}


def features(case: dict, queue: float | None) -> list[float | None]:
    return [math.log2(case["input"]), math.log2(case["output"]), queue]


def choose(case: dict, queue: float | None, examples: list[dict]) -> dict:
    # Exact resource context, interpolation across disjoint train/test shapes.
    pool = [x for x in examples if all(x["case"][k] == case[k] for k in ("placement", "family", "workers"))]
    if not pool:
        raise ValueError("Untrained resource context")
    point = features(case, queue)
    distances = [(sum((a-b)**2 for a,b in zip(point, x["features"]) if a is not None and b is not None), x) for x in pool]
    scores = {n: sum(x["normalized_rates"][str(n)] / (.1 + d) for d,x in distances) /
                  sum(1 / (.1 + d) for d,_ in distances) for n in PROFILES}
    selected = max(PROFILES, key=lambda n: (scores[n], -n))
    return {"threads": selected, "scores": scores, "features": point,
            "neighbors": [x["case"]["id"] for _,x in distances], "queue_signal_available": queue is not None}


def cells(split: str) -> list[dict]:
    shapes = TRAIN_SHAPES if split == "train" else HELDOUT_SHAPES
    return [{"id": f"{split}-{placement}-{family}-w{workers}-p{p}-n{n}",
             "placement": placement, "family": family, "workers": workers,
             "input": p, "output": n, "split": split}
            for placement,family,workers,(p,n) in itertools.product(("shared", "guard"), FAMILIES, (4,16), shapes)]


def run_cell(root: Path, source: Path, case: dict, output: Path, block: int,
             examples: list[dict] | None, deadline: float) -> dict:
    output.mkdir(parents=True, exist_ok=False)
    started = time.perf_counter()
    result = {"case": case, "block": block, "status": "running", "rows": [],
              "phase": "cpu_only_not_CAT", "result_origin": "real_Arm_LLM_public_synthetic_inputs"}
    pool = list(range(16))
    llm_mask = list(range(8,16)) if case["placement"] == "guard" else pool
    bg_mask = list(range(8)) if case["placement"] == "guard" else pool
    owned = []
    io = LinuxControl(Path("/sys/fs/resctrl"))
    try:
        with ExitStack() as stack:
            logs = []
            for worker in range(case["workers"]):
                path = output / f"jobs-{worker:02d}.jsonl"
                handle = stack.enter_context(path.open("w"))
                process = _open_process(["taskset", "-c", ",".join(map(str,pool)), str(root/"background-worker"),
                    case["family"], str(worker)], os.environ.copy(), new_process_group=False,
                    stdout=handle, stderr=subprocess.PIPE)
                owned.append(process)
                logs.append(str(path))
            baseline_path = output / "background-isolated.json"
            baseline = isolated_baseline(logs, case["family"], baseline_path)
            # Both policies use the same all-16-CPU isolated denominator.
            # Restricting the denominator to eight CPUs would hide lost capacity.
            result["isolated_background_cpu_pool"] = pool
            for worker_process in owned:
                for tid in io.threads(worker_process.pid):
                    io.set_affinity(tid,bg_mask)
            def start_server(threads):
                log = stack.enter_context((output / f"server-{threads}-{len(result['rows'])}.log").open("w"))
                argv = ["taskset", "-c", ",".join(map(str,llm_mask)), str(root/"bin/llama-server"),
                    "--model", str(root/"qwen2.5-7b-instruct-q4_k_m.gguf"), "--host", "127.0.0.1", "--port", "18974",
                    "--threads", str(threads), "--threads-batch", str(threads), "--ctx-size", "8192", "--parallel", "4",
                    "--batch-size", "512", "--ubatch-size", "128", "--cont-batching", "--mmap",
                    "--flash-attn", "off", "--cache-type-k", "f16", "--cache-type-v", "f16"]
                process = _open_process(argv, os.environ.copy(), new_process_group=False, stdout=log, stderr=log)
                owned.append(process)
                wait_server("http://127.0.0.1:18974", process, time.perf_counter()+120)
                native = Path(f"/proc/{process.pid}/cmdline").read_bytes().split(b"\0")
                if str(threads).encode() != native[native.index(b"--threads")+1]:
                    raise ValueError("Runtime argument readback mismatch")
                return process,native
            # A separate default probe precedes held-out comparisons and is charged.
            order = list(PROFILES)
            random.Random(20261118+block+int(hashlib.sha256(case["id"].encode()).hexdigest()[:8],16)).shuffle(order)
            if examples is not None:
                order = [16] + order
            result["actual_order"] = order
            for index, threads in enumerate(order):
                if time.time()+180 > deadline:
                    raise TimeoutError("Campaign retrieval margin reached")
                marked = time.perf_counter()
                process,native = start_server(threads)
                url = "http://127.0.0.1:18974"
                try:
                    is_probe = examples is not None and index == 0
                    phase = "probe" if is_probe else "validation"
                    # Distinct content for train, held-out probe, and held-out scoring.
                    tag = f"{case['split']} {'decision_probe' if is_probe else 'scoring'} block {block}"
                    text = (f"Public synthetic CPU performance report {tag}. Record measured time and preserve evidence. " * 160)
                    tokens = api(url,"/tokenize",{"content":text,"add_special":True})["tokens"][:case["input"]]
                    if len(tokens) != case["input"]:
                        raise ValueError("Insufficient tokenized input")
                    task = {"task_id":case["id"]+f"-{phase}-{block}", "cohort":"fixed", "phase":"validation",
                            "tokens":tokens,"output_length":case["output"],"prompt_sha256":stable_digest(tokens)}
                    task_path = output / f"tasks-{index}.json"
                    atomic_write_json(task_path,[task])
                    config = {"tasks_path":str(task_path),"tasks_file_sha256":file_sha256(task_path),
                        "cohort":"fixed","background":case["family"],"baseline_path":str(baseline_path),
                        "background_logs":logs,"monitoring_enabled":False,"base_url":url,
                        "request_mode":"native_fixed","minimum_window_seconds":2,
                        "background_jobs_per_window":max(2,math.ceil(2/baseline["mean_job_seconds"])),
                        "raw_output":str(output/f"raw-{index}-{threads}")}
                    before_masks = {str(tid):io.affinity(tid) for p in owned if p.poll() is None for tid in io.threads(p.pid)}
                    if any(mask != (llm_mask if int(tid) in io.threads(process.pid) else bg_mask) for tid,mask in before_masks.items()):
                        raise ValueError("Initial per-thread CPU mask mismatch")
                    # A warm request uses disjoint content and remains in the cold cost.
                    api(url,"/completion",{"prompt":"Warm up CPU inference.","n_predict":4,"ignore_eos":True,
                                             "temperature":0,"cache_prompt":False})
                    quality=[]
                    if case.get("quality"):
                        for number in range(8):
                            left,right=37+number*3,24+number*5
                            prompt=f"Source record: alpha has {left} crates. Beta has {right} crates. How many crates does beta have? Return only the integer, with no words."
                            quality.append(completion(url,{"task_id":f"quality-{number}","prompt":prompt,
                                "prompt_sha256":hashlib.sha256(prompt.encode()).hexdigest(),"expected_integer":right},120))
                        atomic_write_json(output/f"quality-{threads}.json",quality)
                    before = sched_snapshot([process.pid])
                    window = observe({"allocation_id":f"threads-{threads}"},"validation",120,config)
                    scheduler = sched_delta(before,sched_snapshot([process.pid]))
                    after_masks = {str(tid):io.affinity(tid) for tid in io.threads(process.pid)}
                    if any(mask != llm_mask for mask in after_masks.values()):
                        raise ValueError("LLM placement drift")
                    window.validate()
                    if not window.correct or not window.measurement_valid:
                        raise ValueError("Invalid fixed-token measurement")
                    row = {"threads":threads,"role":"decision_probe" if is_probe else "scoring",
                           "window":window.__dict__,"scheduler":scheduler,"before_masks":before_masks,
                           "after_llm_masks":after_masks,"native_argv":[x.decode() for x in native if x],"quality":quality}
                    result["rows"].append(row)
                    if is_probe:
                        at = time.perf_counter()
                        result["decision"] = choose(case,scheduler["queue_fraction"],examples)
                        result["decision"]["decision_seconds"] = time.perf_counter()-at
                        atomic_write_json(output/"decision-before-scoring.json",result["decision"])
                finally:
                    _terminate_process_tree(process,timeout_seconds=5)
                    process.wait(timeout=10)
                result["rows"][-1]["full_call_seconds"] = time.perf_counter()-marked
                atomic_write_json(output/"cell.json",result)
            result["status"] = "completed"
    except BaseException as exc:
        result.update(status="failed",error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        for p in reversed(owned):
            if p.poll() is None:_terminate_process_tree(p,timeout_seconds=5)
            p.wait(timeout=10)
        result["owned_children_exited"] = all(p.poll() is not None for p in owned)
        result["total_seconds"] = time.perf_counter()-started
        atomic_write_json(output/"cell.json",result)
    return result


def train_examples(rows: list[dict]) -> list[dict]:
    result=[]
    for row in rows:
        scored={r["threads"]:r for r in row["rows"] if r["role"]=="scoring"}
        reference=8 if row["case"]["placement"]=="guard" else 16
        rates={n:r["window"]["output_tokens"]/r["window"]["duration_seconds"] for n,r in scored.items()}
        queue=scored[16]["scheduler"]["queue_fraction"]
        result.append({"case":row["case"],"features":features(row["case"],queue),
                       "normalized_rates":{str(n):rates[n]/rates[reference] for n in PROFILES}})
    return result


def main(root: Path, output: Path, deadline: float, stage: str) -> None:
    if file_sha256(root/"bin/llama-server")!=SERVER_SHA or file_sha256(root/"qwen2.5-7b-instruct-q4_k_m.gguf")!=MODEL_SHA:
        raise ValueError("Pinned historical runtime/model mismatch")
    if not set(range(16))<=os.sched_getaffinity(0):raise ValueError("16 target CPUs required")
    output.mkdir(parents=True,exist_ok=True)
    source=Path(__file__).parent
    subprocess.run(["gcc","-O2","-std=c11","-o",str(root/"background-worker"),str(source/"background.c")],check=True,timeout=60)
    protocol={"phase":"CPU_only_not_CAT","train_cases":cells("train"),"heldout_cases":cells("heldout"),
              "profiles":PROFILES,"blocks":3,"seed":20261118,"model_sha256":MODEL_SHA,"server_sha256":SERVER_SHA,
              "source_sha256":file_sha256(Path(__file__)),"driver_sha256":file_sha256(source/"driver.py"),
              "selector":"exact-resource-context inverse-distance interpolation of independent training rates, with queue signal",
              "correctness":"Fixed-token I/O protocol only. Answer accuracy is measured separately.",
              "workload_scope":"36 held-out resource/input configurations of one model, not 36 applications",
              "deadline_epoch":deadline}
    protocol["digest"]=stable_digest(protocol)
    path=output/"protocol.json"
    if path.exists() and json.loads(path.read_text())["digest"]!=protocol["digest"]:
        raise ValueError("Frozen campaign changed")
    atomic_write_json(path,protocol)
    if stage=="pilot":
        case=cells("train")[0]
        run_cell(root,source,case,output/"pilot",0,None,deadline)
        return
    if stage=="quality":
        for placement in ("shared","guard"):
            case={"id":f"quality-{placement}","placement":placement,"family":"register_compute",
                  "workers":16,"input":96,"output":16,"split":"quality","quality":True}
            run_cell(root,source,case,output/"quality"/placement,0,None,deadline)
        return
    training=[]
    if stage=="train":
        order=cells("train")
        random.Random(20261118).shuffle(order)
        for case in order:
            directory=output/"train"/case["id"]
            if (directory/"cell.json").exists():
                row=json.loads((directory/"cell.json").read_text())
                if row["status"]!="completed":raise ValueError("Inspect partial training before resume")
            else:row=run_cell(root,source,case,directory,0,None,deadline)
            training.append(row)
            print(json.dumps({"stage":"train","completed":len(training),"total":len(order),"case":case["id"]}),flush=True)
        examples=train_examples(training)
        atomic_write_json(output/"selector-frozen.json",{"protocol_digest":protocol["digest"],"examples":examples,
            "training_total_seconds":sum(r["total_seconds"] for r in training),"frozen_before_heldout":True})
    elif stage=="heldout":
        model=json.loads((output/"selector-frozen.json").read_text())
        if model["protocol_digest"]!=protocol["digest"]:raise ValueError("Selector/protocol mismatch")
        order=list(itertools.product(range(3),cells("heldout")))
        random.Random(20261119).shuffle(order)
        for index,(block,case) in enumerate(order):
            directory=output/"heldout"/f"block{block}"/case["id"]
            if directory.exists():raise ValueError("Use explicit recovery for partial held-out work")
            run_cell(root,source,case,directory,block,model["examples"],deadline)
            print(json.dumps({"stage":"heldout","completed":index+1,"total":len(order),"case":case["id"]}),flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--root",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    parser.add_argument("--deadline",type=float,required=True)
    parser.add_argument("--stage",choices=["pilot","quality","train","heldout"],required=True)
    args=parser.parse_args()
    def interrupt(sig,frame):raise KeyboardInterrupt(f"Received signal {sig}")
    for sig in (signal.SIGTERM,signal.SIGINT):signal.signal(sig,interrupt)
    main(args.root.resolve(),args.output.resolve(),args.deadline,args.stage)
