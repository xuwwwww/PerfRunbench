"""Training-only CPU placement pilot. No LLC or primary-campaign result."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import math
import os
from pathlib import Path
import random
import signal
import subprocess
import time

from experiments.joint_allocation.driver import completion, observe
from experiments.joint_allocation.protocol import task_bank
from experiments.joint_allocation.run_case import isolated_baseline, wait_server
from perfrunbench.recommendation.schemas import atomic_write_json, file_sha256
from perfrunbench.resource.workload_runner import _open_process, _terminate_process_tree
from perfrunbench.resource_allocation.capabilities import inspect_allocation
from perfrunbench.resource_allocation.resctrl import LinuxControl


def run(server: Path, model: Path, output: Path, expected_model_sha256: str) -> dict:
    if file_sha256(model) != expected_model_sha256:
        raise ValueError("Model hash mismatch")
    pool = (2, 3, 4, 5)
    if not set(pool) <= os.sched_getaffinity(0):
        raise ValueError("Pilot needs the predeclared CPU pool")
    if output.exists():
        raise ValueError("Use a fresh output directory")
    output.mkdir(parents=True)
    tasks = task_bank("train", 2026111801)
    tasks_path = output / "train_tasks.json"
    atomic_write_json(tasks_path, tasks)
    atomic_write_json(output / "capability.json", inspect_allocation())
    protocol = {"phase": "training_only_CPU_pilot_not_192_CAT_cases", "pool": pool,
        "backgrounds": ["register_compute", "llc_capacity"], "workers": 2, "blocks": 3,
        "threads": 4, "minimum_window_seconds": 2, "seed": 20261118,
        "model_sha256": expected_model_sha256, "server_sha256": file_sha256(server),
        "module_hashes": {name: file_sha256(Path(__file__).with_name(name)) for name in
                          ("pilot_cpu.py", "driver.py", "background.c", "protocol.py")},
        "task_file_sha256": file_sha256(tasks_path),
        "policies": {"shared": {"llm": pool, "background": pool},
                     "split": {"llm": pool[:2], "background": pool[2:]}},
        "limitations": ["Small public model, not the historical C7g model",
                        "Existing host services remain active", "LLC is shared and uncontrolled",
                        "Serial requests and two background workers only", "Three pilot blocks"]}
    atomic_write_json(output / "protocol.json", protocol)
    binary = output / "background-worker"
    subprocess.run(["gcc", "-O2", "-std=c11", "-o", str(binary),
                    str(Path(__file__).with_name("background.c"))], check=True, timeout=60)
    rows, quality = [], []
    io = LinuxControl(Path("/sys/fs/resctrl"))
    owned = []
    def interrupt(signum, frame):
        raise KeyboardInterrupt(f"Received signal {signum}")
    handlers = {sig: signal.signal(sig, interrupt) for sig in (signal.SIGINT, signal.SIGTERM)}
    result = {"phase": protocol["phase"], "status": "running", "rows": rows, "quality": quality}
    try:
        for family in protocol["backgrounds"]:
            with ExitStack() as stack:
                processes, logs = [], []
                try:
                    for worker in range(2):
                        log_path = output / f"{family}-worker{worker}.jsonl"
                        log = stack.enter_context(log_path.open("w"))
                        proc = _open_process(["taskset", "-c", "2,3,4,5", str(binary), family, str(worker)],
                                             os.environ.copy(), new_process_group=False, stdout=log, stderr=subprocess.PIPE)
                        processes.append(proc)
                        owned.append(proc)
                        logs.append(str(log_path))
                    baseline_path = output / f"{family}-isolated.json"
                    baseline = isolated_baseline(logs, family, baseline_path)
                    server_log = stack.enter_context((output / f"{family}-server.log").open("w"))
                    proc = _open_process(["taskset", "-c", "2,3,4,5", str(server), "--model", str(model),
                        "--host", "127.0.0.1", "--port", "18973", "--threads", "4", "--threads-batch", "4",
                        "--ctx-size", "2048", "--parallel", "1", "--batch-size", "512", "--ubatch-size", "128",
                        "--flash-attn", "off", "--cache-type-k", "f16", "--cache-type-v", "f16"],
                        os.environ.copy(), new_process_group=False, stdout=server_log, stderr=server_log)
                    processes.append(proc)
                    owned.append(proc)
                    url = "http://127.0.0.1:18973"
                    wait_server(url, proc, time.perf_counter() + 90)
                    argv = Path(f"/proc/{proc.pid}/cmdline").read_bytes().split(b"\0")
                    atomic_write_json(output / f"{family}-server-argv.json", [v.decode() for v in argv if v])
                    # Quality calibration on training tasks, outside mixed-policy estimates.
                    if not quality:
                        for task in tasks:
                            if task["task_id"].endswith(("-00", "-04")):
                                quality.append(completion(url, task, 30))
                                atomic_write_json(output / "quality.json", quality)
                        if not all(r["measurement_valid"] for r in quality):
                            raise ValueError("Pilot token/cache measurement contract failed")
                        if not all(r["correct"] for r in quality if "-lookup-" in r["task_id"]):
                            raise ValueError("Pilot model failed lookup quality calibration before policy trials")
                    config = {"tasks_path": str(tasks_path), "tasks_file_sha256": file_sha256(tasks_path),
                        "cohort": "lookup", "background": family, "baseline_path": str(baseline_path),
                        "background_logs": logs, "monitoring_enabled": False, "base_url": url,
                        "minimum_window_seconds": 2, "background_jobs_per_window": max(2, math.ceil(2 / baseline["mean_job_seconds"]))}
                    rng = random.Random(protocol["seed"])
                    for block in range(3):
                        order = list(protocol["policies"])
                        rng.shuffle(order)
                        for policy in order:
                            masks = protocol["policies"][policy]
                            readback = {}
                            for process, role in [(proc, "llm"), *[(p, "background") for p in processes[:-1]]]:
                                for tid in io.threads(process.pid):
                                    io.set_affinity(tid, masks[role])
                                    actual = io.affinity(tid)
                                    if actual != list(masks[role]):
                                        raise ValueError("Thread placement readback mismatch")
                                    readback[str(tid)] = {"role": role, "cpus": actual}
                            config["raw_output"] = str(output / f"{family}-{block}-{policy}")
                            # Preserve settling and transition effects separately.
                            warm = observe({"allocation_id": policy}, "settling", 30, config)
                            value = observe({"allocation_id": policy}, "validation", 30, config)
                            drift = {str(tid): io.affinity(tid) for p in processes for tid in io.threads(p.pid)}
                            correct_placement = all(mask == list(masks["llm" if int(tid) in io.threads(proc.pid) else "background"])
                                                    for tid, mask in drift.items())
                            rows.append({"family": family, "block": block, "policy": policy,
                                "window": value.__dict__, "settling": warm.__dict__,
                                "placement_before": readback, "placement_after": drift,
                                "placement_valid": correct_placement})
                            atomic_write_json(output / "result.json", result)
                            print(json.dumps({"family": family, "block": block, "policy": policy,
                                "measurement_valid": value.measurement_valid, "correct": value.correct}), flush=True)
                            if not value.measurement_valid or not correct_placement:
                                raise ValueError("Pilot window failed measurement controls")
                finally:
                    for process in reversed(processes):
                        _terminate_process_tree(process, timeout_seconds=5)
                        process.wait(timeout=10)
        result["status"] = "completed_pilot"
    except BaseException as exc:
        result.update(status="failed_pilot", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        for process in reversed(owned):
            if process.poll() is None:
                _terminate_process_tree(process, timeout_seconds=5)
            process.wait(timeout=10)
        for sig, handler in handlers.items():
            signal.signal(sig, handler)
        result["owned_children_exited"] = all(p.poll() is not None for p in owned)
        atomic_write_json(output / "result.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--model-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    run(args.server, args.model, args.output, args.model_sha256)
