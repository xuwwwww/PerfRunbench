"""Bounded real synthetic campaign. Run only on an explicitly authorized host."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
from statistics import median
import subprocess
import time

from perfrunbench.contention.collector import capabilities, collect, host_identity
from perfrunbench.contention.selector import fit_selector, select_configuration
from perfrunbench.recommendation.schemas import atomic_write_json, stable_digest
from perfrunbench.resource.workload_runner import _terminate_process_tree


BACKGROUNDS = ("idle", "same_compute", "other_compute", "other_cache", "other_stream", "same_memory")
TRAIN_KIB = (64, 1024, 12288)
HELDOUT_KIB = (128, 256, 2048, 4096, 16384, 32768)
PROFILES = {"default": {}, "active": {"OMP_WAIT_POLICY": "ACTIVE"}, "passive": {"OMP_WAIT_POLICY": "PASSIVE"}}
EVENT = "cycle_activity.stalls_l3_miss:u"
SOURCE = "https://github.com/intel/perfmon/blob/main/SKL/events/skylake_core.json"


@contextmanager
def managed_signals():
    def interrupt(signum, frame):
        raise KeyboardInterrupt(f"Received signal {signum}")
    previous = {sig: signal.signal(sig, interrupt) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


@contextmanager
def background(kernel: Path, name: str):
    workers = []
    try:
        if name != "idle":
            cpus = (2, 3) if name.startswith("same") else (4, 5)
            mode = "compute" if "compute" in name else "stress"
            size = 96 * 1024 * 1024 if name == "other_stream" else 12 * 1024 * 1024
            for cpu in cpus:
                workers.append(subprocess.Popen(["taskset", "-c", str(cpu), str(kernel), mode, str(size), "1", "1"],
                                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True))
            time.sleep(.2)
            if any(worker.poll() is not None for worker in workers):
                raise RuntimeError("Background worker exited early")
        yield [{"pid": p.pid, "affinity": sorted(os.sched_getaffinity(p.pid))} for p in workers]
    finally:
        for worker in workers:
            if worker.poll() is None:
                _terminate_process_tree(worker, timeout_seconds=3)
            worker.wait(timeout=5)


def scenario_id(size: int, bg: str) -> str:
    return f"kernel-{size}k-{bg}"


def feature_vector(result: dict) -> dict:
    trace = result["trace"]
    queue, cpu, futex = (trace.get(k) for k in ("runqueue_delay_seconds", "observed_cpu_seconds", "futex_sleep_seconds"))
    total = sum((queue, cpu, futex)) if all(v is not None for v in (queue, cpu, futex)) else None
    return {**result["features"], "runqueue_fraction": queue / total if total else None,
            "futex_sleep_fraction": futex / total if total else None}


def workload_command(kernel: Path, size: int, profile: str, rounds: int, work: int) -> list[str]:
    # env -u ensures that 'default' is actually an untouched waiting-policy setting.
    return ["env", "-u", "OMP_WAIT_POLICY", "-u", "GOMP_SPINCOUNT", "OMP_NUM_THREADS=2",
               "OMP_PROC_BIND=TRUE", "OMP_PLACES={2},{3}",
               *[f"{k}={v}" for k, v in PROFILES[profile].items()],
               "taskset", "-c", "2,3", str(kernel), "target", str(size * 1024), str(rounds), str(work)]


def measure(root: Path, kernel: Path, size: int, profile: str, mode: str, rounds: int, work: int) -> dict:
    command = workload_command(kernel, size, profile, rounds, work)
    result = collect(command, root / "runs", mode=mode, allow_system_trace=True,
                     timeout_seconds=45, memory_stall_event=EVENT if mode in {"combined", "counters"} else None,
                     event_definition=SOURCE if mode in {"combined", "counters"} else None)
    output = Path(result["run_dir"]) / "stdout.txt"
    try:
        useful = json.loads(output.read_text())
    except (OSError, ValueError):
        useful = {}
    return {"mode": mode, "configuration": profile, "size_kib": size,
            "seconds": result["execution_seconds"], "collection_seconds": result["total_collection_seconds"],
            "useful": useful, "features": feature_vector(result), "trace": result["trace"],
            "status": result["status"], "run_dir": result["run_dir"]}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--phase", choices=["pilot", "campaign"], default="pilot")
    parser.add_argument("--rounds", type=int, default=128)
    parser.add_argument("--work", type=int, default=40000)
    args = parser.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    if not {2, 3, 4, 5}.issubset(os.sched_getaffinity(0)):
        raise RuntimeError("This registered x86 pilot requires CPUs 2,3,4,5")
    identity = host_identity()
    if identity["cpu"].get("vendor_id") != "GenuineIntel" or identity["cpu"].get("model") != "158":
        raise RuntimeError("The registered memory-stall mapping is restricted to tested Intel model 158")
    kernel = root / "kernel"
    source = Path(__file__).with_name("kernel.c")
    subprocess.run(["gcc", "-O2", "-fopenmp", "-o", str(kernel), str(source)], check=True, timeout=45)
    cap = capabilities()
    atomic_write_json(root / "capabilities.json", cap)
    if cap["event_probes"][EVENT]["parsed"].get(EVENT, {}).get("status") != "ok":
        raise RuntimeError("Registered memory-stall counter is unavailable")
    protocol = {"schema_version": "1.0", "evidence_kind": "real_synthetic_x86_not_llm_not_arm",
        "phase": args.phase, "rounds": args.rounds, "work": args.work, "seed": 20261117,
        "identity": identity, "kernel_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "backgrounds": BACKGROUNDS, "train_kib": TRAIN_KIB, "heldout_kib": HELDOUT_KIB,
        "expected_executions": 100, "candidate_profiles": PROFILES,
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    source_root = Path(__file__).resolve().parents[2]
    protocol["measurement_modules"] = {str(path.relative_to(source_root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in sorted((source_root / "perfrunbench/contention").glob("*.py"))}
    atomic_write_json(root / "protocol.json", protocol)
    rng = random.Random(protocol["seed"])
    ledger = []
    checksums = {}

    def execute(size, bg, profile, mode, stage, block):
        row = measure(root, kernel, size, profile, mode, args.rounds, args.work)
        key = scenario_id(size, bg)
        checksum = row["useful"].get("checksum")
        checksums.setdefault(key, checksum)
        row.update(workload_id=key, background=bg, stage=stage, block=block,
                   correct=bool(checksum and checksum == checksums[key] and row["status"] == "ok"),
                   identity_digest=identity["identity_digest"])
        ledger.append(row)
        atomic_write_json(root / "ledger.json", ledger)
        print(json.dumps({k: row[k] for k in ("stage", "workload_id", "configuration", "mode", "correct", "seconds")}), flush=True)
        if not row["correct"]:
            raise RuntimeError("Failed execution or correctness check. Raw run retained.")
        return row

    if args.phase == "pilot":
        for bg in BACKGROUNDS:
            with background(kernel, bg):
                execute(1024, bg, "default", "combined", "pilot", 0)
        return

    scenarios = [(size, bg) for size in TRAIN_KIB for bg in BACKGROUNDS]
    rng.shuffle(scenarios)
    training = []
    for size, bg in scenarios:
        with background(kernel, bg):
            probe = execute(size, bg, "default", "combined", "train_probe", 0)
            for block in range(3):
                profiles = list(PROFILES)
                rng.shuffle(profiles)
                for profile in profiles:
                    row = execute(size, bg, profile, "off", "train", block)
                    training.append({**row, "features": probe["features"], "split": "train"})
    heldout_ids = [scenario_id(size, bg) for size in HELDOUT_KIB for bg in BACKGROUNDS]
    model = fit_selector(training, identity_digest=identity["identity_digest"], default="default", heldout_ids=heldout_ids)
    atomic_write_json(root / "selector_frozen.json", model)
    static_scores = {name: sum(median(r["seconds"] for r in training if r["workload_id"] == key and r["configuration"] == name)
                              for key in sorted({r["workload_id"] for r in training})) for name in PROFILES}
    static = min(static_scores, key=static_scores.get)
    decisions = []
    scenarios = [(size, bg) for size in HELDOUT_KIB for bg in BACKGROUNDS]
    rng.shuffle(scenarios)
    for size, bg in scenarios:
        with background(kernel, bg) as placement:
            probe = execute(size, bg, "default", "combined", "heldout_probe", 0)
            started = time.perf_counter()
            decision = select_configuration(model, probe["features"], identity_digest=identity["identity_digest"],
                    expected_executions=100, probe_seconds=probe["collection_seconds"])
            decision_seconds = time.perf_counter() - started
            decisions.append({"workload_id": scenario_id(size, bg), "decision": decision, "static": static,
                              "probe_seconds": probe["collection_seconds"], "decision_seconds": decision_seconds,
                              "placement": placement})
            atomic_write_json(root / "decisions.json", decisions)
            for block in range(3):
                profiles = list(PROFILES)
                rng.shuffle(profiles)
                for profile in profiles:
                    execute(size, bg, profile, "off", "heldout", block)
    # Independent paired overhead blocks, after selection and all heldout cases.
    for size in (1024, 16384):
        for bg in ("idle", "same_compute", "other_cache"):
            with background(kernel, bg):
                for block in range(5):
                    modes = ["off", "counters", "trace", "combined"]
                    rng.shuffle(modes)
                    for mode in modes:
                        execute(size, bg, "default", mode, "overhead", block)
    atomic_write_json(root / "complete.json", {"complete": True, "heldout_scenarios": len(decisions),
                      "model_digest": model["model_digest"], "ledger_rows": len(ledger), "static": static})


if __name__ == "__main__":
    with managed_signals():
        main()
