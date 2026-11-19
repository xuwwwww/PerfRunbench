"""Execute one registered mixed LLM case on a real CAT-capable Linux server."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import random
import signal
from statistics import mean, median
import subprocess
import time
import urllib.request
import uuid

from perfrunbench.recommendation.schemas import atomic_write_json, file_sha256, stable_digest
from perfrunbench.resource.workload_runner import _open_process, _terminate_process_tree
from perfrunbench.resource_allocation.adaptive import AllocatorConfig, run_allocator
from perfrunbench.resource_allocation.capabilities import inspect_allocation
from perfrunbench.resource_allocation.candidates import candidate_allocations
from perfrunbench.resource_allocation.resctrl import JointSession, interruptible_session
from perfrunbench.resource_allocation.schemas import Window
from experiments.joint_allocation.driver import JobReader, observe, first_job_cohort
from experiments.joint_allocation.protocol import POLICIES


def wait_server(url: str, process, deadline: float) -> None:
    while time.perf_counter() < deadline:
        if process.poll() is not None:
            raise RuntimeError("LLM server exited before readiness")
        try:
            with urllib.request.urlopen(url.rstrip("/") + "/health", timeout=2) as response:
                if response.status == 200:
                    return
        except Exception:
            pass
        time.sleep(.1)
    raise TimeoutError("LLM server readiness deadline")


def isolated_baseline(logs: list[str], family: str, output: Path, timeout: float = 60) -> dict:
    reader = JobReader(logs)
    reader.rows()
    rows = []
    started = time.perf_counter()
    try:
        while time.perf_counter() - started < timeout:
            rows.extend(reader.rows())
            counts = {worker: sum(r["worker"] == worker for r in rows) for worker in range(len(logs))}
            if all(n >= 5 for n in counts.values()):
                break
            time.sleep(.05)
        else:
            raise TimeoutError("Insufficient isolated jobs from every worker")
    finally:
        reader.close()
    checksums = {str(worker): next(r["checksum"] for r in rows if r["worker"] == worker) for worker in range(len(logs))}
    if any(r["checksum"] != checksums[str(r["worker"])] for r in rows):
        raise ValueError("Inconsistent isolated background checksum")
    cohort, complete = first_job_cohort(rows, start_ns=0, end_ns=10**30, workers=len(logs), jobs_per_worker=5)
    if not complete:
        raise ValueError("Isolated fixed background cohort incomplete")
    result = {"schema_version": "1.0", "status": "measured", "background": family, "worker_checksums": checksums,
              "mean_job_seconds": mean(r["seconds"] for r in cohort), "jobs": cohort,
              "elapsed_seconds": time.perf_counter() - started}
    atomic_write_json(output, result)
    return result


def run_case(config: dict, registry: dict, case: dict, block: int, output: Path, *, pilot: bool = False, overhead: bool = False) -> dict:
    if output.exists():
        raise ValueError("Use a new per-case output directory")
    output.mkdir(parents=True)
    started = time.perf_counter()
    cap = inspect_allocation(Path(config.get("resctrl_root", "/sys/fs/resctrl")))
    atomic_write_json(output / "capability.json", cap)
    if not cap["available"]:
        result = {"status": "unsupported", "issues": cap["issues"], "case_id": case["case_id"], "measured": False}
        atomic_write_json(output / "case.json", result)
        return result
    if registry.get("registry_digest") != stable_digest({k: v for k, v in registry.items() if k != "registry_digest"}):
        raise ValueError("Registry digest changed")
    expected_state = "pilot_sizing_not_primary" if pilot else "frozen_before_primary_measurement"
    if registry.get("status") != expected_state:
        raise ValueError("Primary measurement requires a frozen registry")
    platform_id = case["platform_id"]
    if registry.get("policy_config_digests", {}).get(platform_id) != stable_digest(config):
        raise ValueError("Policy configuration differs from its pre-registered digest")
    expected_platform = registry["platform_identities"].get(platform_id)
    if not expected_platform or expected_platform["identity_digest"] != cap["identity"]["identity_digest"]:
        raise ValueError("Bind both real platform identities before held-out execution")
    if any(mask != cap["cbm_mask"] for mask in cap["root_schemata"]["L3"].values()):
        raise ValueError("Isolated/shared references require a fully shared root L3 mask")
    if any(path.is_dir() and (path / "tasks").is_file() for path in Path(cap["resctrl_root"]).iterdir()):
        raise ValueError("Unowned resource groups remain. Use a dedicated clean research host")
    server, model = Path(config["server"]), Path(config["model"])
    if file_sha256(server) != config["server_sha256"] or file_sha256(model) != config["model_sha256"]:
        raise ValueError("Server or model digest mismatch")
    for path, expected in config["native_library_sha256"].items():
        if file_sha256(Path(path)) != expected:
            raise ValueError(f"Native dependency digest mismatch: {path}")
    tasks_path = Path(config["tasks_path"])
    tasks = json.loads(tasks_path.read_text())
    split = "train" if pilot else "heldout"
    if stable_digest(tasks) != registry["train_task_sha256" if pilot else "heldout_task_sha256"] or any(task["split"] != split for task in tasks):
        raise ValueError("Held-out input identity mismatch")
    pool = tuple(config["cpu_pool"])
    plans = candidate_allocations(cap, pool, tuple(config["llm_cpu_counts"]))
    by_id = {plan.allocation_id: plan for plan in plans}
    # Candidate schedules and static policies must be selected from training/pilot
    # before binding this registry, never chosen from held-out results.
    schedule = dict(config["policy_candidates"])
    schedule.update(config.get("candidate_schedules_by_workers", {}).get(str(case["workers"]), {}))
    if set(schedule) != set(POLICIES) or any(name not in by_id for ids in schedule.values() for name in ids):
        raise ValueError("Every registered policy needs explicit available candidate IDs")
    if any(not schedule[name] for name in POLICIES):
        raise ValueError("Empty policy candidate list")
    worker_binary = output / "background-worker"
    source = Path(__file__).with_name("background.c")
    compile_args = ["gcc", "-O2", "-std=c11", "-o", str(worker_binary), str(source)]
    subprocess.run(compile_args, check=True, capture_output=True, text=True, timeout=60)
    atomic_write_json(output / "build.json", {"argv": compile_args, "source_sha256": file_sha256(source),
                                               "binary_sha256": file_sha256(worker_binary)})
    processes = []
    policy_results = []
    case_result = {"schema_version": "1.0", "status": "running", "case_id": case["case_id"], "block": block,
        "result_origin": "real_linux_hardware",
        "experiment_phase": "overhead" if overhead else "pilot" if pilot else "primary",
        "platform_id": platform_id, "registry_digest": registry["registry_digest"], "policies": policy_results,
        "model_sha256": config["model_sha256"], "server_sha256": config["server_sha256"],
        "runtime_source_commit": config["runtime_source_commit"], "configuration": config}
    def interrupt(signum, frame):
        raise KeyboardInterrupt(f"Received signal {signum}")
    previous = {sig: signal.signal(sig, interrupt) for sig in (signal.SIGTERM, signal.SIGINT)}
    try:
        with ExitStack() as stack:
            logs = []
            for worker in range(case["workers"]):
                path = output / f"background-{worker:02d}.jsonl"
                log = stack.enter_context(path.open("w"))
                error = stack.enter_context((output / f"background-{worker:02d}.stderr").open("w"))
                process = _open_process(["taskset", "-c", ",".join(map(str, pool)), str(worker_binary), case["background"], str(worker)],
                                        os.environ.copy(), new_process_group=False, stdout=log, stderr=error)
                processes.append(process)
                logs.append(str(path))
            baseline_path = output / "background-isolated.json"
            reference = isolated_baseline(logs, case["background"], baseline_path)
            server_log = stack.enter_context((output / "server.stdout").open("w"))
            server_error = stack.enter_context((output / "server.stderr").open("w"))
            argv = ["taskset", "-c", ",".join(map(str, pool)), str(server), "--model", str(model), "--host", "127.0.0.1",
                "--port", str(config["port"]), "--threads", str(config["threads"]), "--threads-batch", str(config["threads"]),
                "--ctx-size", "8192", "--parallel", "4", "--batch-size", "512", "--ubatch-size", "128",
                "--cont-batching", "--mmap", "--flash-attn", "off", "--cache-type-k", "f16", "--cache-type-v", "f16"]
            server_process = _open_process(argv, os.environ.copy(), new_process_group=False, stdout=server_log, stderr=server_error)
            background_pids = [p.pid for p in processes]
            processes.append(server_process)
            base_url = f"http://127.0.0.1:{config['port']}"
            wait_server(base_url, server_process, time.perf_counter() + 180)
            native_argv = [item.decode() for item in Path(f"/proc/{server_process.pid}/cmdline").read_bytes().split(b"\0") if item]
            if int(native_argv[native_argv.index("--threads") + 1]) != config["threads"]:
                raise ValueError("Native LLM thread argument readback mismatch")
            case_result["native_server_arguments"] = native_argv
            role_pids = {"llm": [server_process.pid], "background": background_pids}
            with interruptible_session(JointSession(role_pids=role_pids, journal=output / "restoration.json",
                    root=Path(cap["resctrl_root"]), capability=cap)) as session:
                try:
                    driver_config = {"tasks_path": str(tasks_path), "tasks_file_sha256": file_sha256(tasks_path),
                        "cohort": case["cohort"], "background": case["background"], "baseline_path": str(baseline_path),
                        "background_logs": logs, "resctrl_root": cap["resctrl_root"], "groups": session.groups,
                        "base_url": base_url, "minimum_window_seconds": config["minimum_window_seconds"]}
                    driver_config["background_jobs_per_window"] = max(2, math.ceil(
                        config["minimum_window_seconds"] / reference["mean_job_seconds"]))
                    order = ["controller_off", "controller_on"] if overhead else list(POLICIES)
                    random.Random(config["seed"] + block).shuffle(order)
                    case_result["policy_order"] = order
                    for policy in order:
                        if any(p.poll() is not None for p in processes):
                            raise RuntimeError("Owned workload exited during experiment")
                        directory = output / policy
                        directory.mkdir()
                        driver_config["raw_output"] = str(directory / "raw")
                        def measured_window(allocation, phase, remaining):
                            mark = time.perf_counter()
                            before = session.verify_current()
                            control = time.perf_counter() - mark
                            value = observe(allocation.to_dict(), phase, remaining, driver_config)
                            mark = time.perf_counter()
                            after = session.verify_current()
                            atomic_write_json(directory / f"placement-{uuid.uuid4().hex}.json", {"before": before, "after": after})
                            control += time.perf_counter() - mark
                            return replace(value, control_seconds=value.control_seconds + control)
                        marked = time.perf_counter()
                        policy_plans = [by_id[config["overhead_allocation"]]] if overhead else [by_id[name] for name in schedule[policy]]
                        windows = []
                        if overhead:
                            if not 10 <= config["overhead_requests"] <= 10000:
                                raise ValueError("Overhead request horizon must be registered in [10,10000]")
                            plan = policy_plans[0]
                            readback = session.apply(plan)
                            atomic_write_json(directory / "application.json", readback)
                            driver_config["minimum_requests"] = 1
                            driver_config["fixed_request_count"] = False
                            driver_config["monitoring_enabled"] = True
                            warm = measured_window(plan, "settling", config["policy_timeout_seconds"])
                            warm.validate()
                            driver_config["minimum_requests"] = config["overhead_requests"]
                            driver_config["fixed_request_count"] = True
                            driver_config["monitoring_enabled"] = policy == "controller_on"
                            steady_mark = time.perf_counter()
                            value = measured_window(plan, "validation", config["overhead_timeout_seconds"])
                            steady_seconds = time.perf_counter() - steady_mark
                            value.validate()
                            windows = [value.__dict__]
                            selected = plan.allocation_id
                            status = "validated" if value.correct and value.measurement_valid else "quality_or_measurement_failure"
                            discovery_evidence = None
                            if config.get("discovery_cost_source"):
                                source_path = Path(config["discovery_cost_source"])
                                source_case = json.loads((source_path.parent.parent / "case.json").read_text())
                                source_record = json.loads(source_path.read_text())
                                if source_case.get("result_origin") != "real_linux_hardware" or source_case.get("status") != "completed":
                                    raise ValueError("Discovery cost requires a completed real-hardware case")
                                if any(source_case.get(key) != case_result.get(key) for key in ("platform_id", "model_sha256", "server_sha256")):
                                    raise ValueError("Discovery-cost source platform/model/runtime mismatch")
                                if source_record.get("status") != "validated" or source_record.get("selected") != selected:
                                    raise ValueError("Discovery-cost source did not validate this allocation")
                                discovery_evidence = {"source_path": str(source_path), "source_sha256": file_sha256(source_path),
                                    "record": source_record, "record_digest": stable_digest(source_record),
                                    "case_identity": {key: source_case[key] for key in ("result_origin", "status", "platform_id", "model_sha256", "server_sha256")}}
                            atomic_write_json(directory / "steady.json", {"mode": policy, "full_call_seconds": steady_seconds,
                                "requests": value.request_count, "registered_requests": config["overhead_requests"],
                                "window": value.__dict__, "selected": selected,
                                "discovery_cost_source": config.get("discovery_cost_source"), "discovery_cost_evidence": discovery_evidence})
                        elif policy.startswith("adaptive_"):
                            settings = AllocatorConfig(**config["allocator"])
                            result = run_allocator(session=session, candidates=policy_plans,
                                observe=measured_window,
                                output=directory / "allocator.json", config=settings)
                            windows = result["final_validation"]
                            selected, status = result["selected"], result["status"]
                        else:
                            if len(policy_plans) != 1:
                                raise ValueError("A fixed policy must have one predeclared allocation")
                            plan = policy_plans[0]
                            readback = session.apply(plan)
                            atomic_write_json(directory / "application.json", readback)
                            warm = measured_window(plan, "settling", config["policy_timeout_seconds"])
                            warm.validate()
                            for _ in range(3):
                                value = measured_window(plan, "validation", config["policy_timeout_seconds"])
                                value.validate()
                                windows.append(value.__dict__)
                            selected = plan.allocation_id
                            status = "validated" if all(w["correct"] and w["measurement_valid"] for w in windows) else "quality_or_measurement_failure"
                        policy_results.append({"policy": policy, "status": status, "selected": selected,
                            "windows": windows, "total_seconds": time.perf_counter() - marked})
                        atomic_write_json(output / "case.json", case_result)
                finally:
                    # Stop experiment-owned children before restoring/removing their groups.
                    for process in reversed(processes):
                        _terminate_process_tree(process, timeout_seconds=5)
                        process.wait(timeout=10)
            case_result["status"] = "completed"
    except BaseException as exc:
        case_result.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        for process in reversed(processes):
            if process.poll() is None:
                _terminate_process_tree(process, timeout_seconds=5)
            process.wait(timeout=10)
        for sig, handler in previous.items():
            signal.signal(sig, handler)
        case_result["total_seconds"] = time.perf_counter() - started
        atomic_write_json(output / "case.json", case_result)
    return case_result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--block", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pilot", action="store_true")
    parser.add_argument("--overhead", action="store_true")
    args = parser.parse_args()
    registry = json.loads(args.registry.read_text())
    case = next(case for case in registry["cases"] if case["case_id"] == args.case_id)
    result = run_case(json.loads(args.config.read_text()), registry, case, args.block, args.output, pilot=args.pilot, overhead=args.overhead)
    print(json.dumps({"status": result["status"], "case_id": args.case_id}))
    raise SystemExit(0 if result["status"] == "completed" else 2)
