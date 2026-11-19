"""Linux perf collection through PerfRunbench's existing budget runner."""
from __future__ import annotations

import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
from typing import Any

from perfrunbench.recommendation.schemas import atomic_write_json, stable_digest
from perfrunbench.resource.budget import ResourceBudget
from perfrunbench.resource.run_state import create_run
from perfrunbench.resource.workload_runner import run_with_budget
from .signals import parse_stat, parse_trace, pmu_features


TRACE_EVENTS = ("sched:sched_switch", "sched:sched_wakeup", "sched:sched_wakeup_new",
                "sched:sched_process_fork", "sched:sched_process_exit",
                "syscalls:sys_enter_futex", "syscalls:sys_exit_futex")


def host_identity() -> dict[str, Any]:
    info = Path("/proc/cpuinfo").read_text() if Path("/proc/cpuinfo").exists() else ""
    identity = {"machine": platform.machine(), "kernel": platform.release(), "cpu": {}}
    for line in info.splitlines():
        if ":" in line:
            key, value = (x.strip() for x in line.split(":", 1))
            if key in {"vendor_id", "cpu family", "model", "stepping", "model name", "CPU implementer", "CPU part"}:
                identity["cpu"][key] = value
        if not line.strip() and identity["cpu"]:
            break
    identity["pmu_devices"] = sorted(p.name for p in Path("/sys/bus/event_source/devices").glob("*"))
    identity["identity_digest"] = stable_digest(identity)
    return identity


def capabilities(perf: str = "perf") -> dict[str, Any]:
    from .pmu_probe import probe_hardware_events
    result = {"schema_version": "1.0", "identity": host_identity(), "perf": shutil.which(perf),
              "perf_event_paranoid": None, "event_probes": {}, "direct_probe": probe_hardware_events()}
    path = Path("/proc/sys/kernel/perf_event_paranoid")
    if path.exists():
        result["perf_event_paranoid"] = path.read_text().strip()
    if result["perf"]:
        result["perf_version"] = subprocess.run([perf, "--version"], capture_output=True, text=True, timeout=10).stdout.strip()
        for event in ("cycles:u", "instructions:u", "cache-misses:u", "stalled-cycles-backend:u", "cycle_activity.stalls_l3_miss:u"):
            probe = subprocess.run([perf, "stat", "-vv", "--no-big-num", "-x", ";", "-e", event, "--", sys.executable,
                                    "-c", "sum(i*i for i in range(100000))"], capture_output=True, text=True, timeout=15)
            result["event_probes"][event] = {"return_code": probe.returncode, "raw": probe.stderr,
                                             "parsed": parse_stat(probe.stderr)}
    result["tracepoint_formats"] = {}
    for event in TRACE_EVENTS:
        path = Path("/sys/kernel/tracing/events") / event.replace(":", "/") / "format"
        try:
            result["tracepoint_formats"][event] = path.read_text()
        except OSError as exc:
            result["tracepoint_formats"][event] = {"unavailable": str(exc)}
    return result


def collect(command: list[str], output: Path, *, mode: str = "counters", perf: str = "perf",
            timeout_seconds: float = 120, allow_system_trace: bool = False,
            memory_stall_event: str | None = None, event_definition: str | None = None,
            extra_events: list[str] | None = None,
            counter_group: list[str] | None = None) -> dict[str, Any]:
    collection_started = time.perf_counter()
    if platform.system() != "Linux":
        raise ValueError("Contention collection requires a Linux target")
    if not command or mode not in {"off", "counters", "trace", "combined"}:
        raise ValueError("Nonempty command and a supported collection mode are required")
    if mode in {"trace", "combined"} and not allow_system_trace:
        raise ValueError("Scheduler wakeups require system-wide capture: opt in with --allow-system-trace")
    if memory_stall_event and not event_definition:
        raise ValueError("A memory-stall event requires its architecture-specific definition source")
    if extra_events and (not event_definition or any(not isinstance(event,str) or not event or
                        any(char in event for char in (",","{","}","\n")) for event in extra_events)):
        raise ValueError("Extra events require individual event names and a definition source")
    if counter_group is not None:
        if (mode not in {"counters", "combined"} or not event_definition or extra_events or not counter_group
                or any(not isinstance(event, str) or not event or any(char in event for char in ",{}\n")
                       for event in counter_group) or len(set(counter_group)) != len(counter_group)
                or memory_stall_event and memory_stall_event not in counter_group):
            raise ValueError("A custom counter group requires distinct event names and definitions")
    if not 0 < timeout_seconds <= 3600:
        raise ValueError("timeout_seconds must be in (0, 3600]")
    budget = ResourceBudget(enforce=False)
    directory, manifest = create_run(command, budget, runs_dir=output.resolve())
    marker = directory / "target.json"
    wrapped = [sys.executable, "-m", "perfrunbench.contention.launch", str(marker), "--", *command]
    if counter_group is not None:
        events = list(counter_group)
    else:
        events = ["cycles:u", "instructions:u", "cache-misses:u"]
        if memory_stall_event:
            events.append(memory_stall_event)
        if extra_events:
            events.extend(extra_events)
    if mode in {"counters", "combined"}:
        wrapped = [perf, "stat", "--no-big-num", "-x", ";", "-o", str(directory / "stat.txt"),
                   "-e", "{" + ",".join(events) + "}", "--", *wrapped]
    if mode in {"trace", "combined"}:
        # CPU-scoped capture can miss a wakeup emitted on a different CPU.
        wrapped = [perf, "record", "-a", "--clockid", "mono", "-m", "64", "-o", str(directory / "trace.data"),
                   *[item for event in TRACE_EVENTS for item in ("-e", event)], "--", *wrapped]
    started = time.perf_counter()
    code, _ = run_with_budget(wrapped, budget, run_dir=directory, manifest=manifest,
                              capture_output=True, sample_interval_seconds=0.05, timeout_seconds=timeout_seconds)
    execution_seconds = time.perf_counter() - started
    result: dict[str, Any] = {"schema_version": "1.0", "mode": mode, "return_code": code,
        "identity": host_identity(), "run_dir": str(directory), "events": events,
        "memory_stall_event": memory_stall_event, "event_definition": event_definition,
        "execution_seconds": execution_seconds, "command": command, "counters": {},
        "trace": {"status": "disabled"}, "status": "ok" if code == 0 else "execution_failed"}
    if marker.exists():
        result["target"] = json.loads(marker.read_text())
    stat = directory / "stat.txt"
    if stat.exists():
        result["counters"] = parse_stat(stat.read_text())
    if mode in {"trace", "combined"} and (directory / "trace.data").exists():
        with (directory / "trace.txt").open("w") as stdout, (directory / "trace_decode.stderr").open("w") as stderr:
            decoded = subprocess.run([perf, "script", "--ns", "--show-lost-events", "-i", str(directory / "trace.data"),
                "-F", "comm,pid,tid,cpu,time,event,trace"], stdout=stdout, stderr=stderr, timeout=60)
        if decoded.returncode == 0 and marker.exists():
            diagnostics = (directory / "stderr.txt").read_text() + (directory / "trace_decode.stderr").read_text()
            result["trace"] = parse_trace((directory / "trace.txt").read_text(), result["target"]["pid"], diagnostics)
        else:
            result["trace"] = {"status": "decode_failed", "return_code": decoded.returncode}
    result["features"] = pmu_features(result["counters"], memory_stall_event)
    result["execution_and_decode_seconds"] = time.perf_counter() - started
    result["collection_timing_scope"] = "includes_run_metadata_setup_execution_and_decode_excludes_final_json_write"
    result["total_collection_seconds"] = time.perf_counter() - collection_started
    atomic_write_json(directory / "contention.json", result)
    return result
