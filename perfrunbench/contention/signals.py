"""Parse perf evidence without replacing unavailable measurements with zero."""
from __future__ import annotations

import math
import re
from typing import Any


def parse_stat(text: str, minimum_running_percent: float = 90.0) -> dict[str, Any]:
    """Read `perf stat --no-big-num -x ';'` output with event scheduling quality."""
    result: dict[str, Any] = {}
    for line in text.splitlines():
        fields = line.split(";")
        if len(fields) < 5 or not fields[2].strip():
            continue
        raw, unit, event, runtime, running = (x.strip() for x in fields[:5])
        status, value, fraction = "ok", None, None
        try:
            value = float(raw)
            fraction = float(running)
            if not math.isfinite(value) or value < 0 or not math.isfinite(fraction):
                raise ValueError("nonfinite counter")
            if not 0 < fraction <= 100:
                status = "not_counted"
            elif fraction < minimum_running_percent:
                status = "multiplexed"
        except ValueError:
            status = "unsupported" if "not supported" in raw else "unavailable"
        # Keep duplicate rows visible. Aggregate only a single command-wide row.
        if event in result:
            result[event]["status"] = "duplicate_rows"
            result[event]["value"] = None
            continue
        result[event] = {"value": value if status == "ok" else None,
                         "observed_value": value, "status": status, "unit": unit,
                         "running_percent": fraction, "runtime_ns": runtime, "raw": line}
    return result


def pmu_features(events: dict[str, Any], memory_stall_event: str | None = None) -> dict[str, float | None]:
    def value(name: str | None) -> float | None:
        item = events.get(name, {})
        return item.get("value") if item.get("status") == "ok" else None

    def ratio(a: float | None, b: float | None, scale: float = 1.0) -> float | None:
        return a / b * scale if a is not None and b is not None and b > 0 else None

    instructions, cycles = value("instructions:u"), value("cycles:u")
    return {"ipc": ratio(instructions, cycles),
            "cache_misses_per_ki": ratio(value("cache-misses:u"), instructions, 1000),
            "memory_stall_cycles_fraction": ratio(value(memory_stall_event), cycles)}


_LINE = re.compile(r"^\s*.*?\s+(-?\d+)(?:/(-?\d+))?\s+\[\d+\]\s+([\d.]+):\s+([\w:]+):\s+(.*)$")


def parse_trace(text: str, target_pid: int, diagnostics: str = "") -> dict[str, Any]:
    """Reconstruct observed run-queue and futex intervals for a process tree.

    This is an event-window measurement. Intervals crossing capture boundaries are
    censored. Futex syscall time includes on-CPU and queue time and is not called
    blocked time. A separate metric counts only sleeping intervals inside a wait.
    """
    rows = []
    bad = 0
    for line in text.splitlines():
        match = _LINE.match(line)
        if match:
            pid, tid, timestamp, event, body = match.groups()
            rows.append((float(timestamp), int(tid if tid and int(tid) >= 0 else pid), event.split(":")[-1], body))
        elif "sched:" in line or "syscalls:" in line:
            bad += 1
    tids = {target_pid}
    for _, _, event, body in rows:
        if event == "sched_process_fork":
            parent = re.search(r"\bpid=(\d+)", body)
            child = re.search(r"\bchild_pid=(\d+)", body)
            if parent and child and int(parent[1]) in tids:
                tids.add(int(child[1]))
    ready: dict[int, float] = {}
    running: dict[int, float] = {}
    wait: dict[int, float] = {}
    sleeping: dict[int, float] = {}
    queue, cpu, futex, blocked = [], [], [], []
    observed = 0
    for timestamp, tid, event, body in rows:
        if event in {"sched_wakeup", "sched_wakeup_new"}:
            match = re.search(r"\bpid=(\d+)", body)
            if not match:
                match = re.search(r":(\d+)\s+\[", body)
            target = int(match[1]) if match else -1
            if target in tids:
                observed += 1
                ready.setdefault(target, timestamp)
                if target in sleeping:
                    blocked.append(timestamp - sleeping.pop(target))
        elif event == "sched_switch":
            match = re.search(r"prev_pid=(\d+).*?prev_state=(\S+).*?next_pid=(\d+)", body)
            if not match:
                match = re.search(r":(\d+)\s+\[\d+\]\s+(\S+)\s+==>\s+.*?:(\d+)\s+\[", body)
            if not match:
                bad += 1
                continue
            prev, state, nxt = int(match[1]), match[2], int(match[3])
            if prev in tids:
                observed += 1
                if prev in running:
                    cpu.append(timestamp - running.pop(prev))
                if state.startswith("R"):
                    ready.setdefault(prev, timestamp)
                elif prev in wait:
                    sleeping[prev] = timestamp
            if nxt in tids:
                observed += 1
                running[nxt] = timestamp
                if nxt in ready:
                    queue.append(timestamp - ready.pop(nxt))
        elif tid in tids and event == "sys_enter_futex":
            match = re.search(r"\bop[:=]\s*(0x[\da-fA-F]+|\d+)", body)
            numeric_wait = bool(match and int(match[1], 16 if match[1].startswith("0x") else 10) & 127 in {0, 9})
            symbolic_wait = bool(re.search(r"\bop=FUTEX_WAIT(?:_BITSET)?(?:\||\s|$)", body))
            if numeric_wait or symbolic_wait:
                wait[tid] = timestamp
        elif tid in tids and event == "sys_exit_futex":
            match = re.search(r"\bret:\s*(-?\d+)", body)
            if not match:
                match = re.fullmatch(r"\s*(-?(?:0x[\da-fA-F]+|\d+))\s*", body)
            if tid in wait:
                entered = wait.pop(tid)
                if match and int(match[1], 16 if "0x" in match[1] else 10) == 0:
                    futex.append(timestamp - entered)
                sleeping.pop(tid, None)
    lost = bool(re.search(r"PERF_RECORD_LOST|lost\s+[1-9]\d*|[1-9]\d*\s+lost", text + diagnostics, re.I))
    status = "trace_loss" if lost else "parse_error" if bad else "ok" if observed else "unavailable"
    valid = status == "ok"
    return {"status": status, "target_tids": sorted(tids), "observed_events": observed,
            "unparsed_event_lines": bad, "boundary_censored_intervals": len(ready) + len(running) + len(wait),
            "runqueue_delay_seconds": sum(queue) if valid else None,
            "runqueue_intervals": len(queue), "observed_cpu_seconds": sum(cpu) if valid else None,
            "futex_wait_syscall_seconds": sum(futex) if valid else None,
            "futex_sleep_seconds": sum(blocked) if valid else None,
            "futex_successful_waits": len(futex), "lost_events_detected": lost}
