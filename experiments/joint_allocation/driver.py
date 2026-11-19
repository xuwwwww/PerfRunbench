"""llama.cpp JSON chat completion and background-job measurement adapter.

The existing streaming serving helper retains response digests but no answer
text, so this adapter uses JSON completions for exact integer grading and
raw-answer preservation. It does not launch or supervise any process.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import time
import urllib.request
from urllib.parse import urlparse
import uuid

from perfrunbench.recommendation.schemas import atomic_write_json, file_sha256
from perfrunbench.resource_allocation.monitor import bandwidth_delta, sample_groups
from perfrunbench.resource_allocation.schemas import Window


class JobReader:
    def __init__(self, paths: list[str]):
        self.handles = [Path(path).open() for path in paths]

    def rows(self) -> list[dict]:
        rows = []
        for handle in self.handles:
            while True:
                position = handle.tell()
                line = handle.readline()
                if not line:
                    break
                if not line.endswith("\n"):
                    handle.seek(position)
                    break
                rows.append(json.loads(line))
        return rows

    def close(self) -> None:
        for handle in self.handles:
            handle.close()


def first_job_cohort(rows: list[dict], *, start_ns: int, end_ns: int, workers: int, jobs_per_worker: int) -> tuple[list[dict], bool]:
    """Use the first fixed number started after the boundary, waiting for slow jobs.

    Selecting every job that happens to finish in a short window would favor
    short jobs. This fixed per-worker cohort cannot silently omit a slow member.
    """
    selected = []
    for worker in range(workers):
        eligible = sorted((row for row in rows if row["worker"] == worker and row["start_ns"] >= start_ns),
                          key=lambda row: (row["start_ns"], row["job"]))[:jobs_per_worker]
        selected.extend(row for row in eligible if row["end_ns"] <= end_ns)
    return selected, len(selected) == workers * jobs_per_worker


def completion(base_url: str, task: dict, timeout: float) -> dict:
    if urlparse(base_url).hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("This target-local driver requires a loopback LLM endpoint")
    body = {"model": "configured-model", "messages": [{"role": "user", "content": task["prompt"]}],
            "max_tokens": 32, "temperature": 0.0, "seed": 42, "cache_prompt": False, "stream": False}
    started = time.perf_counter()
    record = {"task_id": task["task_id"], "prompt_sha256": task["prompt_sha256"],
              "expected_integer": task["expected_integer"], "request": body}
    try:
        request = urllib.request.Request(base_url.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = json.loads(response.read())
        choices = raw.get("choices", [])
        content = choices[0].get("message", {}).get("content", "").strip() if choices else ""
        count = raw.get("usage", {}).get("completion_tokens")
        valid_tokens = isinstance(count, int) and not isinstance(count, bool) and count > 0
        # Verify the effective server behavior, not only the submitted extension.
        # Different llama.cpp revisions expose either or both of these fields.
        cached_values = [value for value in (
            raw.get("timings", {}).get("cache_n"),
            raw.get("usage", {}).get("prompt_tokens_details", {}).get("cached_tokens"),
        ) if value is not None]
        cache_verified = bool(cached_values) and all(
            isinstance(value, int) and not isinstance(value, bool) and value == 0
            for value in cached_values)
        parsed = int(content) if re.fullmatch(r"[+-]?\d+", content) else None
        record.update(response=raw, answer=content, parsed_integer=parsed, correct=parsed == task["expected_integer"],
                      output_tokens=count if valid_tokens else None,
                      prompt_cache_observations=cached_values or None,
                      prompt_cache_disabled_verified=cache_verified,
                      measurement_valid=valid_tokens and cache_verified)
    except Exception as exc:
        record.update(error=f"{type(exc).__name__}: {exc}", correct=False, measurement_valid=False, output_tokens=None)
    record["seconds"] = time.perf_counter() - started
    return record


def native_completion(base_url: str, task: dict, timeout: float) -> dict:
    """Fixed token-length workload. Correctness here is an I/O protocol check."""
    if urlparse(base_url).hostname not in {"127.0.0.1", "localhost", "::1"}:
        raise ValueError("This target-local driver requires a loopback LLM endpoint")
    body = {"prompt": task["tokens"], "n_predict": task["output_length"], "ignore_eos": True,
            "temperature": 0, "seed": 42, "cache_prompt": False, "stream": False}
    started = time.perf_counter()
    record = {"task_id": task["task_id"], "prompt_sha256": task["prompt_sha256"],
              "request": body, "correctness_kind": "fixed_token_protocol_not_answer_accuracy"}
    try:
        request = urllib.request.Request(base_url.rstrip("/") + "/completion", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = json.loads(response.read())
        count = raw.get("tokens_predicted")
        evaluated = raw.get("tokens_evaluated")
        cached = raw.get("timings", {}).get("cache_n")
        valid = all(isinstance(value, int) and not isinstance(value, bool)
                    for value in (count, evaluated, cached)) and (
                    count == task["output_length"] and evaluated == len(task["tokens"]) and cached == 0)
        record.update(response=raw, answer=raw.get("content"), output_tokens=count if isinstance(count, int) else None,
                      correct=valid, measurement_valid=valid, prompt_cache_disabled_verified=cached == 0)
    except Exception as exc:
        record.update(error=f"{type(exc).__name__}: {exc}", correct=False, measurement_valid=False, output_tokens=None)
    record["seconds"] = time.perf_counter() - started
    return record


def observe(allocation: dict, phase: str, remaining_seconds: float, config: dict) -> Window:
    started = time.perf_counter()
    tasks_path = Path(config["tasks_path"])
    if file_sha256(tasks_path) != config["tasks_file_sha256"]:
        raise ValueError("Workload task-file digest changed")
    tasks = json.loads(tasks_path.read_text())
    chosen = [task for task in tasks if task["cohort"] == config["cohort"] and
              task["phase"] == ("validation" if phase == "validation" else "probe")]
    if not chosen:
        raise ValueError("No tasks registered for this cohort and phase")
    baseline = json.loads(Path(config["baseline_path"]).read_text())
    if baseline.get("status") != "measured" or baseline["background"] != config["background"]:
        raise ValueError("A measured matching isolated background baseline is required")
    reference = baseline["mean_job_seconds"]
    if reference <= 0:
        raise ValueError("Invalid isolated background baseline")
    reader = JobReader(config["background_logs"])
    reader.rows()  # discard jobs completed before this observation, retain source logs
    monitoring = config.get("monitoring_enabled", True)
    before = sample_groups(Path(config["resctrl_root"]), config["groups"]) if monitoring else None
    prep_seconds = time.perf_counter() - started
    window_start_ns = time.perf_counter_ns()
    window_started = time.perf_counter()
    requests = []
    jobs = []
    observed_jobs = 0
    boundary_jobs = 0
    all_checksums_ok = True
    internal_control_seconds = 0.0
    minimum = config.get("minimum_window_seconds", 2.0)
    required_requests = config.get("minimum_requests", 1)
    fixed_requests = config.get("fixed_request_count", False)
    jobs_per_worker = config.get("background_jobs_per_window", 2)
    try:
        while True:
            _, background_complete = first_job_cohort(jobs, start_ns=window_start_ns, end_ns=time.perf_counter_ns(),
                workers=len(config["background_logs"]), jobs_per_worker=jobs_per_worker)
            if fixed_requests and len(requests) >= required_requests:
                break
            if not fixed_requests and len(requests) >= required_requests and background_complete and time.perf_counter() - window_started >= minimum:
                break
            timeout = remaining_seconds - (time.perf_counter() - started)
            if timeout <= 0:
                break
            request_fn = native_completion if config.get("request_mode") == "native_fixed" else completion
            requests.append(request_fn(config["base_url"], chosen[len(requests) % len(chosen)], min(timeout, 120)))
            mark = time.perf_counter()
            new_jobs = reader.rows()
            observed_jobs += len(new_jobs)
            boundary_jobs += sum(row["start_ns"] < window_start_ns for row in new_jobs)
            all_checksums_ok = all_checksums_ok and all(row["checksum"] == baseline["worker_checksums"][str(row["worker"])] for row in new_jobs)
            jobs, _ = first_job_cohort(jobs + new_jobs, start_ns=window_start_ns, end_ns=10**30,
                workers=len(config["background_logs"]), jobs_per_worker=jobs_per_worker)
            internal_control_seconds += time.perf_counter() - mark
            if not requests[-1]["measurement_valid"]:
                break
        end_ns = time.perf_counter_ns()
        duration = time.perf_counter() - window_started
        final_jobs = reader.rows()
        observed_jobs += len(final_jobs)
        boundary_jobs += sum(row["start_ns"] < window_start_ns or row["end_ns"] > end_ns for row in final_jobs)
        all_checksums_ok = all_checksums_ok and all(row["checksum"] == baseline["worker_checksums"][str(row["worker"])] for row in final_jobs)
        jobs, _ = first_job_cohort(jobs + final_jobs, start_ns=window_start_ns, end_ns=10**30,
            workers=len(config["background_logs"]), jobs_per_worker=jobs_per_worker)
    finally:
        reader.close()
    after = sample_groups(Path(config["resctrl_root"]), config["groups"]) if monitoring else None
    complete_jobs, background_complete = first_job_cohort(jobs, start_ns=window_start_ns, end_ns=end_ns,
        workers=len(config["background_logs"]), jobs_per_worker=jobs_per_worker)
    censored_jobs = boundary_jobs
    seen_workers = {job["worker"] for job in complete_jobs}
    checksum_ok = all_checksums_ok
    valid = bool(requests and all(r["measurement_valid"] for r in requests) and
                 len(seen_workers) == len(config["background_logs"]) and background_complete and
                 len(requests) >= required_requests and duration >= minimum)
    correct = bool(checksum_ok and all(r["correct"] for r in requests))
    output_tokens = sum(r["output_tokens"] or 0 for r in requests)
    raw = {"schema_version": "1.0", "allocation": allocation, "phase": phase, "duration_seconds": duration,
        "window_start_ns": window_start_ns, "window_end_ns": end_ns, "requests": requests,
        "actual_request_count": len(requests),
        "completed_background_jobs": complete_jobs, "boundary_censored_background_jobs": censored_jobs,
        "background_cohort_jobs_per_worker": jobs_per_worker, "background_cohort_complete": background_complete,
        "observed_background_jobs": observed_jobs,
        "reference_baseline": config["baseline_path"], "before": before, "after": after,
        "bandwidth": bandwidth_delta(before, after) if monitoring else None,
        "monitoring_status": "enabled" if monitoring else "disabled_control", "correct": correct, "measurement_valid": valid}
    output = Path(config["raw_output"])
    output.mkdir(parents=True, exist_ok=True)
    atomic_write_json(output / f"window-{uuid.uuid4().hex}.json", raw)
    control = prep_seconds + internal_control_seconds + time.perf_counter() - window_started - duration
    # Invalid empty-job windows retain raw evidence and fail the allocator's validity gate.
    return Window(allocation["allocation_id"], max(duration, 1e-9), output_tokens,
                  tuple(job["seconds"] for job in complete_jobs), reference, correct,
                  measurement_valid=valid, control_seconds=max(0, control), phase=phase, request_count=len(requests))
