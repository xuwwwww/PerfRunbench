"""Deadline-bounded orchestration using the existing workload budget runner."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import random
import sys
import time
import uuid

from perfrunbench.recommendation.schemas import atomic_write_json, stable_digest
from perfrunbench.resource.budget import ResourceBudget
from perfrunbench.resource.run_state import create_run
from perfrunbench.resource.workload_runner import run_with_budget


def campaign(*, registry_path: Path, config_path: Path, platform: str, output: Path,
             deadline_epoch: float, maximum_case_seconds: float = 900, pilot: bool = False) -> dict:
    if deadline_epoch - time.time() <= 0:
        raise ValueError("A future independently enforced host deadline is required")
    if not math.isfinite(deadline_epoch) or not 0 < maximum_case_seconds <= 3600:
        raise ValueError("A finite deadline and case timeout in (0,3600] are required")
    registry = json.loads(registry_path.read_text())
    if registry.get("registry_digest") != stable_digest({k: v for k, v in registry.items() if k != "registry_digest"}):
        raise ValueError("Registry identity mismatch")
    cases = [case for case in registry["cases"] if case["platform_id"] == platform]
    if not cases:
        raise ValueError("No registered cases for this platform")
    output.mkdir(parents=True, exist_ok=True)
    order = [(case, block) for block in range(registry["blocks"]) for case in cases]
    random.Random(20261118).shuffle(order)
    record = {"schema_version": "1.0", "registry_digest": registry["registry_digest"], "platform_id": platform,
              "deadline_epoch": deadline_epoch, "status": "running", "attempts": []}
    saved = output / "campaign.json"
    if saved.exists():
        previous = json.loads(saved.read_text())
        if previous["registry_digest"] != registry["registry_digest"] or previous["platform_id"] != platform:
            raise ValueError("Cannot resume evidence from a different registry or platform")
        record["attempts"] = previous["attempts"]
    failures = 0
    for case, block in order:
        remaining = deadline_epoch - time.time()
        if remaining < 120:
            record["status"] = "stopped_for_budget_deadline"
            break
        case_root = output / case["case_id"] / f"block_{block}"
        completed = list(case_root.glob("attempt_*/case.json"))
        completed_rows = [json.loads(path.read_text()) for path in completed]
        if any(row.get("status") == "completed" for row in completed_rows):
            if any(row.get("status") == "completed" and row.get("registry_digest") != registry["registry_digest"] for row in completed_rows):
                raise ValueError("Completed evidence belongs to a different registry")
            continue
        destination = case_root / f"attempt_{uuid.uuid4().hex}"
        command = [sys.executable, "-m", "experiments.joint_allocation.run_case", "--config", str(config_path.resolve()),
            "--registry", str(registry_path.resolve()), "--case-id", case["case_id"], "--block", str(block), "--output", str(destination.resolve())]
        if pilot:
            command.append("--pilot")
        budget = ResourceBudget(enforce=False)
        directory, manifest = create_run(command, budget, runs_dir=output / "execution_runs")
        code, _ = run_with_budget(command, budget, run_dir=directory, manifest=manifest, capture_output=True,
                                  timeout_seconds=min(maximum_case_seconds, remaining - 60))
        path = destination / "case.json"
        status = json.loads(path.read_text()).get("status") if path.exists() else "missing_case_record"
        record["attempts"].append({"case_id": case["case_id"], "block": block, "return_code": code,
                                   "status": status, "source": str(path), "execution_run": str(directory)})
        atomic_write_json(output / "campaign.json", record)
        failures = failures + 1 if code or status != "completed" else 0
        if failures >= 3:
            record["status"] = "stopped_after_three_consecutive_failures"
            break
    else:
        record["status"] = "scheduled_attempts_finished"
    atomic_write_json(output / "campaign.json", record)
    return record


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--platform", choices=["server_A", "server_B"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--deadline-epoch", type=float, required=True)
    parser.add_argument("--maximum-case-seconds", type=float, default=900)
    parser.add_argument("--pilot", action="store_true")
    args = parser.parse_args()
    result = campaign(registry_path=args.registry, config_path=args.config, platform=args.platform, output=args.output,
                      deadline_epoch=args.deadline_epoch, maximum_case_seconds=args.maximum_case_seconds, pilot=args.pilot)
    print(json.dumps({"status": result["status"], "attempts": len(result["attempts"])}))
