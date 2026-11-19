"""Conservative admission and stop-deadline planning, without cloud mutations."""
from __future__ import annotations

from datetime import datetime, timezone
import math
from pathlib import Path
import time

from perfrunbench.recommendation.schemas import atomic_write_json


def admission(budget: dict, *, instance_type: str, verified_hourly_usd: float, maximum_hours: float,
              current_quota_vcpus: float, required_vcpus: int, now_epoch: float | None = None) -> dict:
    if not all(math.isfinite(value) and value > 0 for value in (verified_hourly_usd, maximum_hours, required_vcpus)):
        raise ValueError("Finite positive verified price, runtime and vCPU count required")
    spent_upper = sum(item["cost_upper_usd"] for item in budget.get("admissions", []))
    # A complete-hour charge is reserved even where the provider bills per second.
    upper = math.ceil(maximum_hours) * verified_hourly_usd
    limit = budget["provisioning_and_compute_envelope"]
    reasons = []
    if current_quota_vcpus < required_vcpus:
        reasons.append("insufficient_vCPU_quota")
    if spent_upper + upper > limit:
        reasons.append("compute_envelope_exceeded")
    if any(item.get("state") in {"admitted", "running"} for item in budget.get("admissions", [])):
        reasons.append("another_metal_instance_not_closed")
    now = time.time() if now_epoch is None else now_epoch
    deadline = now + maximum_hours * 3600
    return {"allowed": not reasons, "reasons": reasons, "instance_type": instance_type,
            "verified_hourly_usd": verified_hourly_usd, "maximum_hours": maximum_hours,
            "cost_upper_usd": upper, "deadline_epoch": deadline,
            "deadline_utc": datetime.fromtimestamp(deadline, timezone.utc).isoformat(),
            "approved_total_limit_usd": budget["user_approved_total_limit"],
            "noncompute_reserve_usd": budget["shutdown_storage_and_uncertainty_reserve"],
            "state": "admitted" if not reasons else "refused"}


def commit_admission(path: Path, *, instance_type: str, verified_hourly_usd: float, maximum_hours: float,
                     current_quota_vcpus: float, required_vcpus: int) -> dict:
    import json
    budget = json.loads(path.read_text())
    decision = admission(budget, instance_type=instance_type, verified_hourly_usd=verified_hourly_usd,
                         maximum_hours=maximum_hours, current_quota_vcpus=current_quota_vcpus,
                         required_vcpus=required_vcpus)
    if decision["allowed"]:
        budget.setdefault("admissions", []).append(decision)
        atomic_write_json(path, budget)
    return decision


def watchdog_userdata(deadline_epoch: float) -> str:
    """Generate a guest-local stop deadline. It preserves disks for retrieval."""
    if not math.isfinite(deadline_epoch) or deadline_epoch <= 0:
        raise ValueError("Finite positive stop deadline required")
    return ("#!/bin/bash\nset -eu\n"
            f"PRB_STOP_EPOCH={int(deadline_epoch)}\n"
            "PRB_NOW=$(date +%s)\n"
            "PRB_MINUTES=$(( (PRB_STOP_EPOCH - PRB_NOW) / 60 ))\n"
            "if [ \"$PRB_MINUTES\" -le 0 ]; then shutdown -h now; exit 0; fi\n"
            "shutdown -h +\"$PRB_MINUTES\"\n"
            "printf 'PerfRunbench stop deadline installed\\n' > /dev/console\n")


def settle_admission(budget: dict, index: int, *, provider_instance_id: str, provider_state: str,
                     provider_launch_epoch: float, verified_epoch: float) -> dict:
    """Release unused reserved compute only after an authenticated stop readback.

    The controller supplies fields from AWS DescribeInstances. Verified time is
    the later local readback time, a conservative bound on actual stop time.
    This function does not query or stop a cloud resource by itself.
    """
    if provider_state not in {"stopped", "terminated"} or not provider_instance_id.startswith("i-"):
        raise ValueError("A stopped/terminated provider instance readback is required")
    if not all(math.isfinite(value) for value in (provider_launch_epoch, verified_epoch)) or verified_epoch < provider_launch_epoch:
        raise ValueError("Invalid provider launch/readback time")
    item = budget["admissions"][index]
    if item.get("instance_id") != provider_instance_id or item["state"] not in {"admitted", "running"}:
        raise ValueError("Provider identity does not match the active admission")
    hours = max(1, math.ceil((verified_epoch - provider_launch_epoch) / 3600))
    item["planned_cost_upper_usd"] = item["cost_upper_usd"]
    item["cost_upper_usd"] = hours * item["verified_hourly_usd"]
    item.update(state="closed", provider_state=provider_state, verified_stopped_epoch=verified_epoch)
    return budget
