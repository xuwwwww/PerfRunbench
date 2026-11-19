"""Low-volume cumulative resctrl readings. Unavailable events remain null."""
from __future__ import annotations

from pathlib import Path
import time
from typing import Any


def sample_groups(root: Path, groups: dict[str, str]) -> dict[str, Any]:
    started = time.perf_counter()
    result = {"schema_version": "1.0", "monotonic_ns": time.perf_counter_ns(), "groups": {}}
    for role, group in groups.items():
        values = {}
        for directory in (root / group / "mon_data").glob("mon_L3_*"):
            domain = {}
            for event in ("llc_occupancy", "mbm_total_bytes", "mbm_local_bytes"):
                try:
                    raw = (directory / event).read_text().strip()
                    value = int(raw)
                    domain[event] = {"value": value if value >= 0 else None, "status": "ok" if value >= 0 else "unavailable"}
                except (OSError, ValueError) as exc:
                    domain[event] = {"value": None, "status": "unavailable", "reason": str(exc)}
            values[directory.name] = domain
        result["groups"][role] = {"domains": values, "status": "ok" if values else "unavailable"}
    result["sampling_seconds"] = time.perf_counter() - started
    return result


def bandwidth_delta(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    duration = (after["monotonic_ns"] - before["monotonic_ns"]) / 1e9
    if duration <= 0:
        raise ValueError("Counter snapshots must have increasing monotonic time")
    result = {}
    for role, item in after["groups"].items():
        result[role] = {}
        for name, domain in item["domains"].items():
            result[role][name] = {}
            for event in ("mbm_total_bytes", "mbm_local_bytes"):
                old = before["groups"].get(role, {}).get("domains", {}).get(name, {}).get(event, {})
                new = domain[event]
                a, b = old.get("value"), new.get("value")
                valid = old.get("status") == new.get("status") == "ok" and a is not None and b is not None and b >= a
                result[role][name][event + "_per_second"] = (b - a) / duration if valid else None
    return result
