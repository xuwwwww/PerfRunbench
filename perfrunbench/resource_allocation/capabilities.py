"""Read-only resctrl and topology discovery. No mount or tuning side effects."""
from __future__ import annotations

import os
from pathlib import Path
import platform
from typing import Any

from perfrunbench.contention.collector import host_identity
from .schemas import parse_cpu_list


def parse_schemata(text: str) -> dict[str, dict[int, int]]:
    resources = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        name, values = line.strip().split(":", 1)
        # Cache masks are hexadecimal. Bandwidth percentages are not used here.
        resources[name] = {int(k): int(v, 16 if name.startswith("L") else 10)
                           for k, v in (item.split("=", 1) for item in values.split(";") if item)}
    return resources


def inspect_allocation(root: Path = Path("/sys/fs/resctrl"), *, sys_cpu: Path = Path("/sys/devices/system/cpu"),
                       mountinfo: Path = Path("/proc/self/mountinfo")) -> dict[str, Any]:
    result: dict[str, Any] = {"schema_version": "1.0", "identity": host_identity(), "resctrl_root": str(root),
        "available": False, "issues": [], "llc_domains": {}, "cpu_topology": {}, "mount_verified": False}
    if platform.system() != "Linux":
        result["issues"].append("linux_target_required")
        return result
    result["allowed_cpus"] = sorted(os.sched_getaffinity(0))
    try:
        for line in mountinfo.read_text().splitlines():
            before, after = line.split(" - ", 1)
            mount_path = before.split()[4].replace("\\040", " ")
            if Path(mount_path).resolve() == root.resolve() and after.split()[0] == "resctrl":
                result["mount_verified"] = True
        if not result["mount_verified"]:
            result["issues"].append("resctrl_not_mounted")
        info = root / "info" / "L3"
        result["cbm_mask"] = int((info / "cbm_mask").read_text().strip(), 16)
        result["min_cbm_bits"] = int((info / "min_cbm_bits").read_text().strip())
        result["num_closids"] = int((info / "num_closids").read_text().strip())
        result["root_schemata"] = parse_schemata((root / "schemata").read_text())
        if "L3" not in result["root_schemata"]:
            result["issues"].append("unified_L3_allocation_required_CDP_not_supported")
        if result["num_closids"] < 3:
            result["issues"].append("at_least_three_CLOSIDs_required")
        result["writable"] = os.access(root, os.W_OK)
        if not result["writable"]:
            result["issues"].append("resctrl_write_permission_required")
    except (OSError, ValueError) as exc:
        result["issues"].append(f"L3_allocation_unavailable: {exc}")
    for directory in sys_cpu.glob("cpu[0-9]*"):
        try:
            cpu = int(directory.name[3:])
            result["cpu_topology"][cpu] = {"core": int((directory / "topology/core_id").read_text()),
                "package": int((directory / "topology/physical_package_id").read_text()),
                "siblings": list(parse_cpu_list((directory / "topology/thread_siblings_list").read_text()))}
            for cache in (directory / "cache").glob("index*"):
                if (cache / "level").read_text().strip() == "3":
                    domain = int((cache / "id").read_text())
                    result["llc_domains"][domain] = {"cpus": list(parse_cpu_list((cache / "shared_cpu_list").read_text())),
                        "size": (cache / "size").read_text().strip()}
        except (OSError, ValueError):
            continue
    result["available"] = not result["issues"]
    return result
