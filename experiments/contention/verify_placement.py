"""Audit target-native scheduler placements, excluding cross-CPU wakeup emitters."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re

from perfrunbench.contention.signals import _LINE
from perfrunbench.recommendation.schemas import atomic_write_json


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    checked = []
    for phase in ("campaign1", "mechanisms1", "overhead_complete1"):
        for result_path in (args.root / phase / "runs").glob("*/contention.json"):
            result = json.loads(result_path.read_text())
            if result["mode"] not in {"trace", "combined"}:
                continue
            tids = set(result["trace"]["target_tids"])
            cpus = set()
            observations = 0
            for line in result_path.with_name("trace.txt").read_text().splitlines():
                match = _LINE.match(line)
                if not match or not match[4].endswith("sched_switch"):
                    continue
                targets = {int(value) for value in re.findall(r"kernel:(\d+)\s+\[", match[5])}
                if targets & tids:
                    cpus.add(int(re.search(r"\[(\d+)\]", line)[1]))
                    observations += 1
            if not cpus or not cpus.issubset({2, 3}):
                raise ValueError(f"Unverified native placement: {result_path}: {cpus}")
            checked.append({"run": str(result_path.relative_to(args.root)), "observed_cpus": sorted(cpus),
                            "native_switch_observations": observations})
    atomic_write_json(args.root / "placement_verified.json", {"all_passed": True,
        "scope": "Observed sched_switch events naming the native target process tree; not continuous per-thread affinity readback",
        "traced_runs": len(checked), "runs": checked})
    print(json.dumps({"all_passed": True, "traced_runs": len(checked)}))


if __name__ == "__main__":
    main()
