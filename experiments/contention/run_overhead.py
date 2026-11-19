"""Complete collector cost against an unmonitored native executable baseline."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import subprocess
import time

from perfrunbench.recommendation.schemas import atomic_write_json
from run_campaign import background, measure, workload_command, managed_signals


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--kernel", type=Path, required=True)
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=False)
    modes = ["bare", "off", "counters", "trace", "combined"]
    protocol = {"schema_version": "1.0", "kind": "complete_cost_synthetic_x86_overhead",
        "sizes_kib": [1024, 16384], "backgrounds": ["idle", "same_compute", "other_cache"],
        "blocks": 3, "modes": modes, "rounds": 128, "work": 40000, "seed": 20261119,
        "kernel_sha256": hashlib.sha256(args.kernel.read_bytes()).hexdigest(),
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    atomic_write_json(args.root / "protocol.json", protocol)
    ledger = []
    expected = {}
    rng = random.Random(protocol["seed"])
    for size in protocol["sizes_kib"]:
        for bg in protocol["backgrounds"]:
            with background(args.kernel, bg):
                for block in range(3):
                    order = modes.copy()
                    rng.shuffle(order)
                    for mode in order:
                        started = time.perf_counter()
                        if mode == "bare":
                            result = subprocess.run(workload_command(args.kernel, size, "default", 128, 40000),
                                                    capture_output=True, text=True, timeout=45)
                            full_seconds = time.perf_counter() - started
                            row = {"status": "ok" if result.returncode == 0 else "execution_failed",
                                   "useful": json.loads(result.stdout), "stdout": result.stdout, "stderr": result.stderr}
                        else:
                            row = measure(args.root, args.kernel, size, "default", mode, 128, 40000)
                            full_seconds = time.perf_counter() - started
                        checksum = row["useful"].get("checksum")
                        expected.setdefault(size, checksum)
                        row.update(mode=mode, size_kib=size, background=bg, block=block,
                                   full_call_seconds=full_seconds,
                                   correct=bool(checksum and checksum == expected[size] and row["status"] == "ok"))
                        ledger.append(row)
                        atomic_write_json(args.root / "ledger.json", ledger)
                        print(json.dumps({k: row[k] for k in ("mode", "size_kib", "background", "block", "full_call_seconds", "correct")}), flush=True)
                        if not row["correct"]:
                            raise RuntimeError("Invalid overhead observation, raw evidence retained")
    atomic_write_json(args.root / "complete.json", {"complete": True, "observations": len(ledger)})


if __name__ == "__main__":
    with managed_signals():
        main()
