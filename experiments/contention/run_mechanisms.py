"""Repeated mechanism controls, independent from selector fitting and holdout."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random

from perfrunbench.recommendation.schemas import atomic_write_json
from run_campaign import background, measure, managed_signals


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--kernel", type=Path, required=True)
    args = parser.parse_args()
    args.root.mkdir(parents=True, exist_ok=False)
    backgrounds = ("idle", "same_compute", "other_compute", "other_cache", "other_stream")
    protocol = {"schema_version": "1.0", "evidence_kind": "real_synthetic_x86_mechanism_controls",
        "blocks": 5, "size_kib": 1024, "rounds": 128, "work": 40000,
        "profiles": ["default", "passive"], "backgrounds": backgrounds, "seed": 20261118,
        "kernel_sha256": hashlib.sha256(args.kernel.read_bytes()).hexdigest(),
        "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "limitations": ["Single shared LLC: cache capacity and bandwidth are not separately identified",
                        "Other desktop services remain active", "Combined tracing can perturb workload execution",
                        "Default and passive alter on-CPU spinning as well as futex blocking"]}
    atomic_write_json(args.root / "protocol.json", protocol)
    ledger = []
    rng = random.Random(protocol["seed"])
    expected = None
    for block in range(5):
        conditions = [(bg, profile) for bg in backgrounds for profile in protocol["profiles"]]
        rng.shuffle(conditions)
        for bg, profile in conditions:
            with background(args.kernel, bg) as placement:
                row = measure(args.root, args.kernel, 1024, profile, "combined", 128, 40000)
                checksum = row["useful"].get("checksum")
                expected = expected or checksum
                row.update(block=block, background=bg, placement=placement,
                           correct=bool(checksum and checksum == expected and row["status"] == "ok"))
                ledger.append(row)
                atomic_write_json(args.root / "ledger.json", ledger)
                print(json.dumps({k: row[k] for k in ("block", "background", "configuration", "correct")}), flush=True)
                if not row["correct"] or row["trace"]["status"] != "ok":
                    raise RuntimeError("Invalid mechanism observation, raw evidence retained")
    atomic_write_json(args.root / "complete.json", {"complete": True, "observations": len(ledger)})


if __name__ == "__main__":
    with managed_signals():
        main()
