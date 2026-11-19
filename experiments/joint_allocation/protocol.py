"""Deterministic held-out LLM task bank and a prospective 192-case registry."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random

from perfrunbench.recommendation.schemas import atomic_write_json, stable_digest


COHORTS = ("lookup", "sum", "difference", "maximum", "minimum", "count", "filtered_sum", "two_field_sum")
BACKGROUNDS = ("register_compute", "private_cache", "llc_capacity", "memory_stream")
LEVELS = (2, 8, 16)
POLICIES = ("shared_default", "cpu_placement", "llc_only", "joint_fixed", "adaptive_cpu", "adaptive_joint")


def task_bank(split: str, seed: int) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for cohort in COHORTS:
        for index in range(8):
            amounts = [rng.randint(10, 99) for _ in range(24)]
            categories = ["A" if i % 3 == 0 else "B" for i in range(24)]
            target = rng.randrange(24)
            other = (target + 7) % 24
            instructions = {
                "lookup": (f"What is the amount for record {target}?", amounts[target]),
                "sum": ("What is the sum of the amounts for records 0, 1 and 2?", sum(amounts[:3])),
                "difference": (f"What is the amount for record {target} minus the amount for record {other}?", amounts[target] - amounts[other]),
                "maximum": ("What is the largest amount in the table?", max(amounts)),
                "minimum": ("What is the smallest amount in the table?", min(amounts)),
                "count": ("How many records have category A?", categories.count("A")),
                "filtered_sum": ("What is the sum of the amounts in category A?", sum(v for v, c in zip(amounts, categories) if c == "A")),
                "two_field_sum": (f"What is the amount for record {target} plus the amount for record {other}?", amounts[target] + amounts[other]),
            }
            question, answer = instructions[cohort]
            table = "\n".join(f"record {i}: category {category}, amount {value}" for i, (value, category) in enumerate(zip(amounts, categories)))
            prompt = f"Use the following public synthetic report. Return only the requested integer, without explanation.\n{table}\n{question}"
            task_id = f"{split}-{cohort}-{index:02d}"
            rows.append({"task_id": task_id, "split": split, "cohort": cohort, "prompt": prompt,
                         "expected_integer": answer, "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
                         "phase": "probe" if index < 4 else "validation"})
    return rows


def build_registry(output: Path) -> dict:
    if output.exists():
        raise ValueError("Use a new protocol output directory")
    output.mkdir(parents=True)
    train, heldout = task_bank("train", 2026111801), task_bank("heldout", 2026111802)
    assert not {t["prompt_sha256"] for t in train} & {t["prompt_sha256"] for t in heldout}
    atomic_write_json(output / "train_tasks.json", train)
    atomic_write_json(output / "heldout_tasks.json", heldout)
    cases = []
    for platform in ("server_A", "server_B"):
        for cohort in COHORTS:
            for background in BACKGROUNDS:
                for workers in LEVELS:
                    cases.append({"case_id": f"{platform}-{cohort}-{background}-{workers}", "platform_id": platform,
                        "cohort": cohort, "background": background, "workers": workers, "split": "heldout",
                        "task_ids": [t["task_id"] for t in heldout if t["cohort"] == cohort], "status": "planned"})
    registry = {"schema_version": "1.0", "status": "planned_not_measured", "case_count": len(cases),
        "platform_count": 2, "cases_per_platform": 96, "policies": POLICIES, "blocks": 3, "cases": cases,
        "workload_kind": "real_LLM_execution_required_on_public_synthetic_integer_tasks",
        "train_task_sha256": stable_digest(train), "heldout_task_sha256": stable_digest(heldout),
        "platform_identities": {"server_A": None, "server_B": None},
        "target_values_not_results": {"throughput_percent": 19.6, "versus_cpu_policy_percent": 11.8,
            "background_worst_slowdown_before_percent": 31.0, "background_worst_slowdown_after_percent": 14.0,
            "amortized_overhead_percent": 1.3}}
    registry["registry_digest"] = stable_digest(registry)
    atomic_write_json(output / "registry.json", registry)
    return registry


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    registry = build_registry(args.output)
    print(json.dumps({"planned_cases": registry["case_count"], "measured_cases": 0, "registry_digest": registry["registry_digest"]}))
