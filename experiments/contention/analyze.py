"""Offline audit and descriptive analysis of a completed synthetic campaign."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import random
from statistics import median

from perfrunbench.recommendation.schemas import atomic_write_json, stable_digest


def geomean(values: list[float]) -> float:
    return math.exp(sum(math.log(v) for v in values) / len(values))


def interval(values: list[float]) -> list[float]:
    rng = random.Random(20261117)
    samples = sorted(geomean(rng.choices(values, k=len(values))) for _ in range(4000))
    return [samples[100], samples[3899]]


def analyze(root: Path, output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    complete = json.loads((root / "complete.json").read_text())
    ledger = json.loads((root / "ledger.json").read_text())
    decisions = json.loads((root / "decisions.json").read_text())
    model = json.loads((root / "selector_frozen.json").read_text())
    protocol = json.loads((root / "protocol.json").read_text())
    assert complete["complete"] and len(decisions) == 36
    assert model["model_digest"] == stable_digest({k: v for k, v in model.items() if k != "model_digest"})
    assert complete["model_digest"] == model["model_digest"]
    training_ids = {row["workload_id"] for row in ledger if row["stage"] == "train"}
    heldout_ids = {row["workload_id"] for row in decisions}
    assert not training_ids & heldout_ids and heldout_ids == set(model["heldout_ids"])
    assert all(row["correct"] for row in ledger)
    cases = []
    for decision in decisions:
        key = decision["workload_id"]
        rows = [r for r in ledger if r["stage"] == "heldout" and r["workload_id"] == key]
        times = {}
        for name in ("default", "active", "passive"):
            selected = [r for r in rows if r["configuration"] == name]
            assert len(selected) == 3 and {r["block"] for r in selected} == {0, 1, 2}
            times[name] = median(r["seconds"] for r in selected)
        chosen = decision["decision"]["configuration"]
        cost = decision["probe_seconds"] + decision["decision_seconds"]
        horizon = protocol["expected_executions"]
        cases.append({"workload_id": key, "selected": chosen, "reason": decision["decision"]["reason"],
            "default_seconds": times["default"], "selected_seconds": times[chosen],
            "static_seconds": times[decision["static"]], "probe_seconds": cost,
            "gross_speedup": times["default"] / times[chosen],
            "net_speedup": times["default"] / (times[chosen] + cost / horizon),
            "static_speedup": times["default"] / times[decision["static"]],
            "selector_vs_static_gross": times[decision["static"]] / times[chosen],
            "selector_vs_static_net": times[decision["static"]] / (times[chosen] + cost / horizon)})
    with (output / "heldout.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(cases[0]))
        writer.writeheader()
        writer.writerows(cases)
    overhead = []
    for row in ledger:
        if row["stage"] != "overhead" or row["mode"] == "off":
            continue
        base = next(r for r in ledger if r["stage"] == "overhead" and r["mode"] == "off" and
                    r["workload_id"] == row["workload_id"] and r["block"] == row["block"])
        overhead.append({"workload_id": row["workload_id"], "block": row["block"], "mode": row["mode"],
            "target_percent": 100 * (row["useful"]["seconds"] / base["useful"]["seconds"] - 1),
            "execution_percent": 100 * (row["seconds"] / base["seconds"] - 1),
            "full_collection_percent": 100 * (row["collection_seconds"] / base["collection_seconds"] - 1)})
    with (output / "overhead.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(overhead[0]))
        writer.writeheader()
        writer.writerows(overhead)
    monitoring = {}
    for mode in ("counters", "trace", "combined"):
        subset = [r for r in overhead if r["mode"] == mode]
        monitoring[mode] = {"paired_trials": len(subset)}
        for field in ("target_percent", "execution_percent", "full_collection_percent"):
            values = sorted(r[field] for r in subset)
            monitoring[mode][field] = {"median": median(values), "p95": values[math.ceil(.95 * len(values)) - 1],
                                       "min": min(values), "max": max(values)}
    metrics = {}
    for field in ("gross_speedup", "net_speedup", "static_speedup", "selector_vs_static_gross", "selector_vs_static_net"):
        values = [r[field] for r in cases]
        metrics[field] = {"geomean": geomean(values), "scenario_bootstrap_95": interval(values),
                          "minimum": min(values), "maximum": max(values),
                          "improved_over_3_percent": sum(v > 1.03 for v in values),
                          "regressed_over_3_percent": sum(v < 1 / 1.03 for v in values)}
    mechanism = {}
    for bg in protocol["backgrounds"]:
        rows = [r for r in ledger if r["stage"] == "train_probe" and r["background"] == bg and r["size_kib"] == 1024]
        assert len(rows) == 1
        mechanism[bg] = {"features": rows[0]["features"], "trace": rows[0]["trace"],
                         "kernel_seconds": rows[0]["useful"]["seconds"]}
    result = {"evidence_kind": protocol["evidence_kind"], "scenario_count": 36, "application_family_count": 1,
        "metrics": metrics, "monitoring": monitoring, "mechanism_single_probe_illustration": mechanism,
        "correctness_rows": len(ledger), "model_digest": model["model_digest"],
        "nondefault_selections": sum(r["selected"] != "default" for r in cases),
        "missing_signal_fallbacks": sum(r["reason"] == "missing_or_invalid_signals" for r in cases),
        "identity": protocol["identity"], "expected_executions": protocol["expected_executions"]}
    result["training_collection_seconds"] = sum(r["collection_seconds"] for r in ledger if r["stage"] in {"train", "train_probe"})
    result["timing_limitation"] = "Campaign v1 collection cost starts after initial run metadata creation. Net results exclude this setup and training. They are partial-cost estimates."
    atomic_write_json(output / "summary.json", result)
    lines = ["# Contention validation results", "", f"Evidence: {protocol['evidence_kind']}", "",
        "36 held-out working-set/background scenarios from one synthetic OpenMP kernel. Three repeats per candidate.",
        "No LLM or Arm production result is established. The capacity rule equals default in this fixed two-thread design.", "",
        "Timing audit: campaign v1 starts its collection clock after run metadata creation. Cost estimates exclude that setup and the final JSON write. The current collector fixes this for future campaigns. No historical timing was backfilled.", "",
        "## Selector", "", "| Metric | Geometric speedup | Descriptive scenario bootstrap 95% interval |", "|---|---:|---:|"]
    for name, item in metrics.items():
        low, high = item["scenario_bootstrap_95"]
        lines.append(f"| {name} | {item['geomean']:.4f}x | {low:.4f} to {high:.4f}x |")
    lines += ["", "Net speedup charges the recorded decision probe once per 100 declared executions. This is a partial-cost estimate. Training and initial metadata are not charged.",
              "The bootstrap describes transfer across this finite scenario grid. It does not estimate general application or machine population performance.",
              "", "## Monitoring overhead", "", "| Mode | Target median | Execution plus decode median | Execution plus decode p95 |", "|---|---:|---:|---:|"]
    for name, item in monitoring.items():
        lines.append(f"| {name} | {item['target_percent']['median']:.2f}% | {item['full_collection_percent']['median']:.2f}% | {item['full_collection_percent']['p95']:.2f}% |")
    lines += ["", "Target time excludes collector startup and decoding. The other timing includes these costs, but excludes initial metadata creation. All paths retain base psutil polling.",
              "Each mode has 30 paired trials over six size/background cases and five blocks. Individual negative overhead estimates reflect run variability.",
              "", "## Interpretation", "", "Mechanism illustrations use one combined default probe per size/background. They need repeated paired controls for a statistical mechanism claim.",
              "Scheduling and memory-pressure signals may change together. Other-core cache/streaming loads also change bandwidth, package power and frequency.",
              "A high cache miss count alone does not establish stall time. The architecture-specific stall event is retained independently.",
              "Futex sleep measures observed sleeping intervals inside a futex wait, not all synchronization overhead. Active spinning remains on-CPU.",
              "", "## Evidence", "", "- `../campaign1/protocol.json`: frozen workload and measurement module digests",
              "- `../campaign1/selector_frozen.json`: training examples, candidates, model digest and holdout IDs",
              "- `../campaign1/decisions.json`: decisions made before candidate evaluation",
              "- `../campaign1/ledger.json`: all probes, timings and correctness checks",
              "- `../campaign1/runs/`: raw counters, traces, stdout, stderr and execution manifests",
              "- `heldout.csv`, `overhead.csv`, `summary.json`: reproducible derived results", ""]
    (output / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    return result


def plots(output: Path) -> None:
    import matplotlib.pyplot as plt
    result = json.loads((output / "summary.json").read_text())
    with (output / "heldout.csv").open() as handle:
        rows = list(csv.DictReader(handle))
    rows.sort(key=lambda r: r["workload_id"])
    fig, ax = plt.subplots(figsize=(10, 3.8))
    ax.plot(range(1, 37), [float(r["gross_speedup"]) for r in rows], "o", color="#247869", label="Selector, execution only")
    ax.plot(range(1, 37), [float(r["net_speedup"]) for r in rows], ".", color="#B47739", label="Selector, probe charged over 100 uses")
    ax.axhline(1, color="#333333", lw=.8)
    ax.set(xlabel="Held-out scenario (sorted ID, one kernel family)", ylabel="Speedup versus default")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    fig.savefig(output / "heldout.png", dpi=180)
    fig.savefig(output / "heldout.pdf")
    plt.close(fig)
    metrics = result["mechanism_single_probe_illustration"]
    names = list(metrics)
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
    for ax, key, label in zip(axes, ("runqueue_fraction", "cache_misses_per_ki", "memory_stall_cycles_fraction"),
            ("Observed runnable wait fraction", "Cache misses / 1,000 instructions", "L3-miss stall cycles / cycles")):
        ax.bar(range(len(names)), [metrics[n]["features"][key] for n in names], color="#398B79")
        ax.set_xticks(range(len(names)), [n.replace("_", "\n") for n in names], fontsize=7)
        ax.set_ylabel(label)
    fig.suptitle("1 MiB working set: single-probe illustration, not a repeated mechanism estimate", fontsize=10)
    fig.tight_layout()
    fig.savefig(output / "mechanisms.png", dpi=180)
    fig.savefig(output / "mechanisms.pdf")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--plots", action="store_true")
    args = parser.parse_args()
    analyze(args.root, args.output)
    if args.plots:
        plots(args.output)
