"""Analyze repeated controls and full-call overhead, retaining negative results."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import random
from statistics import mean, median

from perfrunbench.recommendation.schemas import atomic_write_json


def paired_interval(values: list[float]) -> list[float]:
    rng = random.Random(20261120)
    estimates = sorted(mean(rng.choices(values, k=len(values))) for _ in range(4000))
    return [estimates[100], estimates[3899]]


def analyze(root: Path, output: Path) -> dict:
    output.mkdir(parents=True, exist_ok=True)
    mechanism = json.loads((root / "mechanisms1/ledger.json").read_text())
    overhead = json.loads((root / "overhead_complete1/ledger.json").read_text())
    assert json.loads((root / "mechanisms1/complete.json").read_text())["complete"]
    assert json.loads((root / "overhead_complete1/complete.json").read_text())["complete"]
    assert len(mechanism) == 50 and len(overhead) == 90
    assert all(r["correct"] for r in mechanism + overhead)
    assert all(r["trace"]["status"] == "ok" for r in mechanism)
    grouped = []
    for profile in ("default", "passive"):
        for bg in ("idle", "same_compute", "other_compute", "other_cache", "other_stream"):
            subset = [r for r in mechanism if r["configuration"] == profile and r["background"] == bg]
            assert len(subset) == 5
            item = {"configuration": profile, "background": bg, "observations": len(subset)}
            for key in ("runqueue_fraction", "futex_sleep_fraction", "cache_misses_per_ki", "memory_stall_cycles_fraction"):
                values = [r["features"][key] for r in subset]
                assert all(value is not None for value in values)
                item[key] = median(values)
            item["target_seconds"] = median(r["useful"]["seconds"] for r in subset)
            grouped.append(item)
    contrasts = []
    for profile in ("default", "passive"):
        for a, b in (("same_compute", "other_compute"), ("other_cache", "other_compute"), ("other_stream", "other_compute")):
            for feature in ("runqueue_fraction", "futex_sleep_fraction", "cache_misses_per_ki", "memory_stall_cycles_fraction"):
                deltas = []
                for block in range(5):
                    left = next(r for r in mechanism if r["configuration"] == profile and r["background"] == a and r["block"] == block)
                    right = next(r for r in mechanism if r["configuration"] == profile and r["background"] == b and r["block"] == block)
                    deltas.append(left["features"][feature] - right["features"][feature])
                contrasts.append({"configuration": profile, "contrast": f"{a} minus {b}", "feature": feature,
                                  "mean_paired_delta": mean(deltas), "descriptive_block_bootstrap_95": paired_interval(deltas)})
    # A separate synchronization intervention at each background.
    for bg in ("idle", "same_compute", "other_compute", "other_cache", "other_stream"):
        deltas = []
        for block in range(5):
            values = {r["configuration"]: r["features"]["futex_sleep_fraction"] for r in mechanism
                      if r["background"] == bg and r["block"] == block}
            deltas.append(values["passive"] - values["default"])
        contrasts.append({"background": bg, "contrast": "passive minus default", "feature": "futex_sleep_fraction",
                          "mean_paired_delta": mean(deltas), "descriptive_block_bootstrap_95": paired_interval(deltas)})
    costs = []
    for row in overhead:
        if row["mode"] == "bare":
            continue
        base = next(r for r in overhead if r["mode"] == "bare" and r["size_kib"] == row["size_kib"]
                    and r["background"] == row["background"] and r["block"] == row["block"])
        costs.append({"mode": row["mode"], "size_kib": row["size_kib"], "background": row["background"], "block": row["block"],
            "target_percent": 100 * (row["useful"]["seconds"] / base["useful"]["seconds"] - 1),
            "full_call_percent": 100 * (row["full_call_seconds"] / base["full_call_seconds"] - 1),
            "full_call_seconds": row["full_call_seconds"], "bare_seconds": base["full_call_seconds"]})
    monitoring = {}
    for mode in ("off", "counters", "trace", "combined"):
        subset = [r for r in costs if r["mode"] == mode]
        monitoring[mode] = {"paired_observations": len(subset)}
        for feature in ("target_percent", "full_call_percent"):
            values = sorted(r[feature] for r in subset)
            monitoring[mode][feature] = {"median": median(values), "minimum": min(values), "maximum": max(values),
                                        "descriptive_mean_bootstrap_95": paired_interval(values)}
    for name, rows in (("mechanism_controls", grouped), ("full_overhead", costs)):
        with (output / f"{name}.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    result = {"mechanism_controls": grouped, "paired_contrasts": contrasts, "full_monitoring_cost": monitoring,
              "scope": "Single synthetic kernel, one Intel x86 host, five mechanism blocks, three overhead blocks"}
    atomic_write_json(output / "followup_summary.json", result)
    lines = ["# Repeated mechanism controls and complete monitoring cost", "", result["scope"], "",
        "## Mechanism observations", "", "| Policy | Background | Runnable wait | Futex sleep | Cache misses / ki | L3-miss stall cycles | Kernel seconds |",
        "|---|---|---:|---:|---:|---:|---:|"]
    for row in grouped:
        lines.append(f"| {row['configuration']} | {row['background']} | {100*row['runqueue_fraction']:.2f}% | {100*row['futex_sleep_fraction']:.2f}% | {row['cache_misses_per_ki']:.3f} | {100*row['memory_stall_cycles_fraction']:.2f}% | {row['target_seconds']:.4f} |")
    lines += ["", "Fractions normalize covered CPU, queue and futex-sleep intervals. They are not whole-program wall accounting.",
        "Each row is the median of five randomized blocks. Paired contrast deltas and descriptive bootstrap intervals are in `followup_summary.json`.",
        "", "## Complete monitoring cost versus bare execution", "",
        "| Mode | Paired observations | Kernel median overhead | Full-call median overhead | Full-call maximum |", "|---|---:|---:|---:|---:|"]
    for mode, row in monitoring.items():
        lines.append(f"| {mode} | {row['paired_observations']} | {row['target_percent']['median']:.2f}% | {row['full_call_percent']['median']:.2f}% | {row['full_call_percent']['maximum']:.2f}% |")
    lines += ["", "Full-call cost includes metadata setup, execution, trace drain, decoding, output parsing and result writes. The bare path launches the same native target with no framework monitor.",
              "The 'off' path still includes PerfRunbench's base runner and psutil polling. This is why off is not zero overhead against bare execution.",
              "Medians pool six size/background cases and three paired blocks. Negative paired values reflect temporal variation, not a proof that monitoring accelerates work.",
              "", "## Identification limits", "", "Cache sweep and stream controls share one LLC and memory controller. They do not isolate cache capacity from DRAM bandwidth.",
              "L3-miss stalls count execution stalls while a demand miss is outstanding. They are not an exclusive attribution of every stalled cycle to DRAM.",
              "Generic cache misses include speculative and prefetch traffic on this Intel mapping. Misses per instruction are a diagnostic, not a program load-miss probability.",
              "Desktop services, frequency changes and SMT siblings remain uncontrolled. These are calibration results, not LLM or Arm production evidence.", ""]
    (output / "FOLLOWUP_RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    return result


def plots(output: Path) -> None:
    import matplotlib.pyplot as plt
    summary = json.loads((output / "followup_summary.json").read_text())
    names = ["idle", "same_compute", "other_compute", "other_cache", "other_stream"]
    fig, axes = plt.subplots(2, 2, figsize=(10, 6))
    for ax, feature, label, scale in zip(axes.flat,
            ("runqueue_fraction", "futex_sleep_fraction", "cache_misses_per_ki", "memory_stall_cycles_fraction"),
            ("Runnable wait (% of covered intervals)", "Futex sleep (% of covered intervals)",
             "Cache misses / 1,000 instructions", "L3-miss stall cycles / cycles (%)"), (100, 100, 1, 100)):
        for offset, profile, color in ((-.18, "default", "#247869"), (.18, "passive", "#B47739")):
            rows = {r["background"]: r for r in summary["mechanism_controls"] if r["configuration"] == profile}
            ax.bar([i + offset for i in range(5)], [rows[name][feature] * scale for name in names],
                   width=.35, color=color, label=profile.capitalize())
        ax.set_xticks(range(5), [name.replace("_", "\n") for name in names], fontsize=8)
        ax.set_ylabel(label, fontsize=9)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("Repeated mechanism controls: 1 MiB synthetic kernel, medians of five randomized blocks", fontsize=10)
    fig.tight_layout()
    fig.savefig(output / "mechanisms_repeated.png", dpi=180)
    fig.savefig(output / "mechanisms_repeated.pdf")
    plt.close(fig)
    rows = summary["full_monitoring_cost"]
    modes = list(rows)
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.5))
    for ax, feature, label, color in zip(axes, ("target_percent", "full_call_percent"),
            ("Kernel-internal overhead (%)", "Complete call overhead (%)"), ("#247869", "#B47739")):
        ax.bar(modes, [rows[name][feature]["median"] for name in modes], color=color)
        ax.axhline(0, color="#333333", lw=.7)
        ax.set_ylabel(label)
    fig.suptitle("Versus bare execution: medians of 18 matched pairs per monitoring mode", fontsize=10)
    fig.tight_layout()
    fig.savefig(output / "monitoring_overhead.png", dpi=180)
    fig.savefig(output / "monitoring_overhead.pdf")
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
