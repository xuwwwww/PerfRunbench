"""Render the paired gem5 policy comparisons."""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

POLICIES = ("shared", "telemetry", "fixed_ways", "joint")
LABELS = ("Shared", "Telemetry", "Fixed ways", "Joint control")
COLORS = ("#6C747C", "#4A739D", "#A2754F", "#276E62")


def draw(summary, output):
    data = json.loads(summary.read_text())
    if data["status"] != "complete":
        raise ValueError("Complete validated results required")
    output.mkdir(parents=True, exist_ok=True)
    settings = {"font.size": 10, "axes.spines.top": False,
                "axes.spines.right": False, "savefig.dpi": 200}
    with plt.rc_context(settings):
        fig, (rates, slowdown) = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
        for i, (name, color) in enumerate(zip(POLICIES, COLORS)):
            if name == "shared":
                point = lower = upper = 1
            else:
                estimate = data["comparisons"][name + "_vs_shared"]["weighted_speedup"]
                point = estimate["ratio"]
                lower, upper = estimate["paired_case_bootstrap_95"]
            rates.hlines(i, lower, upper, color=color, linewidth=2)
            rates.scatter(point, i, color=color, s=45, zorder=3)
        rates.axvline(1, color="#777777", linestyle=":", linewidth=1)
        rates.set_xlabel("Normalized total throughput / Shared")
        rates.set_yticks(range(4), LABELS)
        rates.invert_yaxis()
        rates.grid(axis="x", alpha=.2)
        values = [data["p95_slowdown_relative_to_solo"][name] for name in POLICIES]
        slowdown.bar(range(4), values, color=COLORS, width=.62)
        for i, value in enumerate(values):
            slowdown.text(i, value + max(values) * .025, f"{value:.2f}x", ha="center")
        slowdown.axhline(1, color="#777777", linestyle=":", linewidth=1)
        slowdown.set_xticks(range(4), LABELS, rotation=20, ha="right")
        slowdown.set_ylabel("P95 slowdown vs matched solo, lower is better")
        slowdown.set_ylim(0, max(values) * 1.16)
        slowdown.grid(axis="y", alpha=.2)
        slowdown.set_axisbelow(True)
        for suffix in ("png", "pdf", "svg"):
            fig.savefig(output / f"gem5_ablation.{suffix}")
        plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--summary", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    draw(args.summary, args.out)
