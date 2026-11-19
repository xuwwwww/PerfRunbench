"""Show separate scheduling, synchronization, and Arm PMU measurements."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

CONDITIONS = ('idle', 'same_compute', 'other_compute', 'other_cache', 'other_stream')
LABELS = ('Idle', 'Compute\nsame CPUs', 'Compute\nother CPUs', 'Random reads\nother CPUs', 'Streaming\nother CPUs')


def plot(trace_summary: Path, pmu_summary: Path, output: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    trace = json.loads(trace_summary.read_text())
    pmu = json.loads(pmu_summary.read_text())
    signals = [
        (trace['diagnostics'], 'queue_fraction', 100, 'Runnable wait (%)'),
        (trace['diagnostics'], 'futex_sleep_fraction', 100, 'Observed futex sleep (%)'),
        ([row for row in pmu['signals'] if row['plan'] == 'refill'], 'value', 1, 'L2 data refills / 1,000 instructions'),
        ([row for row in pmu['signals'] if row['plan'] == 'stall'], 'value', 1, 'Memory stall cycles / 100 cycles'),
    ]
    output.mkdir(parents=True, exist_ok=True)
    style = {'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 200}
    with plt.rc_context(style):
        fig, axes = plt.subplots(2, 2, figsize=(10, 6.1), layout='constrained')
        for axis, (rows, field, scale, ylabel) in zip(axes.flat, signals):
            for threads, offset, color in [(8, -.1, '#276D62'), (16, .1, '#476C9B')]:
                for index, condition in enumerate(CONDITIONS):
                    values = [scale * row[field] for row in rows if row['background'] == condition
                              and row['threads'] == threads and row[field] is not None]
                    if not values:
                        continue
                    center = mean(values)
                    axis.errorbar(index + offset, center, yerr=[[center-min(values)], [max(values)-center]],
                                  fmt='o', color=color, capsize=3, lw=1.5, ms=5,
                                  label=f'{threads} threads' if index == 0 else None)
            axis.set_ylabel(ylabel)
            axis.set_xticks(range(len(CONDITIONS)), LABELS)
            axis.set_ylim(bottom=-.02 * axis.get_ylim()[1])
            axis.set_axisbelow(True)
            axis.yaxis.set_major_locator(MaxNLocator(nbins=5))
            axis.grid(axis='y', alpha=.2)
        axes[0, 0].legend(loc='upper right', frameon=False, ncols=2)
        for suffix in ('png', 'pdf', 'svg'):
            fig.savefig(output / f'c7g_mechanisms.{suffix}')
        plt.close(fig)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--trace', type=Path, required=True)
    parser.add_argument('--pmu', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    plot(args.trace, args.pmu, args.output)
