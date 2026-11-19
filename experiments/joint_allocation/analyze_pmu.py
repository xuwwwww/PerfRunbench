"""Analyze the two separately scheduled PMU plans."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from experiments.joint_allocation.analyze_cpu_followup import estimate
from experiments.joint_allocation.cpu_pmu import PLANS
from perfrunbench.recommendation.schemas import atomic_write_json


def analyze(root: Path, output: Path) -> dict:
    rows = json.loads((root / 'ledger.json').read_text())
    results = {'status': 'complete' if (root / 'complete.json').exists() and len(rows) == 105 else 'incomplete',
               'thermal_and_frequency_scope': 'One cloud host, three randomized blocks. Frequency and package traffic were not held fixed.',
               'overhead': [], 'contrasts': [], 'signals': [], 'invalid': [], 'signal_issues': [], 'rows': len(rows),
               'event_plans': PLANS}
    timing = {}
    diagnostics = {}
    for row in rows:
        key = (row['kind'], row['block'], tuple(row['shape']), row['mode'], row['plan'],
               row['threads'], row.get('background'))
        if key in timing:
            raise ValueError(f'Duplicate event-plan record: {key}')
        timing[key] = row
        if row['status'] != 'ok' or 'useful' not in row:
            results['invalid'].append(key)
            continue
        plan = row['plan']
        if plan and not row.get('counter_quality_ok'):
            results['signal_issues'].append({'key': key, 'quality': row.get('counters')})
        if row['mode'] == 'combined' and row['trace']['status'] != 'ok':
            results['signal_issues'].append({'key': key, 'trace_status': row['trace']['status']})
        if row['kind'] != 'diagnostic':
            continue
        events = row['counters']
        counters = PLANS[plan]
        value = None
        if row['counter_quality_ok'] and events[counters[0]]['value'] > 0:
            value = (1000 if plan == 'refill' else 100) * events[counters[1]]['value'] / events[counters[0]]['value']
        signal = {'block': row['block'], 'threads': row['threads'], 'background': row['background'],
                  'plan': plan, 'value': value, 'unit': ('L2D refills per 1000 instructions' if plan == 'refill' else 'stall cycles per 100 CPU cycles'),
                  'kernel_seconds': row['useful']['kernel_seconds'], 'running_percent': {
                      event: events.get(event, {}).get('running_percent') for event in counters}}
        results['signals'].append(signal)
        diagnostics[row['block'], row['threads'], row['background'], plan] = signal
    for plan in PLANS:
        for mode in ('counters', 'combined'):
            full, kernel, blocks = [], [], []
            for key, row in timing.items():
                kind, block, shape, observed_mode, observed_plan, threads, bg = key
                if kind != 'overhead' or observed_mode != mode or observed_plan != plan:
                    continue
                bare = timing.get((kind, block, shape, 'bare', None, threads, bg))
                if not bare or row['status'] != 'ok' or bare['status'] != 'ok' or 'useful' not in row or 'useful' not in bare:
                    continue
                full.append(100 * (row['full_call_seconds'] / bare['full_call_seconds'] - 1))
                kernel.append(100 * (row['useful']['kernel_seconds'] / bare['useful']['kernel_seconds'] - 1))
                blocks.append(block)
            results['overhead'].append({'plan': plan, 'mode': mode,
                'full_call_percent': estimate(full, blocks), 'kernel_percent': estimate(kernel, blocks)})
        for threads in (8, 16):
            for treatment in ('same_compute', 'other_cache', 'other_stream'):
                delta, kernel_ratio = [], []
                for block in range(3):
                    baseline = diagnostics.get((block, threads, 'other_compute', plan))
                    observed = diagnostics.get((block, threads, treatment, plan))
                    if baseline is None or observed is None:
                        continue
                    if baseline['value'] is not None and observed['value'] is not None:
                        delta.append(observed['value'] - baseline['value'])
                    kernel_ratio.append(100 * (observed['kernel_seconds'] / baseline['kernel_seconds'] - 1))
                results['contrasts'].append({'plan': plan, 'threads': threads, 'treatment': treatment,
                    'reference': 'other_compute', 'signal_difference': estimate(delta),
                    'kernel_time_change_percent': estimate(kernel_ratio)})
    if results['invalid']:
        results['status'] = 'incomplete_or_invalid'
    elif results['signal_issues'] and results['status'] == 'complete':
        results['status'] = 'complete_timing_with_signal_limits'
    output.mkdir(parents=True, exist_ok=True)
    atomic_write_json(output / 'summary.json', results)
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    summary = analyze(args.root, args.output)
    print(json.dumps({key: summary[key] for key in ('status', 'rows', 'overhead', 'contrasts')}, indent=2))
