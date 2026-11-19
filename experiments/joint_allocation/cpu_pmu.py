"""Measure Arm refill and memory-stall events in separately schedulable groups."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import shutil
import signal
import subprocess
import time

from experiments.joint_allocation.cpu_followup import GUIDE, background, target, useful
from perfrunbench.contention.collector import collect, host_identity
from perfrunbench.contention.signals import parse_stat
from perfrunbench.recommendation.schemas import atomic_write_json, file_sha256

PLANS = {'refill': ['instructions:u', 'r17:u'], 'stall': ['cycles:u', 'r4005:u']}
SHAPES = [(64, 16), (512, 16), (128, 64)]
CONDITIONS = ('idle', 'same_compute', 'other_compute', 'other_cache', 'other_stream')


def main(root: Path, output: Path, deadline: float) -> None:
    identity = host_identity()
    if os.geteuid() or identity['machine'] != 'aarch64' or identity['cpu'].get('CPU part') != '0xd40':
        raise RuntimeError('The matched counter study requires root on the dedicated Neoverse V1 host')
    output.mkdir(parents=True, exist_ok=False)
    atomic_write_json(output / 'protocol.json', {
        'identity': identity, 'counter_plans': PLANS, 'overhead_shapes': SHAPES,
        'blocks': 3, 'seed': 20261118, 'conditions': CONDITIONS, 'threads': [8, 16],
        'definition_source': GUIDE, 'minimum_running_percent': 90,
        'source_sha256': file_sha256(Path(__file__)),
        'collector_sha256': file_sha256(Path(__file__).parents[2] / 'perfrunbench/contention/collector.py'),
        'model_sha256': file_sha256(root / 'qwen2.5-7b-instruct-q4_k_m.gguf'),
        'bench_sha256': file_sha256(root / 'bin/llama-bench'),
        'scope': 'Cache refills and memory-related stalls are measured in different executions. Counter and trace intervals include process setup and warmup.',
        'reason_for_separate_passes': 'Two verified grouped pairs avoid unsupported simultaneous groups and low-coverage multiplexing.'})
    probes = {}
    for name, events in PLANS.items():
        proc = subprocess.run(['taskset', '-c', '8-15', 'perf', 'stat', '--no-big-num', '-x', ';',
            '-e', '{' + ','.join(events) + '}', '--', 'python3', '-c', 'sum(i*i for i in range(200000))'],
            capture_output=True, text=True, timeout=30)
        probes[name] = {'return_code': proc.returncode, 'raw': proc.stderr, 'counters': parse_stat(proc.stderr)}
    atomic_write_json(output / 'event-probes.json', probes)
    if any(p['return_code'] or any(p['counters'].get(e, {}).get('status') != 'ok' for e in PLANS[name])
           for name, p in probes.items()):
        raise RuntimeError('At least one pre-registered event group did not pass the pinned capability probe')
    preflight = subprocess.run(target(root, 8), capture_output=True, text=True, timeout=180)
    (output / 'bench-preflight.stdout').write_text(preflight.stdout)
    (output / 'bench-preflight.stderr').write_text(preflight.stderr)
    if preflight.returncode:
        raise RuntimeError('Native benchmark did not pass preflight')
    useful(preflight.stdout, (512, 16), 8)
    ledger = []
    rng = random.Random(20261118)

    def measure(directory, threads, shape, mode, plan):
        if time.time() + 240 >= deadline:
            raise TimeoutError('Archive retrieval margin reached')
        if shutil.disk_usage(root).free < 2 * 1024**3:
            raise RuntimeError('Disk space needed to preserve existing measurements')
        command = target(root, threads, shape)
        started = time.perf_counter()
        if mode == 'bare':
            process = subprocess.run(command, text=True, capture_output=True, timeout=180)
            seconds = time.perf_counter() - started
            (directory / 'stdout.txt').write_text(process.stdout)
            (directory / 'stderr.txt').write_text(process.stderr)
            result = {'status': 'ok' if process.returncode == 0 else 'execution_failed',
                      'return_code': process.returncode, 'full_call_seconds': seconds}
            if process.returncode == 0:
                result['useful'] = useful(process.stdout, shape, threads)
            return result
        result = collect(command, directory / 'runs', mode=mode, allow_system_trace=True,
                         timeout_seconds=180, counter_group=PLANS[plan], event_definition=GUIDE,
                         memory_stall_event='r4005:u' if plan == 'stall' else None)
        result['full_call_seconds'] = time.perf_counter() - started
        if result['return_code'] == 0:
            result['useful'] = useful((Path(result['run_dir']) / 'stdout.txt').read_text(), shape, threads)
        result['counter_quality_ok'] = result['return_code'] == 0 and all(result['counters'].get(event, {}).get('status') == 'ok'
                                          for event in PLANS[plan])
        return result

    def record(row):
        ledger.append(row)
        atomic_write_json(output / 'ledger.json', ledger)
        print(json.dumps({key: row.get(key) for key in
              ('kind', 'block', 'shape', 'threads', 'background', 'mode', 'plan', 'status', 'counter_quality_ok')}), flush=True)
        if row['status'] != 'ok':
            raise RuntimeError('Execution failed. The failed row and native output are retained.')

    # Each plan gets its own randomized, paired monitoring estimate. The bare
    # reference is measured in the same block as both plans.
    for block in range(3):
        trials = [(shape, mode, name) for shape in SHAPES for mode, name in
                  [('bare', None), *[(mode, name) for mode in ('counters', 'combined') for name in PLANS]]]
        rng.shuffle(trials)
        for shape, mode, plan in trials:
            directory = output / f'overhead-{block}-{shape[0]}-{shape[1]}-{mode}-{plan}'
            directory.mkdir()
            row = measure(directory, 8, shape, mode, plan)
            record(dict(row, kind='overhead', block=block, shape=shape, threads=8, mode=mode, plan=plan))
    # Each diagnostic pairing is repeated under the same workload conditions.
    # Counters are collected without tracing during these passes.
    for block in range(3):
        trials = [(condition, threads, plan) for condition in CONDITIONS
                  for threads in (8, 16) for plan in PLANS]
        rng.shuffle(trials)
        for condition, threads, plan in trials:
            directory = output / f'diagnostic-{block}-{condition}-t{threads}-{plan}'
            directory.mkdir()
            with background(root, directory, condition) as placement:
                row = measure(directory, threads, (512, 16), 'counters', plan)
            for path in directory.glob('job-*.jsonl'):
                rows = [json.loads(line) for line in path.read_text().splitlines()]
                if not rows or len({job['checksum'] for job in rows}) != 1:
                    raise ValueError(f'Background checksums invalid in {directory}')
            record(dict(row, kind='diagnostic', block=block, shape=(512, 16), threads=threads,
                        background=condition, mode='counters', plan=plan, placement=placement))
    atomic_write_json(output / 'complete.json', {'observations': len(ledger), 'complete': True})


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--deadline', type=float, required=True)
    args = parser.parse_args()

    def interrupt(signum, frame):
        raise KeyboardInterrupt(f'Received signal {signum}')

    for signum in (signal.SIGINT, signal.SIGTERM):
        signal.signal(signum, interrupt)
    main(args.root.resolve(), args.output.resolve(), args.deadline)
