# Getting started

PerfRunbench has three common paths: measure a local command, tune a local
workload, or control a real Arm64 Linux inference target. Start with the first
path to learn where runs and reports go.

## Install from this checkout

Python 3.10 or newer is required. Run these commands from the repository root.

```bash
python -m pip install -e .
perfrunbench --help
perfrunbench guide
```

For a separate environment on Windows, create a venv first:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
.\.venv\Scripts\perfrunbench.exe guide
```

The core install only requires `psutil`. PyTorch, ONNX, and model workloads
need their optional dependencies and their own runtime setup.

## 1. Measure a command

```bash
perfrunbench bench --warmup 1 --runs 5 -- python -c "sum(range(1000000))"
```

The example is only a CLI smoke workload. Replace everything after `--` with
the executable and arguments you want to measure. Pass an argv command, not a
shell pipeline. Warmup runs are saved but excluded from statistics. The command
records each trial's stdout, stderr, resource summary, environment, Git
snapshot, and run manifest under `.autotuneai/runs/<run_id>/`. The aggregate
JSON is written under `results/reports/benchmark_<timestamp>.json`.

To choose the result path and compare two saved measurements:

```bash
perfrunbench bench --warmup 2 --runs 7 --output results/reports/baseline.json -- python app.py
perfrunbench bench --warmup 2 --runs 7 --output results/reports/candidate.json -- python app.py
perfrunbench compare results/reports/baseline.json results/reports/candidate.json
```

`compare` reports median wall time and a descriptive ratio. It does not claim
statistical significance. Keep the workload, inputs, and system conditions
comparable. Very short commands include process startup and monitoring effects;
use a longer representative workload when evaluating runtime tuning.

To check whether search time is recovered over repeated **complete** jobs:

```bash
perfrunbench payback --baseline-minutes 10 --tuned-minutes 8 --search-minutes 3 --jobs 2
```

This example saves 2 minutes per job, spends 3 minutes finding and confirming a
setting, and first has a net saving after two comparable jobs. Include warm-up,
failed candidates, confirmation, and application in search time. The result is
a scenario, not a prediction that a future workload will maintain the same
speed. Recheck the setting when target, input, model, or runtime changes.

## 2. Tune a local workload

```bash
perfrunbench doctor --config configs/examples/auto_command.yaml -- python app.py
perfrunbench run --auto --preset quick -- python app.py
```

`doctor` checks readiness without running the workload. `run --auto` performs
bounded candidate tuning and can reuse a compatible cached recommendation.
It uses process-scoped settings by default. `perfrunbench run -- python app.py`
is the plain monitored run. Use `perfrunbench cache list` to inspect saved
recommendations. See [CLI Reference](CLI_REFERENCE.md) for adapters and flags.

## 3. Work with an Arm inference target

```bash
perfrunbench init --adapter llama-bench --target ssh --output .autotuneai/my-inference-project
perfrunbench guide --project .autotuneai/my-inference-project
perfrunbench doctor --target-config .autotuneai/my-inference-project/target.json --require-production --summary
```

The generated files contain placeholders. Fill the private target and workload
paths before any benchmark. A Windows or x86 controller can orchestrate an
Arm run, but production Arm results require a real Linux Arm64 target. The
`inference` namespace is the recommended entry; `arm` is retained for older
automation. See the [ArmTune user guide](armtune/USER_GUIDE.md).

## Repository layout

| Path | Purpose |
| --- | --- |
| `perfrunbench/` | Python implementation, including generic execution and `arm_tune/` inference logic. |
| `autotune/` | Small compatibility package for older imports and module invocations. |
| `configs/` | Public starter configurations; private target files belong outside tracked source. |
| `examples/` | Runnable example workloads and fixtures. |
| `tests/` | Automated local and fixture tests. |
| `docs/` | Guides, methods, architecture, and historical evidence. |
| `.autotuneai/` | Ignored local run state and private configurations retained for compatibility. |
| `results/` | Generated reports and data; most outputs are Git ignored. |

`autotuneai` remains an alias for the new `perfrunbench` executable. The
`.autotuneai` runtime directory is retained so existing local run IDs,
recommendations, and private configuration remain readable.
