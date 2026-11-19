# CLI Reference

## New-User Commands

For a local command benchmark with saved warmup and repeated runs:

```bash
perfrunbench bench --warmup 1 --runs 5 -- python app.py
perfrunbench compare results/reports/baseline.json results/reports/candidate.json
```

Use `--output` on each `bench` call to create the named JSON files used by
`compare`. `benchmark` is an alias for `bench`. Raw output and environment
details remain in each run directory. These timings describe the controller
where the command actually ran; they are not Arm target results unless that
controller is the validated target.

To assess whether the time spent tuning is recovered over repeated complete
jobs, use `payback` with observed or explicitly assumed durations:

```bash
perfrunbench payback --baseline-minutes 10 --tuned-minutes 8 --search-minutes 3 --jobs 2
```

The command reports total elapsed time, net saving, and the first job count
with strict net saving. Add `--json` for scripts. See [Tuning search cost and
payback](TUNING_PAYBACK.md) for assumptions and measurement guidance.

```bash
perfrunbench init --adapter pytorch-training --output perfrunbench.yaml
perfrunbench doctor --config perfrunbench.yaml -- python train.py
perfrunbench run --auto --config perfrunbench.yaml -- python train.py
```

`init` creates a public placeholder config. It refuses to overwrite an existing
file unless `--overwrite` is provided. `--force` remains a backward-compatible
alias.

`doctor` checks readiness without running the workload or modifying the config.
It returns exit code `0` when no check has status `fail`. Warnings remain
visible in terminal and JSON output.

```bash
perfrunbench doctor --json --config perfrunbench.yaml -- python train.py
```

Doctor check statuses:

- `pass`
- `warning`
- `fail`
- `not_available`

## Run Modes

Plain monitored run:

```bash
perfrunbench run -- python train.py
```

Tune and cache only:

```bash
perfrunbench tune --config perfrunbench.yaml -- python train.py
```

Automatically tune on cache miss or hard drift according to policy:

```bash
perfrunbench run --auto --config perfrunbench.yaml -- python train.py
```

Reuse an eligible cache match without retuning:

```bash
perfrunbench run --best --config perfrunbench.yaml -- python train.py
```

`--best` fails with an actionable missing-cache error when no eligible cache
entry exists.

## Recommendation Cache

```bash
perfrunbench cache list
perfrunbench cache show <cache-id>
perfrunbench cache invalidate <cache-id>
perfrunbench cache gc
```

Cache states:

- `exact_match`
- `soft_drift`
- `hard_drift`
- `expired`
- `revoked`
- `missing`
- `corrupt`
- `ambiguous`

## Recommendation Safety

```bash
perfrunbench recommendation show --bundle <bundle.json>
perfrunbench recommendation validate --bundle <bundle.json>
perfrunbench recommendation apply --bundle <bundle.json> --scope process --dry-run
perfrunbench recommendation apply --bundle <bundle.json> --scope process --lease-minutes 30 --canary-runs 1
perfrunbench recommendation status --bundle <bundle.json>
perfrunbench recommendation rollback --bundle <bundle.json>
```

Process-scoped apply is the default safety model. It validates the bundle,
checks environment drift, runs a canary when required, records a lease, and
rolls back on failure.

## ArmTune Commands

Inspect an Arm target:

```bash
perfrunbench arm doctor --target-config configs/armtune/target_ssh.example.json --require-production
perfrunbench arm inspect-host --target-config configs/armtune/target_ssh.example.json
```

Run a `llama-bench` baseline:

```bash
perfrunbench arm benchmark --config configs/armtune/llama_bench.example.json
```

Build and compare profiles:

```bash
perfrunbench arm build-plan --config configs/armtune/build_profiles.example.json
perfrunbench arm build-profile --config configs/armtune/build_profiles.example.json
perfrunbench arm profile-compare --config configs/armtune/profile_comparison.example.json
```

Run bounded runtime search:

```bash
perfrunbench arm optimize --config configs/armtune/llama_bench_optimize.example.json --max-candidates 12
```

Generate and verify a Performance Passport:

```bash
perfrunbench arm passport --comparison-result <profile-comparison-result.json>
perfrunbench arm verify-passport --passport <performance-passport.json>
```

## Advanced Legacy Commands

The repository also retains lower-level resource and tuning commands such as
`inspect`, `executors`, `compare-tuning`, `compare-profiles`,
`compare-budgets`, `optimize`, `optimize-performance`, `tune-system`,
`tune-runtime`, and `restore`.

Use these commands only when you need explicit low-level resource controls
instead of the golden-path `init -> doctor -> run --auto` workflow.
