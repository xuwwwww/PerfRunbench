# Golden-Path CLI

PerfRunbench's default command workflow is:

```bash
perfrunbench run --auto --config perfrunbench.yaml -- python train.py
```

The command after `--` is preserved as an argv list. PerfRunbench does not
concatenate it into a shell string and does not use `shell=True` for the
golden-path launcher.

Executable paths are preserved for launch. This matters for Python virtualenvs:
an argv entry such as `.venv/bin/python` remains the virtualenv executable in
RecommendationBundle launch specs instead of being resolved to the underlying
system interpreter.

## Commands

```bash
perfrunbench init --adapter pytorch-training --output perfrunbench.yaml
perfrunbench doctor --config perfrunbench.yaml -- python train.py
perfrunbench run -- python train.py
perfrunbench tune --config perfrunbench.yaml -- python train.py
perfrunbench run --best --config perfrunbench.yaml -- python train.py
perfrunbench run --auto --config perfrunbench.yaml -- python train.py
```

- `init` writes a public adapter config and refuses to overwrite an existing
  output unless `--overwrite` is provided. `--force` remains a backward-
  compatible alias.
- `doctor` checks config schema, command resolution, identity-file digests,
  metric/progress contracts, bounded training-slice controls, cache/artifact
  writability, process-scoped apply support, local CPU/memory/disk guards, and
  optional adapter dependencies. It does not run the workload, tune, apply, or
  modify the user config.
- `run --` is the plain monitored wrapper. It launches the command with the
  existing resource runner and does not consult the recommendation cache unless
  an explicit recommendation mode is requested.
- `tune` validates the workload identity, runs bounded candidates, performs
  paired confirmation, writes a Performance Passport, writes a
  RecommendationBundle when the statistical guard passes, and inserts the
  eligible bundle into the recommendation cache.
- `run --best` requires an eligible cache entry. It validates the bundle and
  environment fingerprint, runs a canary, launches the workload with the
  selected process-scoped environment, and rolls back the apply lease.
- `run --auto` performs cache lookup and policy evaluation before choosing
  reuse, canary, or retune.

First-run `run --auto` behavior:

- cache state `missing` with policy `on_hard_drift_or_missing` triggers a
  bounded tuning run.
- if tuning produces an eligible RecommendationBundle, the command is launched
  with the selected process-scoped configuration.
- if tuning is inconclusive, failed, or only produces fixture/non-applyable
  evidence, `run --auto` fails explicitly instead of silently applying a
  candidate.

Reuse behavior:

- `exact_match` reuses the cached bundle without retuning.
- `soft_drift` may reuse the cached bundle depending on policy and canary.
- `hard_drift`, `expired`, `revoked`, `corrupt`, and `ambiguous` states are
  reported explicitly and do not silently retune unless policy permits it.

## Config

Top-level structures are versioned with `schema_version: "1.0"`. JSON is the
mandatory interchange format. YAML config files are supported when PyYAML is
available; the public YAML examples are placeholders for user-owned commands.

Required sections:

- `workload`: adapter name, timeout, optional identity files.
- `objective`: metric name and direction.
- `metrics`: allowlisted metric source.
- `tuning`: preset, bounded candidate list, repetitions, noise band.
- `cache`: cache root, TTL, retune policy, canary policy.
- `apply`: canary and lease settings.

Supported metric sources:

- `json_file`
- `jsonl_file`
- `stdout_json_prefix`
- `adapter_result_file`

All metric sources must produce finite numeric values for the configured
objective metric before a candidate can be eligible.

## Training Adapter

`workload.adapter: pytorch-training` routes `tune`, cache-miss `run --auto`,
and `run --best` through the safe training adapter. The adapter requires a
bounded slice for tuning, records a slice launch spec for canary validation,
and records a separate full-run launch spec without the slice control for the
post-apply workload launch.

The adapter supports only allowlisted CLI, environment, boolean flag, and
JSON/YAML overlay bindings. It does not rewrite Python source files, execute
parser commands, or require PyTorch as a core dependency.

Real Arm validation evidence for the training adapter is recorded in
`docs/results/PHASE_14B_REAL_ARM_PYTORCH_VALIDATION.md`.

Windows x86_64 validation evidence is recorded in
`docs/results/PHASE_15C_WINDOWS_X86_PYTORCH_VALIDATION.md`. That validation
covered argv preservation for spaces, Unicode, quoted values, and flags after
`--`; cache-miss `run --auto`; exact-cache reuse; `run --best` refusal when the
cache is missing; process-scoped canary apply; and rollback cleanup.

## Safety

Golden-path apply is process-scoped by default. Cache entries store
fingerprints, digests, bundle IDs, and redacted argv data. Credential-like env
keys in launch specs are rejected by the existing RecommendationBundle schema.

Environment fingerprints canonicalize equivalent CPU affinity formats. For
example, a Windows-style affinity mask such as `0xff` is treated as equivalent
to `0,1,2,3,4,5,6,7` during drift comparison.

