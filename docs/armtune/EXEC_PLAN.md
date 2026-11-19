# ArmTune Execution Plan

## Current Status

PerfRunbench ArmTune v0.1.0 has been merged to `main` and preserved with the
tag:

```text
v0.1.0-armtune
```

Current development is Phase 13: Golden-path CLI and Recommendation Cache.
The focus is CLI usability for the generic PerfRunbench workflow:

```text
perfrunbench run --auto --config perfrunbench.yaml -- python train.py
```

PerfRunbench remains focused on reproducible benchmarking, autotuning,
statistical confirmation, Performance Passport evidence, and guarded
recommendation apply. BootTraceBench is external and experimental.

## Default Product Flow

```text
inspect Arm target
-> inspect workload runtime
-> benchmark portable baseline
-> build Arm profiles
-> search bounded runtime candidates
-> confirm the selected candidate
-> generate and verify a Performance Passport
-> validate guarded recommendation apply
```

`llama.cpp` remains the first workload adapter. ArmTune is not defined by a
single model, a single benchmark binary, or a workload-specific semantic suite.

## Completed Milestones

### Phase 0: Governance And Architecture

- Audited pre-challenge baseline:
  `bd7d4bc1f728482aa1d923d59e6a99a604be79f2`.
- Documented reuse map, architecture boundaries, benchmark integrity rules,
  and before/after tracking.

### Phase 1: Foundations

- Added `perfrunbench arm doctor` and `perfrunbench arm inspect-host`.
- Added local and SSH target abstractions.
- Added versioned worker protocol, Arm platform inspection, and schema
  validation.
- Kept the controller valid on x86_64 while requiring production benchmarks on
  real Linux Arm64 targets.

### Phase 2: llama-bench Baseline And Native Arm64 CI

- Added the fixed `llama-bench` benchmark path, defensive parser, provenance,
  and artifact validation.
- Validated fixture execution on a GitHub-hosted native Linux Arm64 runner.
- Preserved the boundary that fake workload values remain `test_fixture`, not
  measured Arm performance.

### Phase 3: Repeated Search And Server Runtime

- Added repeated `llama-bench` measurement, bounded staged runtime search,
  candidate caps, affinity allowlists, paired baseline insertion, confirmation
  runs, and noise-band classification.
- Added `llama-server` lifecycle, target-local loopback HTTP measurement,
  streaming TTFT, end-to-end latency, generated-output preservation, cleanup,
  and port-release evidence.

### Phase 9: First Real Arm Build And Runtime Tuning

- Used a user-provisioned C7g / Graviton3 Linux Arm64 target with Neoverse-V1.
- Used Qwen2.5-7B Q4_K_M and a pinned llama.cpp source revision.
- Built and inspected `portable-baseline`, `arm-native`, and `arm-optimized`.
- Ran fixed `llama-bench` profile comparison.
- Ran bounded runtime search and paired confirmation.
- Ran secondary `llama-server` timing.
- Generated and verified a Performance Passport.

Key measured values:

- `portable-baseline` decode median: `10.825 tok/s`
- `arm-native` decode median: `17.530 tok/s`
- `arm-optimized` decode median: `17.380 tok/s`
- runtime-search baseline decode median: `13.630 tok/s`
- selected runtime-search decode median: `17.480 tok/s`
- runtime-search observed improvement: `28.246515%`
- `portable-baseline` `llama-server` TTFT median: `97.260 ms`
- `arm-native` `llama-server` TTFT median: `62.826 ms`
- Passport: `eligible_preliminary`, verification passed

These protocol-specific results must not be combined into one aggregate
speedup.

### Phase 10: Guarded Recommendation Apply

- Added RecommendationBundle generation, validation, environment drift checks,
  dry-run apply, process-scoped canary, lease, status, and rollback.
- Real guarded apply validation passed for bundle
  `92b0eb69b189a06baae62f15`.
- The validation is apply-safety evidence, not a new benchmark result.

### Phase 11: Release Packaging

- Rewrote public README, Devpost draft, demo script, before/after summary,
  architecture, limitations, and release safety tests around the default
  ArmTune product flow.
- Added public placeholder-only configs and E2E release validation.

## Phase 12: BootTrace Repository Extraction

Status: completed and published.

Goal:

```text
PerfRunbench
  keeps generic benchmark, correctness guard, recommendation, and apply safety

BootTraceBench
  owns firmware-log cases, prompt contracts, semantic validators, and model
  capability experiment history
```

Phase 12 does not add new model tests, new prompts, new benchmark backends,
cloud automation, or performance tuning features.

Required outputs:

- `https://github.com/xuwwwww/BootTraceBench` as a standalone public
  repository.
- PerfRunbench branch `refactor/split-boottrace`, merged to `main` by PR #2.
- `docs/refactors/BOOTTRACE_EXTRACTION_PLAN.md`.
- `docs/refactors/BOOTTRACE_MIGRATION.md`.
- `docs/refactors/BOOTTRACE_EXTRACTION_VALIDATION.md`.
- BootTraceBench `docs/RELEASE_VALIDATION.md`.
- BootTraceBench commits:
  - `chore: initialize standalone BootTraceBench`
  - `feat: migrate BootTrace evaluation suite`
  - `docs: document BootTraceBench extraction and validation`
- PerfRunbench commits:
  - `refactor: remove BootTrace-specific workload`
  - `docs: document external BootTraceBench migration`
  - `test: validate PerfRunbench after BootTrace extraction`

## Phase 13: Golden-Path CLI And Recommendation Cache

Status: in progress.

Goals:

- Add the default public workflow:
  `perfrunbench run --auto --config perfrunbench.yaml -- <command>`.
- Add `perfrunbench tune --config <config> -- <command>`.
- Add `perfrunbench run --best --config <config> -- <command>`.
- Preserve existing advanced commands and the legacy `perfrunbench run --`
  resource wrapper.
- Add a versioned command-tuning config schema with allowlisted metric
  sources.
- Add WorkloadIdentity fingerprints that hash executable, script, selected
  config files, and explicit identity files without hashing whole directories.
- Add RecommendationCache lookup, insert, list, show, invalidate, and gc.
- Support cache match states:
  `exact_match`, `soft_drift`, `hard_drift`, `expired`, `revoked`,
  `missing`, `corrupt`, and `ambiguous`.
- Implement `retune_policy` and `canary_policy` for `run --auto`.
- Keep recommendation apply process-scoped by default.

Non-goals:

- No AWS access.
- No model downloads.
- No real llama.cpp workload execution.
- No new BootTrace prompts, model qualification, or UEFI-specific work.
- No new benchmark backend or search algorithm.

## Current Claim Boundary

The allowed public recommendation wording remains:

> Best observed eligible configuration under the tested Arm target, model,
> inference workload, and measurement protocol.

Do not claim global optimality, cross-instance portability, private workload
coverage, automatic cloud provisioning, or optimized-path usage without
recorded build and runtime evidence.

## Phase 19: CPU-Aware Native Build Autotuning

Status: insufficient evidence on the real T4g target; code and guard
infrastructure remain valid.

Phase 19 makes CPU-specific compilation a first-class ArmTune dimension while
preserving historical Phase 9 evidence as a separate protocol.

Goals:

- add CPU target, backend, optimization, and portability fields to build
  profile evidence
- support `upstream-default`, `portable-reference`, `native-current-cpu`,
  `explicit-current-cpu`, `native-kleidiai`, and `native-kleidiai-lto`
  profile IDs
- require KleidiAI build and runtime backend evidence before
  `enabled_and_evidenced`
- keep decode and prefill comparison metrics separate
- add native-binary portability guards independent from workload identity
- validate the workflow on one low-resource T4g.small target without comparing
  the result to C7g evidence

Allowed Phase 19 wording:

> Best observed eligible configuration under the tested CPU, model, runtime
> source commit, compiler, and measurement protocol.

Non-goals:

- no change to `v0.2.0` release/tag
- no BootTrace prompt or model qualification work
- no new model downloads
- no C7g access
- no global Arm speedup claim

Real T4g note:

```text
build_run_id: 20260721_024332_303417
outcome: insufficient_evidence
reason: no suitable existing small GGUF model was available, and Phase 19
  prohibited downloading a replacement model
```

## Phase 20: C7g Build Backend And Runtime Tuning

Status: completed as real measured workflow validation; no eligible speedup
claim.

Phase 20 reused the existing C7g / Neoverse-V1 target, existing Qwen2.5-7B
Q4_K_M model, and pinned `llama.cpp` source commit
`47c786924ad1ab7e91da2cdc72fcdb563780c2bd`.

Completed:

- explicit `explicit-neoverse-v1` profile support
- build evidence for five profiles
- fixed build-profile comparison
- six-candidate bounded runtime search
- secondary `llama-server` TTFT/E2E measurement
- Performance Passport generation and verification
- artifact revalidation on-target and after download

Outcome:

```text
build_profile_recommendation: inconclusive
runtime_search_recommendation: inconclusive
Performance_Passport_claim_eligibility_state: ineligible_provenance
artifact_revalidation: 77/77 passed
performance_improvement_verified: false
```

KleidiAI-requested profiles were not eligible because runtime backend evidence
was not proven. BootTrace quality remained out of scope and did not block
performance tuning.

## Unified PerfRunbench And ArmTune Operator Experience

Status: implemented as a productization layer over the existing ArmTune
inspection, benchmark, search, evidence, Passport, and guarded-apply paths.

Goals:

- make the safe first action discoverable with `perfrunbench guide`
- select a workload adapter instead of asking users to select an architecture
- create inference projects with top-level `perfrunbench init`
- generate a versioned, placeholder-only project bundle without contacting a
  target or starting a workload
- expose readiness and the next exact command through top-level `perfrunbench guide`
- explain benchmark terminology through top-level `perfrunbench explain`
- provide `quick`, `standard`, and `deep` bounded search presets
- keep machine-readable JSON as the default for existing inspection commands
  while offering an optional operator summary
- direct users from target validation through baseline, bounded search,
  statistical confirmation, Performance Passport, and guarded apply

Safety boundaries:

- generated SSH targets retain strict host-key checking
- generated results start as `unverified`
- placeholder credentials, hosts, models, and binaries cannot be mistaken for
  measured evidence
- the guide performs no SSH, network, cloud, build, or workload operation
- presets bound cost but do not weaken provenance, cleanup, quality, noise, or
  compatibility guards
- BootTrace remains optional and experimental
- the existing `perfrunbench arm` namespace remains backward compatible for
  advanced ArmTune operations

This phase adds no benchmark results and changes no historical evidence.
