# PerfRunbench Architecture

PerfRunbench is a guarded benchmarking and autotuning system. Its core
responsibility is to bind a recommendation to reproducible evidence, validate
that evidence before reuse, and refuse unsafe launches when drift or missing
proof is detected.

## Core Flow

```text
bench -> saved local command runs -> compare
run --auto
-> platform validate
-> serving recommendations
-> ArmTune
```

`bench` is the measurement-only entry and reuses the generic run store.
`run --auto` is the tuning entry. Without `--config`, it
builds an in-memory process-scoped configuration and uses a hard preset budget.
`platform validate` records sanitized compatibility evidence for the current
OS, architecture, accelerator, and already-installed runtimes. Serving and
ArmTune add workload-specific capability, measurement, and recommendation
protocols without changing the generic entry path.

All performance recommendations still follow the evidence pipeline:

```text
workload identity
-> bounded candidate generation
-> repeated benchmark execution
-> statistical guard
-> Performance Passport
-> RecommendationBundle
-> cache reuse or guarded apply
```

## Main Components

| Component | Responsibility |
| --- | --- |
| `perfrunbench.golden_path` | Public `init`, `doctor`, `tune`, `run --auto`, and `run --best` workflows. |
| `perfrunbench.recommendation` | RecommendationBundle generation, validation, canary, lease, status, rollback, and cache integration. |
| `perfrunbench.training_adapter` | Dependency-free and PyTorch-backed bounded training slice adapter. |
| `perfrunbench.platform_validation` | Sanitized, dependency-preserving local platform and runtime compatibility validation. |
| `perfrunbench.arm_tune` | Arm target inspection, SSH/local target orchestration, `llama.cpp` benchmarking, runtime search, build profiles, and Performance Passport evidence. |
| `perfrunbench.serving` | Workload-aware `llama-server` capability discovery, traffic profiles, deterministic load generation, Pareto selection, network plans, and serving recommendation guards. |
| `perfrunbench.system_profiles` | Host state snapshots, Linux system-profile planning, reversible leases, rollback, protocol separation, and boot-profile planning using fake-root validation. |
| `perfrunbench.resource` | Run directories, process execution, monitoring, CPU affinity, resource budgets, and cleanup. |
| `perfrunbench.report` | Markdown and HTML report helpers. |

BootTraceBench is external and experimental. It does not participate in default
PerfRunbench recommendation eligibility.

## ArmTune Build/Runtime Path

`perfrunbench/arm_tune/` is organized by role: `targets/` handles local or SSH
execution, `adapters/` defines workload integration, `benchmark/` parses and
preserves measurements, `build_profiles/` inspects and builds variants,
`search/` and `server_search/` select bounded runtime candidates, `quality/`
validates workload output, and `passport/` records claim eligibility. Generic
run storage, execution, and reports remain in sibling core packages.

```mermaid
flowchart LR
    controller[Controller] --> target[Arm target inspection]
    target --> source[Versioned runtime source lock]
    source --> builds[CPU-aware build profiles]
    builds --> verify[Build and backend evidence]
    verify --> compare[Fixed build-profile comparison]
    compare --> search[Bounded runtime search]
    search --> confirm[Fresh paired confirmation]
    confirm --> passport[Performance Passport]
    passport --> bundle[RecommendationBundle]
    bundle --> apply[Guarded apply]
```

`llama.cpp` is the first ArmTune workload adapter. It is not the product
identity. Phase 19 makes CPU-specific compilation a first-class tuning
dimension without rewriting PerfRunbench in another language.

## Phase 19 CPU-Aware Build Boundary

Phase 19 adds:

- build profile schema fields for CPU target policy, backend policy,
  optimization policy, effective flags, backend evidence, and native-binary
  portability scope
- compiler target probing without `shell=True`
- KleidiAI build/runtime evidence states
- decode-throughput build comparison while preserving prefill as a separate
  metric
- optional Performance Passport build evidence
- native binary reuse guards independent from workload identity

Phase 19 does not:

- reinterpret Phase 9 C7g results
- modify the v0.2.0 tag or release
- download new models or datasets
- add BootTrace qualification logic
- claim global Arm speedup from one target

## Advanced Guarded System Experiments

The system-profile layer is separate from normal `run --auto` and workload
adapters. Kernel, boot, and reboot-required profiles are opt-in experiments;
no public kernel recommendation currently qualifies for general reuse. The
advanced layer owns:

```text
host snapshot
-> capability report
-> safe profile catalog
-> lease-bound apply
-> rollback verification
-> protocol-specific evidence
-> optional Passport/cache binding
```

Phase 21A validates this layer with fake Linux roots only. Phase 21B and
Phase 21B2 validate bounded reversible C7g real-host profiles with exact
rollback, artifact revalidation, and protocol-specific ranking. They do not
produce a performance recommendation because no positive same-protocol
candidate cleared the configured noise band.

## Phase 21D Serving Path

Serving optimization is a new workload scope after the fixed single-request
kernel/profile search completed for the current C7g target:

```mermaid
flowchart LR
    caps[Server capability discovery] --> workloads[Workload and traffic profiles]
    workloads --> loadgen[Deterministic load generator]
    loadgen --> evidence[Per-request JSONL evidence]
    evidence --> metrics[Throughput, latency, fairness, resource metrics]
    metrics --> search[Staged bounded search]
    search --> pareto[Pareto frontier]
    pareto --> recs[Named serving recommendations]
    recs --> passport[Serving Passport extension]
    passport --> safety[Hard-drift and cleanup guards]
```

Phase 21D0 was local implementation and fixture validation only. Phase 21D1
validated loopback serving on the C7g target. Phase 21D2B validated the fresh
remote-client topology with a T4g load generator and packaged `slots4-cont-on`
as a workload-scoped serving recommendation for concurrency 4.

Loopback and remote-client results remain separate protocols. The v0.3 serving
RecommendationBundle and Serving Performance Passport bind the recommendation
to model digest, server binary digest, server capability digest, workload ID,
concurrency, CPU assignment, parallel slot count, continuous batching state,
network path, artifact validation, and cleanup evidence. `serve run --best`
loads this evidence and never performs a search.

## Evidence Principles

- Fixture, mocked, and CI-runner values remain fixtures.
- Host capability evidence is separate from workload execution evidence.
- Backend usage such as KleidiAI requires build and runtime proof.
- Parser failures are never converted into zero-valued metrics.
- Build-profile, runtime-search, and complete-configuration improvements are
  separate protocols and must not be added together.
- Serving throughput, latency, capacity, shared-prefix, and remote-network
  claims are separate protocols and recommendation classes.

