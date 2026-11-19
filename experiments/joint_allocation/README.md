# Joint CPU/LLC allocation research

Implemented experimental backend and runner. Performance measurements are blocked
until two real LLC-allocation-capable server platforms are available. Requested
percentage values are targets, not measured outputs.

## Components

- `perfrunbench/resource_allocation/`: Linux resctrl masks, per-thread affinity,
  cooperative locks, PID/boot identities, durable recovery, group counters and
  bounded adaptive configuration selection.
- `protocol.py`: 64 calibration and 64 held-out public synthetic integer-report
  prompts. Probe and validation prompts are disjoint. Eight held-out cohorts
  cross four background families and three worker counts on each server,
  producing 192 registered mixed configurations in total.
- `background.c`: native arithmetic, private-cache, LLC-working-set and streaming
  jobs with per-job wall/CPU timing and checksums.
- `driver.py`: target-local llama.cpp JSON chat completions, exact integer grading,
  reported token counts, raw answers, hardware monitoring and background timings.
- `run_case.py`: all six policies, owned workload processes, isolated background
  baseline, persistent LLM, randomized policy order, mask verification and cleanup.
- `bind_platforms.py`: freezes both real hardware identities and policy configs
  before testing. Two identical hardware profiles are rejected.
- `campaign.py`: deadline-bounded, resumable case execution through the existing
  process budget runner. Three consecutive failures stop further spending.
- `analyze.py`: audits all registered cases/policies/blocks and leaves primary
  results unavailable when the 192-case evaluation is incomplete.
- `analyze_overhead.py`: paired controller-on/off costs at an identical allocation
  and an actually executed fixed request horizon. Optional amortization adds a
  recorded, matching real-hardware discovery cost.
- `cloud_inventory.py`: read-only AWS type, quota and official price queries.

This bank tests a quantized LLM on public synthetic report/arithmetic requests.
It is not 192 independent applications or models. Two x86 servers do not establish
an Arm result or cross-architecture portability.

## Hardware gates

```sh
perfrunbench allocation inspect --output capability.json
```

No mounting or privileged escalation occurs automatically. The target must expose
a writable mounted resctrl L3 interface, at least three CLOSIDs, valid mask
geometry and a sixteen-physical-core pool within one LLC domain. Unsupported
hardware exits without workload execution.

Owned masks may be disjoint, but root/default tasks and hardware can overlap
them. The library never changes root masks, global CPU policy, unrelated groups,
SMT or governors. CAT controls eligible allocation ways, not an exact resident-
byte reservation. Changing masks does not instantly flush existing cache lines.
Settling observations and transitions remain in the charged experiment history.

## Protocol and runner

```sh
python -m experiments.joint_allocation.protocol --output local-artifacts/joint/protocol
python -m experiments.joint_allocation.bind_platforms \
  --registry local-artifacts/joint/protocol/registry.json \
  --server-a capability-a.json --server-b capability-b.json \
  --config-a policy-a.json --config-b policy-b.json \
  --output local-artifacts/joint/frozen-registry.json
python -m experiments.joint_allocation.run_case \
  --config policy-a.json --registry local-artifacts/joint/frozen-registry.json \
  --case-id server_A-lookup-register_compute-2 --block 0 \
  --output local-artifacts/joint/results/block0-case0
```

Use the existing PerfRunbench command/budget runner to bound the outer case
process, and an independent cloud-host stop deadline. Observation callbacks are
in-process Python and require that enclosing deadline.

The platform config records `server`, `server_sha256`, `model`, `model_sha256`,
`runtime_source_commit`, `native_library_sha256` (empty only for a fully static
runtime), `port`, `threads`, `cpu_pool`, `llm_cpu_counts`, `tasks_path`,
`minimum_window_seconds`, `policy_timeout_seconds`, `allocator`, `seed` and
`policy_candidates`. Native/model/library identities are verified before execution.

`policy_candidates` maps all six registered policy names to explicit allocation
IDs generated from verified cache geometry. Fixed policies have one candidate.
Adaptive policies use the same prospective trial budget. Static profiles and
candidate schedules come from calibration and are frozen before held-out work.
The controller optimizes observed inference rate subject to a background slowdown
constraint. It is a bounded feedback search, not a proven optimal allocator.

Optional worker-count schedules are frozen in `candidate_schedules_by_workers`.
They use declared competitor count, not held-out timing labels. Both adaptive
policies receive the same CPU counts and trial budget, while the joint policy
also changes cache masks. A one-CPU LLM candidate is available under heavy load
so a tight background-service constraint is not excluded by construction.
The primary CPU-placement comparison uses adaptive CPU-only control. A static
eight-CPU placement comparison remains separately reported.

## Integrity and overhead

Validation uses fresh reserved prompts. Incorrect answers, missing token counts,
background checksum failures, insufficient worker completions and placement
drift invalidate observations. Harmful exploration remains in raw logs and the
controller ledger. Steady-state results must be accompanied by transient violations.

Each request disables prompt reuse and requires explicit zero cached input tokens
from the server's `timings.cache_n` or `usage.prompt_tokens_details.cached_tokens`.
Missing, nonzero or conflicting observations invalidate the measurement. A submitted
`cache_prompt: false` field alone does not establish effective behavior. The pinned
runtime must pass this contract in the pilot before primary measurements.
See the [llama.cpp server API](https://github.com/ggml-org/llama.cpp/blob/master/tools/server/README.md).

Background slowdown is completion time relative to the isolated same-family,
same-worker-count baseline. It is not a raw job/s difference. Repetitions and
policy trials do not increase the number of registered configurations.

Each observation uses the first fixed number of jobs started by every background
worker after its boundary, and waits for the complete cohort while LLM requests
continue. Cohort size is set from the isolated baseline before any mixed-policy
measurement and is identical across policies. Slow jobs cannot be replaced with
later fast completions. A timeout or incomplete cohort invalidates the window.
The worst-scenario metric is the maximum of repeated scenario-mean slowdown,
not a maximum individual-job latency or an average renamed as a tail bound.

The main analyzer leaves amortized overhead unavailable until a dedicated matched
controller-on/off experiment exists. Internal controller timing cannot establish
slowdown relative to no controller. Cold preparation, probes, transitions,
settling, restoration, validation and output costs remain separately recorded.
Any modeled reuse horizon must be identified. No 1.3% claim is supported yet.

`run_case --overhead` uses a config with `overhead_allocation`,
`overhead_requests`, `overhead_timeout_seconds` and optional
`discovery_cost_source`. It compares controller-off versus controller-on at the
same allocation and exact observed request count. Raw input/output and job
measurement remain in both paths. Only resctrl sampling is disabled in the off
control. The reported monitoring overhead is therefore scoped to that observation
path. Amortization adds the matching allocator's measured pre-validation path and
conservatively charges all other case wall time, including common model/job setup,
warmups and restoration. Both this upper bound and a narrower observation/discovery
estimate remain reported. It does not test repeated future load-drift reactions.
Use at least three matched pairs per platform before supplying the
overhead summary to primary analysis.

## Rollback limits

Success, exceptions, SIGINT and SIGTERM use the same recovery path. Only owned
experiment processes may be attached. Original per-thread state is snapshotted.
A thread born inside a controlled role uses its initial parent's mask/group for
restoration, with that inheritance assumption recorded. Stop owned children before
closing a session whenever possible.

SIGKILL and power failure cannot run cleanup handlers. Recover afterward using
`perfrunbench allocation recover --journal restoration.json`. Recovery checks task
start times, boot ID and owned group names. It does not modify a reused PID or
apply a journal across boots. Failed readbacks preserve an incomplete record.

## Current state

MSI did not expose CAT/resctrl L3 allocation. AWS candidate metal servers require
a higher vCPU quota. Private account limits, budget and approval details remain
in ignored artifacts. Registering 192 planned cases produces no performance data.
