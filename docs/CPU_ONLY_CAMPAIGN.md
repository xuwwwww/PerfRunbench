# CPU-only C7g contention campaign

Status: completed and audited on an authorized C7g on 2026-11-18.
The [measured results](../experiments/joint_allocation/results/2026-11-18/README.md)
include the finished 108 matched held-out cells and the counter/trace followups.

This study is separate from the 192-case two-platform hardware-CAT proposal.
It uses the preserved Qwen2.5-7B-Instruct Q4_K_M weights and measured Arm
llama.cpp runtime. Their SHA-256 digests must equal the historical identities.
The only actual execution platform is one 16-vCPU Neoverse-V1 C7g host.

## Resource and workload factors

- Shared access: both groups may use all 16 CPUs.
- Guard: LLM threads use CPUs 8 to 15 and background workers use CPUs 0 to 7.
- Background families: dependent register compute, 16 MiB per-worker random
  cache-capacity pressure, and 128 MiB per-worker memory streaming.
- Four or sixteen background workers. Every completed job retains a checksum,
  wall time and process CPU time.
- LLM thread pools fixed at four, eight or sixteen threads per measured profile.
  Batch sizes, attention, KV precision, four server slots and model remain fixed.
- Every policy's background slowdown uses an isolated all-16-CPU baseline with
  the same worker family and count, so CPU reservation costs remain visible.

Training crosses the twelve resource contexts with 96-input/16-output and
384-input/32-output token shapes. The 24 training scenarios each screen three
profiles. Evaluation crosses the same resource contexts with three disjoint
shapes: 64/16, 512/16 and 128/64. This yields 36 held-out configurations in three
randomized blocks. These are configurations of one model, not 36 applications.
New synthetic prompt content is used for training, decision probes and scoring.

The fixed-token workload checks actual input/output token counts, zero prompt
cache reuse, background checksums, CPU masks and completed job cohorts. This
protocol check is not answer accuracy. An independent eight-question fact-lookup
check crosses both CPU policies and all three thread profiles at sixteen compute
workers. It preserves every exact answer and format failure without grading changes.

The per-cell `role` distinguishes `decision_probe` and `scoring`. The shared
observation adapter calls both native measurements validation windows because
each reads its own per-call task file. Dataset split, distinct prompt hashes and
the saved outer role determine their evaluation purpose. Aggregate scoring rows
from the held-out directories, not every raw window tagged validation.

## Selector and costs

The CPU-only selector interpolates normalized measured training rates within an
exact placement/background/worker context. Distance uses log input and output
length and the LLM's observed runnable-wait fraction where available. A missing
queue signal stays null and is omitted from distance, not imputed to zero.
This known-context interpolation is narrower than transfer to unseen applications.
It is not the full hardware-counter selector or joint CPU/LLC allocator.

Freeze the model before held-out execution. Each held-out cell pays for a separate
default probe before its decision is saved. Independent scoring then measures all
three profiles in randomized order. Candidate enumeration supplies a descriptive
best-observed comparison and does not retrospectively alter the saved decision.

Report gross useful rates, background slowdown, complete probe and training time,
and modeled reuse at explicit horizons. A horizon is not a count of executed
future invocations. Per-profile startup, warmup and cleanup time remain retained.
The cost model is scoped and must not be described as an all-inclusive deployment
overhead measurement. Matched monitor-on/off runs remain a separate experiment.

The Guard/tuning interaction is the ratio of tuning gains under Guard and shared
access, with the fixed sixteen-thread profile as their common reference. Bootstrap
intervals describe this finite scenario grid on one host. They do not estimate
machine-to-machine or application-population uncertainty.

## Signal interpretation

Record user and root capability probes separately. A permission failure does not
establish absent hardware. On Arm PMUv3, a generic cache-miss event may map to L1D
refills. Its name does not establish shared-LLC misses. Generic backend stalls
cannot be relabeled memory stalls. Architecture-specific events require their
official definitions and actual successful event probes before use.

Scheduling, synchronization, cache pressure, memory bandwidth and frequency can
change together. This CPU-only campaign does not prove that cache interference
caused the historical C7g capacity-rule shortfall. Preserve the causal protocol
and report that attribution as unresolved unless controlled interventions establish it.

## Independent followup measurements

The monitoring study uses the pinned llama-bench executable with three registered
prompt/generation shapes, five randomized blocks and bare/off/counters/trace/combined
paths. Fifteen matched pairs per mode compare full-call time and native kernel
time separately. Block-cluster bootstrap intervals retain the shared block structure.
The off path includes base framework polling. Report both the full cost versus bare
execution and the additional cost versus the off path.

Diagnostic controls cross eight and sixteen threads with idle, same-core compute,
other-core compute, other-core random-cache pressure and other-core streaming.
Keep the LLM on CPUs 8 to 15. Three randomized blocks retain raw scheduler and
futex events, architecture-specific L2 refills and memory-related stalls. This
distinguishes diagnostic signatures where observed, not exclusive cache-capacity
causation. The [Neoverse V1 PMU guide](https://documentation-service.arm.com/static/66ace927882fec713ef4819f)
defines 0x0017 L2D_CACHE_REFILL and 0x4005 STALL_BACKEND_MEM. The latter includes
backend stalls with a pending miss outside the core's L2 and is not exclusive DRAM
time. Intel cycle_activity event names are unavailable on this Arm host.

A separate historical contrast reruns the unchanged archived 512-input/16-output
request and sixteen original Python XOR workers on CPUs 8 to 15, with both pools
at eight or sixteen threads. Three blocks compare perf-off execution and combined
diagnostics. New OS/kernel and host differences remain documented. No rerun
outcome retroactively establishes the historical mechanism.
