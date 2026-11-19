# Contention pilot protocol v1

This is a synthetic x86 calibration and held-out validation campaign. It cannot
establish LLM, Arm, general application, energy, or cross-machine improvements.
The initial mechanism and timing pilot is separate from subsequent frozen data.

## Fixed workload and candidates

The public C OpenMP kernel has two cooperating threads with deterministic uneven
work and one barrier per round. Both perform the same integer and array work
under every configuration. A checksum is required to match. The only candidate
changes are the GNU OpenMP waiting policy: untouched runtime default, ACTIVE and
PASSIVE. Both threads remain on logical CPUs 2 and 3, different physical cores.
This tests synchronization behavior under contention, not a thread-count gain.
No LLM quality claim follows from checksum equality.

Six controlled background conditions use independent memory:

1. idle: no experiment background worker
2. same_compute: two arithmetic workers pinned to CPUs 2 and 3
3. other_compute: two arithmetic workers pinned to CPUs 4 and 5
4. other_cache: two 12 MiB array sweep workers pinned to CPUs 4 and 5
5. other_stream: two 96 MiB array sweep workers pinned to CPUs 4 and 5
6. same_memory: two 12 MiB array workers pinned to CPUs 2 and 3

The memory conditions share a single LLC. They can perturb both cache capacity
and memory bandwidth. The experiment has no independent bandwidth meter or
different-LLC placement. It cannot separate those mechanisms conclusively.
Other-core arithmetic is a control for package load and frequency, but it does
not remove all frequency or thermal confounding. Background OS services remain.
SMT siblings are not assigned by the experiment. Other services can use them.

## Data partitions

Training working sets are 64 KiB, 1 MiB and 12 MiB, crossed with six backgrounds.
Held-out working sets are 128 KiB, 256 KiB, 2 MiB, 4 MiB, 16 MiB and 32 MiB,
crossed with those backgrounds, giving 36 workload scenarios. These are 36 cases
from one synthetic kernel, not 36 independent applications. The holdout tests
working-set transfer within known background categories. It does not test unseen
interference types. Training and holdout scenario IDs are disjoint.

Each training case uses one default-profile combined trace/PMU probe and three
randomized repetitions of every candidate. The selector is fit and written with
a digest before any held-out timing is collected. A held-out default probe is
permitted at decision time, and its full collection/decoding cost is charged.
It is never used as a candidate-comparison label. Offline optimal comparisons
are explicitly separate from selection.

Held-out evaluation uses three blocks and randomized candidate order. The three
candidate executions are shared by strategies selecting the same configuration.
Default and capacity-rule policies coincide because CPU count stays at two.
A global static policy is the best candidate on training medians. The selector
is nearest-context with identity and missing-data fallback. Its cost gate uses
100 expected executions, explicitly a declared reuse horizon. Report both gross
per-execution gain and net gain including the one-time probe. Include negative
results, failed correctness checks, scenario count and workload family count.
Use per-scenario median paired timings and bootstrap the 36 scenarios for a
descriptive uncertainty interval. Repetitions are not independent workloads.

## Mechanism and overhead measurements

Measure idle, same-core compute, other-core compute, cache sweep and streaming
under the same default target. Retain observed run-queue delays, futex sleep,
cache misses per thousand instructions, IPC and architecture-specific memory
stall cycles. Cache misses count generic LLC misses on this tested host only.
Use the installed perf event's kernel mapping and upstream Intel CPU-model
definition. Generic backend stalls are not relabeled as memory stalls.

Overhead compares off, counters, trace and combined paths on identical useful work
in randomized matched blocks. Report target-internal and full collection costs
separately. Collector setup, process startup, trace drain and decoding all remain
in full cost. The shared base runner's psutil polling remains in all four modes.
Do not promise overhead below any number before measurements.

No sysctl, CPU governor, SMT, global tracing setting, existing service or file is
changed. Perf creates per-command tracing events. Capture is opt-in system-wide
to retain cross-CPU wakeups. Private raw data can include unrelated task names.
Never publish it without redaction. Every stress worker has an owned process
handle, and the existing runner enforces timeout and process-tree cleanup.
