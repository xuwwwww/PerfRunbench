# Capacity-rule failure attribution

Status: prospective protocol and evidence audit. No attribution experiment in
this document has been run. Cache interference is an unverified explanation for
the historical capacity-rule failure.

## What the existing evidence establishes

The frozen revision 3 rule sets both LLM thread pools to the permitted CPU count.
The LLM mask is CPUs 8 through 15, so the rule selects eight threads. The candidate
space matches both pools at four, eight or sixteen threads.

The clearest historical shortfall is the shared-placement, sixteen-worker,
512-input/16-output condition. Full Search and Offline Best-Tested select sixteen
threads in all three blocks. The rule's held-out work-rate ratio to the latter is
0.830, with the reported pointwise 95% interval 0.796 to 0.865. This identifies a
performance shortfall under the registered comparison. It does not identify its
mechanism.

The historical workers execute a Python loop that XORs integers one at a time.
They do not allocate an explicit million-element input array. Their cache and
instruction behavior is not isolated by the label CPU-bound. No historical PMU
or scheduler trace can be reconstructed from throughput records alone.

Evidence pointers:

- `paper/revision3/measured_source/autotune/golden_path/cost_aware.py`: rule construction
- `paper/revision3/measured_source/experiments/cost_aware/PROTOCOL.md`: original controls
- `paper/revision3/measured_source/experiments/cost_aware/support/run_n_sweep.py`: actual XOR loop
- `paper/revision3/derived/strategy_results.csv`: three block-level selections and rates
- `paper/revision3/derived/primary_results.tex`: audited ratio and uncertainty

The subsequent synthetic OpenMP campaign changes waiting policy at a fixed two
threads. Its 36-case gain does not demonstrate correction of the original
four/eight/sixteen-thread LLM rule. Its mechanism controls demonstrate diagnostic
signatures on another host and workload. They do not attribute the original failure.

## Competing explanations

1. Scheduler service: changing runnable LLM thread count can change CPU service
   received relative to competing tasks, depending on runnable states, weights,
   cgroups and autogrouping. A fixed affinity mask does not hold service constant.
2. Synchronization: different team sizes can change spinning, barriers and useful
   work per CPU second. Futex sleep alone does not cover busy waiting.
3. Memory hierarchy: different team sizes can change cache/coherence traffic,
   memory-level parallelism and bandwidth use, with or without background traffic.
4. Other factors: frequency, initialization, runtime dispatch and workload noise
   can affect the measured ranking.

## Required sequence

### A. Reproduce the original counterexample

Use a real Linux Arm64 C7g target, the recorded model and runtime identities,
the original Python XOR workers and identical placement, request, decoding and
runtime settings. Compare the unchanged eight-thread rule with sixteen threads.
Randomize matched blocks. Retain per-item outputs, failures, worker completions,
actual masks, scheduling groups and accepted runtime arguments. If the shortfall
does not reproduce, report that result before exploring a replacement explanation.

### B. Observe both candidate configurations

Measure target CPU service during the useful request window, runnable delay,
thread activity, available synchronization evidence, architecture-mapped cache
events and verified memory-related stall events. Keep setup outside the useful
window and report its cost separately. Normalize counters both per useful unit
and per instruction. Read the actual Arm PMU definitions. Do not reuse the Intel
L3 event name or assume a generic backend-stall counter is memory-specific.

PMU/trace correlations in this step are diagnostic evidence, not causal attribution.

### C. Intervene on scheduler service

Add an experiment-owned group-scheduling control, if safely supported, to keep
aggregate LLM versus competitor service comparable across eight and sixteen
threads. Verify actual on-CPU service rather than inferring it from configured
weights or quotas. Retain the original scheduling arrangement as the matched
control. Record throttling and group identity. Do not change machine-wide policy.

If the thread-ranking gap collapses when service is matched, scheduler allocation
is a supported explanation. Persistent PMU differences alone do not overturn it.

### D. Intervene on cache interference

Prefer an actual cache-sharing or cache-partition intervention that preserves
the original LLM and XOR computation, CPU placement, scheduling service and
memory-bandwidth conditions as far as the hardware permits. Verify capability
first. Do not assume C7g or MSI exposes LLC partitioning or multiple LLC domains.

A small-versus-large background-working-set sweep is a useful additional
experiment, crossed with both thread configurations. It tests sensitivity to
new memory pressure. By itself it cannot prove that cache interference caused
the historical failure, because it replaces the original background work.

Assess the change in the eight-versus-sixteen performance gap across the cache
intervention, with uncertainty for that interaction. Separate per-configuration
speedups or an MPKI increase do not establish a ranking mechanism. A claim that
scheduling service or synchronization remained comparable requires prospective
equivalence criteria, calibrated and frozen before primary testing. A nonsignificant
test is not evidence that these controls were equal.

### E. Test a rescue of the original rule

To support attribution to cache interference in the original counterexample,
reduce its cache interference while retaining its useful work and measured CPU
service. Check whether the eight-thread rule's disadvantage shrinks, and whether
restoring interference restores the gap. Retain negative results. If the hardware
cannot provide a credible cache-relief intervention, leave the historical cause
unresolved. A new memory-heavy workload's failure is not a rescue experiment.

## Selector validation follows attribution

### Prospective service-control implementation on the new C7g

Before inspecting a new reproduction outcome, declare the following conditional
control. Require an eight-thread shortfall in all three paired perf-off blocks.
Then run a new randomized factorial control over flat and equal-weight groups,
eight and sixteen threads, and perf-off/combined diagnostics in three blocks.
This interleaves arrangements within blocks instead of comparing two sequential
measurement phases. The LLM request tree and original XOR workers enter two
equal-weight sibling CPU cgroups. Both retain CPUs 8 through 15, and no CPU quota
is applied. Enable the CPU controller only inside a newly owned empty experiment
parent, provided it is already enabled at the system root. Do not change system
root policy. Restore by stopping owned processes and removing only owned groups.

Record actual group CPU usage, wall duration, weights, quotas and throttling.
For a service-matched interpretation, require both LLM and background mean
CPU-seconds per wall-second ratios between thread profiles to lie within 5%.
Also require the paired 90% t interval on log service ratios to remain within
0.95 to 1.05 for both roles, corresponding to two one-sided 5% equivalence tests
under the stated paired-log-normal assumption. Report the interval and its small
three-block sample size. Similar point means alone do not establish matching.
The numerical service values remain the reported observations even when this
criterion is not met. Retain whole-call accounting and a 25 ms read-only CPU-stat
sampler pinned to an unused observer CPU. Align samples to the archived native
request cohort and retain monotonic-counter boundary bounds. Require those
conservative ratio bounds to remain inside the same margin. Flat arrangements
run the same observer loop without attributing shared-group counts to roles.
The request cohort includes its HTTP client and is not a pure tensor-kernel
interval. A collapsed ranking gap
would support a scheduling-service explanation under this intervention. It would
not establish that cache traffic is irrelevant or identify the historical cause
uniquely. Preserve counter and trace evidence and any remaining gap.

The same observer also records process-tree user plus system CPU ticks for the
flat arrangement. Resolve the target from the framework's workload marker,
preserve PID start-time identities, retain exited-process totals and bound tick
quantization. Read the original worker PIDs separately. Counters unavailable
before target discovery remain null. These direct service observations support
the comparison with equal-group cgroup accounting. Observer thread CPU cost is
reported separately and is not relabeled as a paired latency overhead.

Use the original four/eight/sixteen-thread candidate space. Train and freeze a
selector on separate LLM scenarios. Include default, the unchanged capacity rule,
a scheduler/synchronization-only selector and a selector that also uses memory
signals. Compare full costs and correctness on fresh held-out LLM scenarios.
The incremental benefit of memory features is a predictive ablation result.
It does not independently prove the historical causal mechanism.

## Claim status

Supported: permitted CPU count alone can miss a better tested LLM thread setting.

Unresolved: whether the original failure was caused by scheduler service,
synchronization, cache interference, memory bandwidth or their interaction.

Unsupported: the capacity rule failed specifically because it ignored cache
interference, or the synthetic waiting-policy selector fixes that historical failure.
