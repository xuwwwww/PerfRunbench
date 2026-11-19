# Contention instrumentation and selection

Status: instrumentation and selector implemented. The first synthetic x86
campaign, repeated mechanism controls and complete-cost followup finished.
LLM and Arm production validation remain open. Results are retained privately in
`local-artifacts/contention-20261117/`, with a raw evidence archive and digest list.

Completed checks: 45 focused pytest tests passed, and 24 golden-path unittest
checks passed separately with some overlap. No AWS instance was provisioned.
Initial source and all previous manuscript evidence remain unchanged.

The 36-case campaign established approximately 3.0% gross geometric speedup on
one synthetic kernel. The 100-use amortization estimate was negative after probe
cost, even before initial metadata and training costs. The new pre-observation
cost gate was added after this result and requires fresh held-out validation.

## Questions and scope

Historical failure attribution remains open. The synthetic calibration does not
explain why the original eight-thread LLM capacity rule lost to sixteen threads.
`docs/CAPACITY_RULE_CAUSAL_PROTOCOL.md` specifies a separate prospective test.

Separate CPU scheduling and synchronization waiting from shared-cache or memory
interference using controlled placement and working-set interventions. These are
potentially overlapping mechanisms. Generic cache misses and backend stalls alone
cannot identify a DRAM stall mechanism. Retain raw events, event definitions,
counter scheduling fractions, trace loss, CPU identity and missing capabilities.

Implement a contention-aware selector calibrated only on training workloads.
Freeze its inputs, candidates, machine identity and model digest before opening
the 36 held-out workload scenarios. Compare default, a static configuration,
a capacity rule and the selector on matched randomized blocks. Include probe and
selection costs. Do not count repetitions as independent workloads.

## Phases

1. Inspect existing evidence and host capabilities without changing sysctls.
2. Add opt-in Linux perf collection through the existing budget runner, trace
   parsing, event quality checks, and explicit unavailable metrics.
3. Add a versioned calibrated selector with disjoint split checks, conservative
   fallback, target identity checks and net-cost accounting.
4. Validate on controlled synthetic mechanisms first. This is calibration evidence,
   not an LLM or Arm production result. Randomize order and preserve failures.
5. Measure 36 held-out scenarios only after the protocol and selector are frozen.
   Report paired uncertainty, regressions, correctness, all four monitoring modes
   and unavailable counters. Stop claiming a mechanism when controls fail.
6. Review mechanism identification and portability before revising the paper.

MSI is an authorized on-demand x86 worker with other services. Use a bounded CPU
subset and bounded timeouts. Never stop unrelated services. System-wide tracing
requires explicit command-level opt-in and PID filtering. Do not change host-wide
perf permissions or scheduler statistics. AWS experimentation was authorized by the
user, but Arm production evidence still requires an actual Arm target and working
PMU access. Preserve previous manuscript source and raw data unchanged.

## Measurement contract

- Wall time and useful work are separate from PMU and tracing diagnostics.
- Missing, denied, not supported, not counted and multiplexed events remain distinct.
- Report run-queue delay and futex syscall duration separately. Futex duration is
  not automatically blocked time or synchronization overhead.
- Trace wakeups are attributed by payload PID, not the emitter PID.
- Negative results and invalid measurements remain in the run ledger.
- Monitoring overhead is an observed distribution, not a promised threshold.
- Synthetic 36-case selector validation does not establish 36 LLM workload gains.
