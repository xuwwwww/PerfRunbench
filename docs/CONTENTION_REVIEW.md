# Contention extension review

The new instrumentation and selector are research tools. The existing manuscript
and its measured source were not rewritten. No new LLM claim was established by
the synthetic campaign.

The historical capacity-rule failure has not been attributed to cache
interference. The synthetic selector changes waiting policy at fixed thread
count and does not evaluate the original LLM rule's thread choices. See
`docs/CAPACITY_RULE_CAUSAL_PROTOCOL.md` for the original counterexample,
competing explanations and required attribution controls.

## Claims the first campaign can support

- The collector obtained real scheduler and hardware-counter evidence on the
  inspected Intel host, with explicit permission and event-quality information.
- A frozen nearest-context selector transferred between registered training and
  held-out working-set sizes within the same synthetic kernel and known background
  categories. Selection preceded every candidate comparison.
- Expensive observation can erase a small execution-time improvement. Diagnostic
  and selection costs need separate accounting and a declared reuse horizon.

## Claims it cannot support

- A 36-application, 36-model or 36-LLM-workload improvement.
- A measured Arm result, cross-architecture transfer or validated Arm event mapping.
- Universal low monitoring overhead, especially for short jobs with trace startup.
- A causal decomposition of every stalled cycle into scheduling, synchronization,
  LLC capacity and DRAM bandwidth.
- A guarantee that changing OpenMP waiting policy preserves LLM outputs.
- A production-ready learned configuration selector or novel learning algorithm.

## Integrity and controls

The train/holdout split changes working-set sizes but keeps the program, operation
type, two-thread placement and six background types. It therefore tests interpolation
within one family. The three timing blocks were randomized locally within each
scenario, while scenario order was randomized once. They are not three independently
provisioned machines. The global static profile uses training labels only. Its
training dataset is shared with the selector. Default and the capacity rule
coincide in this fixed-thread experiment, so a separate capacity-rule advantage
cannot be claimed.

The first campaign measured execution and decoding costs after initial run metadata
creation. Its amortized net metric omits this setup and offline training. A later
collector fix starts the clock before metadata, and an independent bare-executable
overhead followup measures the complete function call. Historical costs are not
backfilled. The initial campaign's overhead phase also overlapped one short perf
option capability probe. Treat that initial overhead table as provisional and use
the separate complete-cost experiment for monitoring claims.

Kernel checksums check deterministic integer work. They are not an LLM semantic
correctness test. Counters include startup and speculative/prefetch events. The
Intel L3-miss stall event counts concurrent execution stalls and outstanding
demand misses. Concurrency alone does not prove exclusive causal attribution.

The same-core compute control changes runnable competition. The other-core compute
control retains package activity without intentionally sharing a target CPU. Cache
and streaming controls share an LLC and memory controller on the tested host.
Thermals, frequency, SMT sibling activity and existing desktop services remain
possible confounders. Tracing itself can perturb these observations.

## Required next evidence for the paper

1. Freeze an LLM-specific scenario manifest and public tasks with a justified
   workload split. Do not rename synthetic cases into LLM evidence.
2. Repeat default, global static, capacity rule and context selection under the
   same CPU placement, query corpus, model digest, decoding policy and quality checks.
3. Measure full probe and configuration-application costs. Evaluate a pre-observation
   cost gate on fresh held-out cases. The newly implemented gate was not part of v1.
4. Test unseen interference types and a second real machine. Calibrate each PMU
   using its own event definitions and noise distribution.
5. Separate LLC capacity from bandwidth with different cache domains, bandwidth
   measurements or a controlled bandwidth intervention if the hardware supports it.
6. Keep non-beneficial selections, unavailable events, trace loss, failures and
   regressions in all summaries. Publish only reviewed/redacted system traces.

Until those measurements exist, positive synthetic execution-time transfer is a
calibration result. It does not establish the main LLM manuscript's research claim.
