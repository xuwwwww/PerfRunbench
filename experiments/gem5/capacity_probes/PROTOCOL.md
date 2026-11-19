# Capacity probes and throughput safeguards

This protocol precedes pilot or held-out observations. It tests the failure
mode seen in the frozen 48-scenario experiment, without changing that corpus
or its original controller.

The new grid crosses four ordered locality transitions, foreground hot
footprints of 20/28/44/52 KiB, background request gaps of 7/14/22 ns, and
post-transition dwell lengths of four/eight 64 us windows, giving 96
distinct scenarios. The background hot footprint is 16 KiB. Seed-free
memory clients use the original pinned gem5 classic timing cache and memory
model. Address sequences and phase changes are set by the driver. The policy
receives hit/miss and completed-response counts, never the workload phase
label or the declared working-set size. Two out-of-grid scenarios qualify
the interfaces and are excluded from estimates.

All policies are compared with fixed 4/4 ways and full sharing. The adaptive
policies start at 4/4 and use the same request issue limit. Every second
control window, the probe policies temporarily permit both streams to fill
any of the eight ways. The probe lasts 18 us. Discard its first 12 us from
the classification evidence, then count completions and demand hits/misses
in the final 6 us. Restore the original mask before comparing candidates.
The cache is live throughout and lines filled during a probe can remain
resident. The number of such fills is part of the treatment.

A capacity rescue requires at least 128 demand references in both samples,
at least 0.35 hit fraction under the broader mask, and at least a 0.25
absolute increase over the restricted sample. Use an enlarged share or a
shared allocation on that evidence. Otherwise use the preceding experiment's
miss-rate rule. Measure each candidate after an 8 us settling interval.
Approve it only when each client's 6 us completion count is at least 95%
of its pre-probe restricted count and their combined count rises by at
least 0.5%. Roll back other candidates immediately. The rule uses online
comparators and does not consult the solo references.

The comparisons include probes with safeguards, the same safeguards without
probes, identical probe access with its observations hidden from selection,
and probes with the throughput acceptance rules disabled. The no-probe arm
waits through the same scheduled probe interval while retaining its mask.
The blinded arm can change ways using restricted counters only. Solo
references provide slowdown denominators for the finished experiment only.
All charged intervals, including probing, fills, trials and rollback,
contribute to measured completed responses per simulated second.

Use the paired geometric mean of total throughput ratios. Also report the
geometric mean of normalized total throughput ratios. Compute worst-case
slowdown as the maximum across both clients and all scenarios of
solo throughput / mixed throughput - 1. Report each policy's maximizing
case, as well as P95 and the ratio confidence interval. Use paired scenario
bootstrap intervals. No target is a pass criterion.
