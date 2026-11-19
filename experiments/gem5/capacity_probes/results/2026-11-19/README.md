# Capacity probes on 96 gem5 transition scenarios

The full controller improves geometric-mean aggregate throughput by 3.91%
against fixed 4/4-way cache partitioning (paired descriptive bootstrap 95%
interval 2.60% to 5.37%). Worst client slowdown relative to matched solo
execution changes from 85.38% to 84.75%. P95 slowdown changes from 39.15%
to 37.77%.

The experiment contains 768 completed formal runs and 16 smoke runs.
Its pinned simulator is gem5 v25.1.0.1. It uses two synthetic timing-request
streams, a 64 KiB eight-way classic cache and SimpleMemory. The host was an
Intel i5-11300H workstation under WSL2. Interpret the results within that model.

| Full-controller comparator | Aggregate throughput change | 95% paired bootstrap |
| --- | ---: | ---: |
| Fixed partitioning | +3.91% | +2.60% to +5.37% |
| Shared cache | -0.70% | -0.99% to -0.43% |
| No capacity probes | +0.30% | -1.36% to +1.73% |
| Identical probe access with hidden probe data | -1.16% | -2.10% to -0.41% |
| Disabled throughput safeguard | +0.30% | +0.13% to +0.51% |

The intervals do not establish positive independent value from the probe
information. The blinded arm preserves the probe schedule and broad-mask
access rule. Policy trajectories can diverge after earlier decisions.
Probe-filled cache lines can survive mask restoration and affect later trials.
The reported 22 post-transition reuse detections establish local observed
hit-rate responses to relaxed capacity.

The modeled service fraction has median 0.586% and maximum 0.781% across
post-transition phases. Scheduled probe intervals occupy a separate 14.06%
of phase duration, with requests running throughout. Complete phase throughput
includes those intervals. Modeled service-cycle costs and host call timing
have different denominators.

See [all comparisons](derived/summary.json), [per-case rates](derived/case_rows.csv),
the [ablation figure](derived/figures/capacity_probe_ablation.png), and the
[observed reuse example](derived/figures/reuse_evidence.png).
The [frozen registry](protocol.json) records source and simulator digests.
[Verification](verification.json) records size and SHA-256 verification of all
6,306 original evidence files. The full raw archive is retained locally with
the recorded digest.
