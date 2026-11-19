# Tuning search cost and payback

The fastest observed configuration is useful only when its benefit is large
enough for the work that remains. Record both the workload time and the cost of
finding and confirming that configuration.

Let `B` be one complete job with the baseline setting, `T` the same job with a
confirmed tuned setting, `S` the total search cost (warm-up, all candidates,
failures, confirmation, and application), and `K` the number of comparable jobs
that can use the setting. All terms below are elapsed time in one unit.

```text
baseline total          = K × B
tune and reuse total    = S + K × T
net time saved          = K × (B − T) − S
strict payback          = K × (B − T) > S
```

For example, a job that falls from 10 to 8 minutes saves 2 minutes per run. If
search costs 3 minutes, the first run takes 11 minutes including search, so it
is slower overall. Two comparable runs take 19 minutes with one search versus
20 minutes without tuning. Use the CLI to compute the scenario:

```bash
perfrunbench payback --baseline-minutes 10 --tuned-minutes 8 --search-minutes 3 --jobs 2
perfrunbench payback --baseline-minutes 10 --tuned-minutes 8 --search-minutes 3 --jobs 2 --json
```

`payback` performs arithmetic on supplied complete-job times. It does not
measure those times, predict whether the next job is the same, or validate a
cached recommendation. If tuned time is no shorter, the output reports no
payback. Equality is break-even, not net savings.

## Estimate before spending the whole search budget

1. State the remaining comparable job count or processing volume and the
   maximum acceptable search time. If only one short job remains, a long
   search has little room to pay back.
2. Measure a representative baseline job. If a full job is expensive, use a
   pilot slice to screen candidates, then confirm the winner on a complete
   job. Slice throughput is not automatically full-job wall time.
3. Set a hard search budget. After a pilot, calculate payback with a
   conservative tuned-time estimate and include time already spent. Stop when
   even a plausible improvement cannot recover the remaining search cost.
   During search, compare *additional* search time against the extra savings
   expected beyond the best confirmed setting; past spending is a sunk cost.
4. Reuse only when the target, model, runtime, input shape, and measurement
   protocol remain compatible. Re-measure after a relevant change.

For cost in money, add machine price, power, queueing, and transfer time
separately. A faster job can still be more expensive on a different machine.
An optimum is only the best *observed eligible candidate* under the tested
budget and workload, not a global guarantee.

## Evidence example

The historical T4g.small synthetic PyTorch experiment in
`docs/results/T4G_TRAINING_VISUAL_EVIDENCE.md` records 9.7446 minutes of
search-budget elapsed time and 12 paired confirmations with median throughput
14,430 to 33,275 samples/s. Assuming a future fixed-work baseline job takes
10 minutes and duration scales inversely with that measured throughput, the
tuned job would be about 4.34 minutes and payback would start at two jobs.
This is a scenario: the experiment did **not** measure a complete ten-minute
training job. Data loading, validation, convergence, and I/O can change the
ratio. Measure complete jobs before claiming an actual payback threshold.
