# One-host Arm CPU contention evaluation

The C7g.4xlarge exposes 16 Neoverse V1 vCPUs. This campaign completed 36
held-out resource/input configurations with three blocks each. The audit
checks 432 windows, 472 native LLM requests and 403,760 background cohort
completions. It uses the pinned Qwen2.5-7B model and archived Arm runtime.

| Selector comparator | Geometric rate gain | Hierarchical descriptive 95% bootstrap |
| --- | ---: | ---: |
| CPU-count thread rule | +14.25% | +4.83% to +25.08% |
| Training-selected fixed 8-thread profile | +1.44% | -0.24% to +3.87% |
| Fixed 16 threads | +24.19% | +14.70% to +34.60% |

Removing the runnable-wait feature leaves all 108 selections identical.
Measured per-pair PMU full-call overhead is 0.94% and 1.12%. Trace-only
overhead averages 19.25%, and tracing plus a supported counter pair costs
about 22%. Unsupported larger groups are retained in the summaries.

CPU placement and the native model/runtime are measured on one host.
The joint CPU/LLC hardware-allocation campaign remains unmeasured.
The historical eight-versus-sixteen-thread reproduction changes ranking in
one of three blocks and does not establish cache interference as its cause.

The [CPU analysis](derived/c7g-cpu/summary.json), [row data](derived/c7g-cpu/heldout_rows.csv),
[request audit](derived/c7g-cpu/raw-audit.json), [PMU study](derived/c7g-pmu/summary.json),
[scheduler study](derived/c7g-trace/summary.json) and
[reproduction](derived/c7g-capacity/summary.json) retain all reported estimates.
