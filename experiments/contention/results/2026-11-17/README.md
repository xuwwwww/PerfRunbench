# Intel OpenMP waiting-policy evaluation

Measured on an Intel Core i7-8750H Ubuntu compute host. Six held-out
working-set sizes cross six known background types, yielding 36 synthetic
kernel configurations. Three profiles and three scoring repetitions per
configuration produce 324 scored executions. The selector uses 36 separate
decision probes.

Gross geometric-mean speedup is 1.0301x against the default (descriptive
scenario-bootstrap 95% interval 1.0035x to 1.0662x) and 1.0259x against the
training-selected static profile (1.0035x to 1.0513x). A partial-cost model
amortizing the probe over 100 uses yields 0.9225x against the default.

The complete-call overhead followup found median increases of 33.79% for
counters and 1082.03% for tracing plus counters on these short jobs.
The scope is one synthetic OpenMP kernel. Native LLM data is reported by
the separate Arm campaign. See [the per-case data](derived/heldout.csv).
