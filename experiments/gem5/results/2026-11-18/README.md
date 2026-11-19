# Original 48-scenario gem5 evaluation

This study ran 288 formal synthetic timing-cache simulations. The controller
reduced aggregate throughput by 4.13% against sharing (paired descriptive
bootstrap 95% interval -6.17% to -2.24%). The P95 slowdown ratio against
matched solo execution was 1.338x for joint control and 1.013x for sharing.
Its telemetry-times-way-allocation normalized-throughput interaction was
0.9891x (0.9738x to 1.0038x). The local evaluation did not establish positive
joint synergy.

The capacity-probe redesign uses a separate 96-scenario registry. See its
[results](../../capacity_probes/results/2026-11-19/README.md).

This folder contains the frozen registry, every scenario-level rate and
slowdown, aggregate estimates and the plotted ablation. The simulator is the
pinned classic timing model described by the [protocol](../../PROTOCOL.md).
