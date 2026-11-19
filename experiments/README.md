# Measured contention and cache-control studies

The implementation and evaluation are organized as follows.

| Study | Execution platform | Evaluation |
| --- | --- | --- |
| [OpenMP waiting policy](contention/results/2026-11-17/README.md) | Intel i7-8750H, Ubuntu | 36 held-out configurations |
| [Native LLM runtime profiles](joint_allocation/results/2026-11-18/README.md) | C7g Neoverse V1, Linux Arm64 | 36 held-out configurations, three blocks |
| [Original cache controller](gem5/results/2026-11-18/README.md) | gem5 classic timing model | 48 transition scenarios, 288 executions |
| [Capacity probes and safeguards](gem5/capacity_probes/results/2026-11-19/README.md) | gem5 classic timing model | 96 transition scenarios, 768 executions |

The gem5 experiments use synthetic memory request streams. Their policies,
measured outcomes, ablations and limitations are documented with the results.
The joint CPU placement and LLC-allocation hardware backend is a prototype
whose 192-case two-platform proposal remains unmeasured.

All published CSV, JSON and figures are derived from the audited local
evidence. The source protocols record model or simulator identity.
