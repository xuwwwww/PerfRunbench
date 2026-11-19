# Joint CPU placement and LLC allocation

Status: implementation started on 2026-11-18. Requested percentage values are
targets, not measured results. Previous data and manuscript source stay immutable.

## Deliverables and measured-result gates

Implement Linux resctrl-backed LLC masks jointly with per-thread CPU placement,
a bounded adaptive allocator, a frozen 192-case two-platform protocol, held-out
evaluation, background slowdown accounting and full amortized controller costs.
Reuse the existing process runner, atomic artifacts and lifecycle conventions.

Local/fixture tests do not establish cache-allocation performance. A real run must
verify a mounted resctrl filesystem, writable L3 allocation masks, sufficient
classes of service, actual process/thread placement and mask readback on each
server. Missing CAT/MPAM capability blocks LLC experiments. Working-set stress or
CPU placement cannot substitute for hardware cache allocation.

## Current access findings

- MSI: Intel i7-8750H, no exposed RDT/CAT flags, no resctrl mount or L3 allocation
  files. This is a measured unsupported-target finding, not a second server result.
- AWS login was restored. The us-east-1 standard on-demand quota is 16 vCPUs.
  Candidate metal servers require a separate capability, price and quota check.
- No new paid instance has been launched for this phase.
- The user's approved cloud cap, remaining credits and accounting reserve are
  recorded in ignored local artifacts. No account financial data is published.
- AWS Pricing API reported Linux us-east-1 c5.metal USD 4.08/hour and m5.metal
  USD 4.608/hour. Both candidates require 96 vCPUs. A quota increase to 96 was
  submitted, request status CASE_OPENED. Support acknowledged internal review.
  Other inspected regions have 5 or 16 vCPUs.

## Implementation phases

### Parallel CPU-only pilot while CAT hardware is unavailable

Regional quota inspection found no enabled region with enough standard vCPUs
for the candidate metal hosts. Run a separate no-cloud-cost MSI pilot with a
public small Qwen model and the existing measurement adapter. Use only training
tasks, preserve exact answer correctness and effective cache-reuse readbacks,
and compare fixed-thread shared versus disjoint CPU placement under two native
background families in randomized repeated blocks. This calibrates the request,
job-cohort and cleanup paths before expensive hardware measurement. It neither
counts toward the 192 CAT cases nor reproduces the historical C7g experiment.
Keep MSI's existing services running and label their possible interference.
Freeze the model revision, file hashes, runtime binary and protocol before work.

### Hardware allocation campaign

### Authorized C7g CPU-only campaign, 2026-11-18

The user explicitly requested execution under the existing USD 100 total cap.
Provision one 16-vCPU C7g with a four-hour stop deadline, bounded encrypted root
disk, IMDSv2 and SSH restricted to the controller IP. Preserve authenticated SSH
host-key evidence. Reuse the preserved Arm runtime and original public Qwen model
where verifiable. Run model and cache-contract calibration before primary work.
Then measure shared/CPU-isolated placement crossed with fixed/runtime-selected
configuration, a separate held-out CPU selector evaluation and matched monitoring
cost where signals are actually available. Freeze CPU-only inputs and analysis
separately from the CAT registry. Do not change the historical frozen evidence.
Download and hash-verify outputs before deleting owned cloud resources. This
campaign cannot establish LLC allocation effects or historical cache causality.

1. Read-only CPU/LLC discovery and a run eligibility report.
2. Cooperative locked resctrl groups, validated contiguous masks, thread-specific
   affinity, transactional rollback and durable restoration journal. Do not change
   root schemata or unrelated groups. Report possible OS/default-group overlap.
3. Bounded feedback allocator over a declared CPU/cache candidate set. Include a
   background slowdown constraint, hysteresis, minimum observation windows,
   correctness/measurement validity gates and rollback after rejected changes.
4. Freeze train and held-out IDs, actual input hashes, policies, candidate search
   budget, hardware identity and analysis before measurement.
5. Evaluate two distinct validated server platforms. The intended primary grid is
   two platforms x eight held-out LLM workload cohorts x four background families
   x three background concurrency levels = 192 platform/workload configurations.
   Repetitions and tested policies are additional observations, not more cases.
   Each server contributes 96 cases. Training uses separate input/task IDs.
6. Compare unmodified sharing, CPU placement only, LLC allocation only, fixed
   joint allocation, adaptive CPU-only and adaptive joint allocation. Include
   scheduler/synchronization-only versus memory-signal ablation when calibrated
   PMU signals are available. Preserve all policies and negative outcomes.

## Outcome definitions

Inference throughput is valid output tokens divided by the measured useful cohort
duration, with input processing included and correctness reported separately.
Also report request completion time and end-to-end useful rate after control cost.
Background slowdown is a matched same-work completion-time ratio to an isolated
background execution, minus one. The reported worst scenario is the maximum of
per-scenario repeated estimates, not an omitted outlier or an average renamed worst.
Record mean, tail, all failed/incomplete jobs and uncertainty.

Monitoring, policy decisions, trial configurations, application, transition,
rollback and quality checks are charged. Report cold and steady-state paths,
full-call timing, actual elapsed windows and any modeled reuse horizon. The 1.3%
target is not a threshold used to delete unfavorable observations.

Hardware target percentages (+19.6%, +11.8%, 31% to 14%, 1.3%) have no supporting
measurement yet. Results must be recalculated from raw records and may be negative.
