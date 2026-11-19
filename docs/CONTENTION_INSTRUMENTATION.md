# Linux contention instrumentation

Status: implemented opt-in collection and an experimental calibrated selector.
Real synthetic validation is separate from LLM and Arm production evidence.

## Collection

```sh
perfrunbench contention inspect --output capabilities.json
perfrunbench contention collect --mode counters --output local-artifacts/pmu -- ./workload
perfrunbench contention collect --mode combined --allow-system-trace \
  --memory-stall-event cycle_activity.stalls_l3_miss:u \
  --event-definition https://github.com/intel/perfmon/blob/main/SKL/events/skylake_core.json \
  --output local-artifacts/trace -- ./workload
```

The example memory event is Intel-model-specific. Inspection tests availability,
but event interpretation still requires the matching CPU model and vendor
definition. The registered MSI campaign checks GenuineIntel model 158 and Intel's
mapfile. Never apply this event name or its calibration thresholds to Arm.

The collector wraps the existing budget runner, preserving timeout, process-tree
cleanup, stdout, stderr and execution manifests. It does not change sysctls,
governors or shared tracing configuration. The direct ABI probe tests calling-
thread hardware-event permission even if the perf executable is absent.

Scheduler capture uses per-command system-wide perf events because wakeups can
originate outside the measured CPU mask. Explicit opt-in and permission are
required. The trace parser postfilters a recorded process tree and retains raw
evidence. Raw system-wide traces contain unrelated task names and must stay
private until reviewed for publication. Tracing under sudo is an operator action,
not an automatic privilege escalation by the library.

## Signal meaning

- `runqueue_delay_seconds`: observed runnable intervals from wakeup or runnable
  preemption until switch-in, summed over target threads.
- `observed_cpu_seconds`: observed complete on-CPU intervals over those threads.
- `futex_wait_syscall_seconds`: successful FUTEX_WAIT or FUTEX_WAIT_BITSET syscall
  durations. This includes queue delay and on-CPU work.
- `futex_sleep_seconds`: sleeping intervals observed inside a futex wait, ending
  at wakeup. It does not include active spinning or every synchronization path.
- `cache_misses_per_ki`: valid command-wide generic cache misses divided by
  instructions, scaled by 1,000. The generic event's cache level and semantics
  depend on the PMU mapping.
- `memory_stall_cycles_fraction`: an explicitly supplied architecture-specific
  event divided by cycles. Generic backend stalls are not substituted for it.

Trace-boundary intervals are censored and counted. Lost events and unparsed event
lines invalidate interval totals. Missing events and events scheduled less than
90% of their enabled time have null feature values. Raw counts, status and running
fractions remain available. Event ratios use one simultaneous perf group.
Zero observed waits in a valid trace means no covered wait was seen, not that the
application has no synchronization. Counts include launcher and executable startup.

## Selector

`contention fit --evidence training.json --output selector.json` expects a versioned
evidence object with `identity_digest`, `default`, `heldout_ids` and `rows`. Each
training row identifies workload, `split: train`, configuration, host digest,
correctness, positive wall time and the shared default-probe feature vector.
Every candidate requires three observations in every training scenario.

The selector uses nearest standardized log context to reuse a candidate that
improved its training scenario by at least 3%. A model digest freezes examples,
thresholds and held-out IDs. Missing signals, different hardware identity,
unseen contexts and unamortized probe costs trigger default fallback. The model
is an experimental selector, not a causal classifier of interference.

```sh
perfrunbench contention select --model selector.json --context context.json --expected-executions 100
```

The context object contains `identity_digest`, `features`, `probe_seconds` and
`application_seconds`. Four features are runnable-wait fraction, futex-sleep
fraction, misses per thousand instructions and a verified memory-stall fraction.
Fractions normalize observed queue, CPU and futex-sleep totals. These totals are
not exhaustive per-thread wall accounting. A trace feature schema and PMU event
definitions must remain consistent with calibration. The experiment freezes their
module digests. Fitting and selecting never runs a workload or silently changes
system settings. The application must explicitly apply the returned profile.

`contention plan-probe` can reject an expensive observation before execution,
using a measured full-call probe-cost bound and the median opportunity across
training contexts, including zero-gain contexts. This was added after campaign v1
exposed an amortization problem. It has unit coverage but no fresh held-out
performance validation. It is not credited to campaign v1 results.

## Reproduction and interpretation

See `experiments/contention/PROTOCOL.md` and `docs/CONTENTION_RESEARCH_PLAN.md`.
The x86 campaign changes OpenMP waiting policy with the same two threads and CPU
placement. It tests 36 held-out working-set/background scenarios from one kernel.
It cannot be reported as a 36-application or 36-LLM-workload evaluation.

Monitor overhead must include off, counters, trace and combined controls. Report
kernel-internal and full collection times separately. Full collection includes
startup, shutdown, trace drain and decoding. One-time diagnostic probes can be
amortized over an explicitly declared reuse horizon, but their raw cost remains
reported. Search/training costs are separate and are not zero.

## Primary documentation

- [Linux perf event ABI](https://man7.org/linux/man-pages/man2/perf_event_open.2.html)
- [Upstream perf stat documentation](https://github.com/torvalds/linux/blob/master/tools/perf/Documentation/perf-stat.txt)
- [Kernel trace event field formats](https://docs.kernel.org/trace/events.html)
- [Intel CPU model to event-table mapping](https://github.com/intel/perfmon/blob/main/mapfile.csv)
- [Intel Skylake-family event definitions](https://github.com/intel/perfmon/blob/main/SKL/events/skylake_core.json)
