# Gem5 cache allocation and workload transitions

The hardware corpus has two independent selectors and does not supply one
pooled 72-case estimate. This experiment isolates a shared-cache mechanism in
gem5 using synthetic, fixed-pattern memory clients. It does not model a real
Neoverse or Intel PMU or execute LLM inference.

Use gem5 v25.1.0.1 at c8222cc67a399bfc01e8658dd14b30d5bfd634f9. The classic
timing cache starts cold, warms with both clients, and keeps its state through
each transition. Partition every fill by the tagged stream ID. Read back both
way masks after every change. The controller samples prior-window counters and
cannot inspect future traffic. The equal split, shared allocation and adaptive
policies execute identical traffic scripts for a given case.

Freeze a 48-case matrix (four ordered changes in the two clients' locality,
three hot footprints, two pressure levels and two post-change dwell lengths).
Run all four combinations of telemetry and LLC allocation. Both telemetry-enabled
arms may adjust background outstanding-request limits. The telemetry-plus-ways
arm can also change the way split. The fixed-way arm uses equal partitions. Solo
references use the same traffic intervals with all cache ways and full issue
capacity. Report ordered switches explicitly and compare a no-telemetry fixed
partition to the adaptive joint arm.

Use completed responses per simulated second and per-client slowdown relative
to the exact matched solo phase. Report foreground throughput and aggregate
normalized throughput alongside P95 slowdown across client/case observations.
The paired log factorial interaction is
log(joint) - log(telemetry only) - log(ways only) + log(shared).
Accounting reports controller reads and actual mask writes plus explicit modeled
service cycles and host execution time separately. The cycle assumptions are
parameters, never measured hardware costs. Raw gem5 stats and execution logs
must remain available. Negative results and invalid runs remain visible.

## Reproduction

Use a writable Linux checkout of the pinned upstream gem5 tag. Put the four
files from `control/` in `src/prb_control/`. Configure `build_opts/PRB` with
`# RUBY is not set` and `# USE_SYSTEMC is not set` to use the timing-traffic
model without a guest ISA. Install SCons in an isolated tools directory and
place the upstream `ext/Kconfiglib/import` ahead of it on `PYTHONPATH`.

```sh
python3 -m SCons -j 6 --ignore-style --without-tcmalloc build/PRB/gem5.fast
python3 /path/to/experiments/gem5/run.py --gem5 "$PWD/build/PRB/gem5.fast" --out /path/to/smoke --smoke
python3 /path/to/experiments/gem5/run.py --gem5 "$PWD/build/PRB/gem5.fast" --out /path/to/campaign
python3 /path/to/experiments/gem5/analyze.py --root /path/to/campaign --out /path/to/derived
```

The two out-of-grid smoke cases qualify the timing ports, partition tags,
runtime way updates and telemetry bindings. Result runs contain gem5
`stats.txt` and `config.ini`, exact per-epoch phase completion counts,
observed counter deltas, mask readbacks and subprocess return codes.
The runner records the upstream commit and digests of the binary and all
control sources before starting the registered matrix.

The model has two deterministic request streams, a 64 KiB eight-way shared
classic cache, and a SimpleMemory store with fixed latency and service
bandwidth. The cache allocation restricts new fills. Existing lines can hit
after their way is reassigned. The learned signal is the previous epoch's
hit/miss counts. Both telemetry-enabled policies can change the background
in-flight limit. Only the joint policy may change way ownership.

Control operations take effect after an explicitly modeled delay at a
2 GHz control-clock rate. Requests keep running under the previous controls
during the delay. The declared service inputs are 100 cycles to sample,
200 to decide, 80 for an in-flight-limit update and 250 for a mask update.
This measures the behavior under those latency assumptions. The raw controller
call time is also recorded on the simulator host. Neither quantity measures
the implementation cost of a physical device or a real on-core PMU.
