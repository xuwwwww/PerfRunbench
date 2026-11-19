# Running the capacity-probe study

Use the existing pinned gem5 binary with the qualified PrbPartitionManager,
PrbWayPolicy, PrbTelemetry and PrbTraffic interfaces from the parent control
directory. The campaign freezes and copies source files before executing
arms and preserves config.ini and stats.txt from every subprocess.

```sh
python3 campaign.py --gem5 /path/to/build/PRB/gem5.fast --out /path/to/smoke --smoke
python3 evaluate.py --root /path/to/smoke --out /path/to/smoke-audit --smoke
python3 campaign.py --gem5 /path/to/build/PRB/gem5.fast --out /path/to/campaign
python3 evaluate.py --root /path/to/campaign --out /path/to/derived
python3 plot.py --summary /path/to/derived/summary.json --out /path/to/figures
```

Six counter reads and two decisions are charged for each trial, together
with every actual runtime mask write. The tick accounting is verified
against the complete window boundaries and gem5 simTicks. The evaluator
replays candidates from restricted and broad-mask counters, replays the
per-client acceptance test, verifies mask write/readback chains, and
checks the monitor's final totals against native cache demand counters.
The baseline with probe information hidden keeps the broad-mask schedule
but derives candidates only from the restricted sample. Its trajectories
can diverge after different decisions, as with the other policy arms.
