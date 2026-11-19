"""Online capacity-probe policy and disjoint scenario registry."""
from itertools import product
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiment import Scenario, TRANSITIONS, address_pattern, choose, expected_masks

WINDOW_NS = 64_000
WARM_WINDOWS = 2
PROBE_INTERVAL = 2
SETTLE_NS = 8_000
SAMPLE_NS = 6_000
PROBE_WARM_NS = 12_000
SERVICE_CYCLES = {"sample": 100, "decide": 200, "mask": 250}
ARMS = ("shared", "fixed", "no_probe", "probe_blind", "no_safeguard", "full",
        "solo_foreground", "solo_background")
ADAPTIVE = ARMS[2:6]
PROBES = ("probe_blind", "no_safeguard", "full")


def scenarios():
    for transition, footprint, gap, dwell in product(TRANSITIONS, (20, 28, 44, 52), (7, 14, 22), (4, 8)):
        yield Scenario(f"{transition}-{footprint}k-{gap}ns-{dwell}w", transition, footprint, gap, dwell)


def smoke_scenarios():
    return [Scenario("probe-smoke-a", "foreground_to_hot", 24, 10, 3),
            Scenario("probe-smoke-b", "background_to_stream", 40, 18, 5)]


def hit_fractions(counters):
    result = []
    for offset in (0, 2):
        hits, misses = counters[offset:offset + 2]
        references = hits + misses
        result.append(hits / references if references >= 128 else None)
    return result


def rescued_roles(restricted, expanded):
    before, after = hit_fractions(restricted), hit_fractions(expanded)
    return [role for role in (0, 1) if before[role] is not None and after[role] is not None
            and after[role] >= .35 and after[role] - before[role] >= .25]


def candidate(restricted, current, probe=None):
    if probe is not None and rescued_roles(restricted, probe):
        return 0
    return choose(restricted, True, current)[1]


def accept(baseline, trial):
    return (min(baseline) >= 1
            and all(a >= .95 * b for a, b in zip(trial, baseline))
            and sum(trial) >= 1.005 * sum(baseline))
