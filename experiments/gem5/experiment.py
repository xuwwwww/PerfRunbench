"""Frozen scenario grid and policy for the gem5 transition experiment."""
from dataclasses import dataclass
from itertools import product

GEM5_COMMIT = "c8222cc67a399bfc01e8658dd14b30d5bfd634f9"
EPOCH_NS = 48_000
WARM_EPOCHS = 2
WAYS = 8
FULL_LIMIT = 8
REDUCED_LIMIT = 4
CYCLE_TICKS = 500

SERVICE_CYCLES = {"sample": 100, "decide": 200, "limit": 80, "mask": 250}
TRANSITIONS = {
    "foreground_to_stream": (("hot", "hot"), ("stream", "hot")),
    "foreground_to_hot": (("stream", "hot"), ("hot", "hot")),
    "background_to_stream": (("hot", "hot"), ("hot", "stream")),
    "background_to_hot": (("hot", "stream"), ("hot", "hot")),
}
MIXED = {
    "shared": (False, False),
    "telemetry": (True, False),
    "fixed_ways": (False, True),
    "joint": (True, True),
}
ARMS = (*MIXED, "solo_foreground", "solo_background")


@dataclass(frozen=True)
class Scenario:
    name: str
    transition: str
    hot_kib: int
    background_period_ns: int
    post_epochs: int

    def patterns(self, post):
        return TRANSITIONS[self.transition][int(post)]


def scenarios():
    for transition, footprint, gap, dwell in product(TRANSITIONS, (16, 32, 48), (5, 30), (3, 6)):
        yield Scenario(f"{transition}-{footprint}k-{gap}ns-{dwell}e", transition, footprint, gap, dwell)


def smoke_scenarios():
    return [
        Scenario("smoke-foreground-to-stream", "foreground_to_stream", 24, 12, 2),
        Scenario("smoke-background-to-stream", "background_to_stream", 40, 22, 4),
    ]


def address_pattern(case, role, pattern):
    period_ns = 8 if role == 0 else case.background_period_ns
    if pattern == "off":
        return 0, 1, period_ns * 1000
    if pattern == "stream":
        return 32768, 1, period_ns * 1000
    return (case.hot_kib if role == 0 else 16) * 16, 17, period_ns * 1000


def choose(counters, partition, previous_ways):
    foreground_hits, foreground_misses, background_hits, background_misses = counters
    foreground_refs = foreground_hits + foreground_misses
    background_refs = background_hits + background_misses
    if min(foreground_refs, background_refs) < 128:
        return FULL_LIMIT, previous_ways
    foreground_mp = foreground_misses / foreground_refs
    background_mp = background_misses / background_refs
    limit = REDUCED_LIMIT if background_mp >= 0.90 and foreground_mp >= 0.20 else FULL_LIMIT
    if not partition:
        return limit, 0
    if background_mp >= 0.90 and foreground_mp < 0.80:
        return limit, 6
    if foreground_mp >= 0.90 and background_mp < 0.80:
        return limit, 2
    if max(foreground_mp, background_mp) <= 0.50:
        return limit, 4
    return limit, previous_ways


def expected_masks(ways):
    mask = (1 << WAYS) - 1
    if ways == 0:
        return [mask, mask]
    foreground = (1 << ways) - 1
    return [foreground, mask ^ foreground]
