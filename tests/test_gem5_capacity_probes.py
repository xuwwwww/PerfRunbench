"""Regression checks for capacity evidence and per-client throughput protection."""
from experiments.gem5.capacity_probes.policy import (
    accept, candidate, rescued_roles, scenarios, smoke_scenarios,
)
from experiments.gem5.experiment import scenarios as old_scenarios


def test_new_grid_disjoint_and_complete():
    current = list(scenarios())
    assert len(current) == len({c.name for c in current}) == 96
    identity = lambda c: (c.transition, c.hot_kib, c.background_period_ns, c.post_epochs)
    assert not set(map(identity, current)).intersection(map(identity, old_scenarios()))
    assert not set(map(identity, current)).intersection(map(identity, smoke_scenarios()))


def test_probes_require_reuse_with_enough_evidence():
    restricted = [0, 400, 380, 20]
    assert candidate(restricted, 2) == 2
    assert rescued_roles(restricted, [220, 180, 390, 10]) == [0]
    assert candidate(restricted, 2, [220, 180, 390, 10]) == 0
    assert not rescued_roles(restricted, [60, 40, 390, 10])
    assert not rescued_roles(restricted, [100, 300, 390, 10])


def test_guard_cannot_trade_away_one_client_for_aggregate_gain():
    assert not accept([1000, 1000], [900, 1400])
    assert accept([1000, 1000], [950, 1100])
    assert not accept([1000, 1000], [1000, 1000])
    assert not accept([0, 1000], [100, 1500])
