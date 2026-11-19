"""Run one paired scenario arm in the pinned gem5 timing model."""
import argparse
import json
from pathlib import Path
import sys
import time

import m5
from m5.objects import (
    AddrRange, IOXBar, LRURP, NoncoherentCache, PrbPartitionManager,
    PrbTelemetry, PrbTraffic, PrbWayPolicy, Root, SimpleMemory,
    SrcClockDomain, System, VoltageDomain,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experiment import (
    ARMS, CYCLE_TICKS, EPOCH_NS, FULL_LIMIT, MIXED, SERVICE_CYCLES,
    WARM_EPOCHS, WAYS, address_pattern, choose, expected_masks, scenarios, smoke_scenarios,
)


def run(case, arm, cost_scale):
    telemetry, partition = MIXED.get(arm, (False, False))
    solo_role = ARMS.index(arm) - len(MIXED) if arm not in MIXED else None
    system = System(
        mem_mode="timing",
        clk_domain=SrcClockDomain(clock="2GHz", voltage_domain=VoltageDomain()),
        mem_ranges=[AddrRange("16MiB")],
        cache_line_size=64,
    )
    system.front = IOXBar(width=64)
    system.back = IOXBar(width=64)
    system.system_port = system.front.cpu_side_ports
    system.way_policy = PrbWayPolicy(associativity=WAYS)
    system.partition_manager = PrbPartitionManager(
        partitioning_policies=[system.way_policy]
    )
    system.llc = NoncoherentCache(
        size="64KiB", assoc=WAYS, tag_latency=6, data_latency=10,
        response_latency=4, mshrs=24, tgts_per_mshr=4, write_buffers=8,
        replacement_policy=LRURP(),
        partitioning_manager=system.partition_manager,
    )
    system.llc.cpu_side = system.front.mem_side_ports
    system.llc.mem_side = system.back.cpu_side_ports
    system.memory = SimpleMemory(
        range=system.mem_ranges[0], latency="75ns", bandwidth="8GiB/s",
    )
    system.memory.port = system.back.mem_side_ports
    system.clients = [
        PrbTraffic(stream_id=role, base_addr=role * 8 * 1024**2)
        for role in (0, 1)
    ]
    for client in system.clients:
        client.port = system.front.cpu_side_ports
    if telemetry:
        system.monitor = PrbTelemetry(cache=system.llc)
    root = Root(full_system=False, system=system)
    m5.ticks.setGlobalFrequency("1THz")
    m5.instantiate()

    epoch_ticks = EPOCH_NS * 1000
    current_ways = WAYS // 2 if partition else 0
    current_limit = FULL_LIMIT
    system.way_policy.configure(current_ways)
    previous_counters = [0] * 4
    rows = []
    controller_wall_ns = 0

    def patterns(post):
        return [
            address_pattern(case, role, pattern if solo_role in (None, role) else "off")
            for role, pattern in enumerate(case.patterns(post))
        ]

    def advance(ticks):
        if ticks:
            before = m5.curTick()
            event = m5.simulate(ticks)
            if m5.curTick() - before != ticks:
                raise RuntimeError(f"Simulation exited early: {event.getCause()}")

    initial = patterns(False)
    post = patterns(True)
    for client, settings in zip(system.clients, initial):
        client.setPattern(*settings)

    for index in range(WARM_EPOCHS + case.post_epochs):
        if index == WARM_EPOCHS:
            for client, old, new in zip(system.clients, initial, post):
                if old == new:
                    client.markPhase()
                else:
                    client.setPattern(*new)

        phase = "after" if index >= WARM_EPOCHS else "warm"
        before = [list(client.progress()) for client in system.clients]
        costs = {}
        counter_delta = None
        if telemetry and index:
            started = time.perf_counter_ns()
            observed = list(system.monitor.readCounters())
            counter_delta = [cur - prev for cur, prev in zip(observed, previous_counters)]
            if min(counter_delta) < 0:
                raise ValueError("Decreasing telemetry counter")
            previous_counters = observed
            next_limit, next_ways = choose(counter_delta, partition, current_ways)
            costs = {"sample": SERVICE_CYCLES["sample"], "decide": SERVICE_CYCLES["decide"]}
            if next_limit != current_limit:
                costs["limit"] = SERVICE_CYCLES["limit"]
            if next_ways != current_ways:
                costs["mask"] = SERVICE_CYCLES["mask"]
            controller_wall_ns += time.perf_counter_ns() - started
            delay_ticks = round(sum(costs.values()) * cost_scale * CYCLE_TICKS)
            if delay_ticks >= epoch_ticks:
                raise ValueError("Control delay exceeds epoch")
            advance(delay_ticks)
            started = time.perf_counter_ns()
            if "limit" in costs:
                system.clients[1].setLimit(next_limit)
            if "mask" in costs:
                system.way_policy.configure(next_ways)
            current_limit, current_ways = next_limit, next_ways
            readback = list(system.way_policy.readback())
            controller_wall_ns += time.perf_counter_ns() - started
        else:
            delay_ticks = 0
            readback = list(system.way_policy.readback())
        if readback[:2] != expected_masks(current_ways):
            raise RuntimeError("Way-mask readback mismatch")
        advance(epoch_ticks - delay_ticks)
        after = [list(client.progress()) for client in system.clients]
        if after[1][-1] != current_limit:
            raise RuntimeError("Background limit readback mismatch")
        rows.append({
            "index": index, "phase": phase, "tick_end": int(m5.curTick()),
            "responses": [new[1] - old[1] for old, new in zip(before, after)],
            "response_latency_ticks": [new[2] - old[2] for old, new in zip(before, after)],
            "masks": readback[:2], "foreground_ways": current_ways,
            "background_limit": current_limit, "telemetry_delta": counter_delta,
            "modeled_service": costs, "control_delay_ticks": delay_ticks,
        })

    final_masks = list(system.way_policy.readback())
    live_roles = range(2) if solo_role is None else (solo_role,)
    if any(final_masks[2 + role] == 0 for role in live_roles):
        raise ValueError("No actual cache victim searches for an active stream")
    if any(row["responses"][role] <= 0 for row in rows for role in live_roles):
        raise ValueError("No completed responses for an active stream")
    if len(rows) * epoch_ticks != m5.curTick():
        raise ValueError("Unexpected simulated end time")
    m5.stats.dump()
    result = {
        "case": case.name, "arm": arm, "modeled_cost_scale": cost_scale,
        "epoch_ticks": epoch_ticks, "ticks_per_second": 10**12,
        "controller_wall_ns": controller_wall_ns, "final_masks": final_masks,
        "final_counters": list(system.monitor.readCounters()) if telemetry else None,
        "total_responses": [int(client.progress()[0]) for client in system.clients],
        "result_origin": "gem5_classic_synthetic_timing_requests",
        "observations": rows,
    }
    (Path(m5.options.outdir) / "result.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__m5_main__":
    registry = {case.name: case for case in [*scenarios(), *smoke_scenarios()]}
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=registry, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--cost-scale", type=float, default=1)
    args = parser.parse_args()
    if not 0 <= args.cost_scale <= 20:
        parser.error("Cost scale must be between 0 and 20")
    run(registry[args.case], args.arm, args.cost_scale)
