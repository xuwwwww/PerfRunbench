"""Keep the cache live while probing capacity and accepting trial masks."""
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
from policy import (
    ADAPTIVE, ARMS, PROBES, PROBE_INTERVAL, PROBE_WARM_NS, SAMPLE_NS,
    SERVICE_CYCLES, SETTLE_NS, WARM_WINDOWS, WINDOW_NS,
    accept, address_pattern, candidate, expected_masks, rescued_roles,
    scenarios, smoke_scenarios,
)


def run(case, arm):
    enabled = arm in ADAPTIVE
    solo = ARMS.index(arm) - 6 if arm.startswith("solo_") else None
    system = System(
        mem_mode="timing",
        clk_domain=SrcClockDomain(clock="2GHz", voltage_domain=VoltageDomain()),
        mem_ranges=[AddrRange("16MiB")], cache_line_size=64,
    )
    system.front = IOXBar(width=64)
    system.back = IOXBar(width=64)
    system.system_port = system.front.cpu_side_ports
    system.way_policy = PrbWayPolicy(associativity=8)
    system.partition_manager = PrbPartitionManager(partitioning_policies=[system.way_policy])
    system.llc = NoncoherentCache(
        size="64KiB", assoc=8, tag_latency=6, data_latency=10, response_latency=4,
        mshrs=24, tgts_per_mshr=4, write_buffers=8, replacement_policy=LRURP(),
        partitioning_manager=system.partition_manager,
    )
    system.llc.cpu_side = system.front.mem_side_ports
    system.llc.mem_side = system.back.cpu_side_ports
    system.memory = SimpleMemory(range=system.mem_ranges[0], latency="75ns", bandwidth="8GiB/s")
    system.memory.port = system.back.mem_side_ports
    system.clients = [PrbTraffic(stream_id=i, base_addr=i * 8 * 1024**2) for i in (0, 1)]
    for client in system.clients:
        client.port = system.front.cpu_side_ports
    if enabled:
        system.monitor = PrbTelemetry(cache=system.llc)
    root = Root(full_system=False, system=system)
    m5.ticks.setGlobalFrequency("1THz")
    m5.instantiate()
    mask = 0 if arm in ("shared", "solo_foreground", "solo_background") else 4
    system.way_policy.configure(mask)
    service_ticks = 0
    host_control_ns = 0
    segments = []
    rows = []
    actions = []

    def advance(ns):
        if ns <= 0:
            return
        begin = m5.curTick()
        event = m5.simulate(int(ns * 1000))
        if m5.curTick() - begin != int(ns * 1000):
            raise RuntimeError("Early simulator exit: " + event.getCause())

    def charge(operation):
        nonlocal service_ticks
        ticks = SERVICE_CYCLES[operation] * 500
        advance(ticks / 1000)
        service_ticks += ticks

    def configure(new_mask, reason):
        nonlocal mask, host_control_ns
        if new_mask != mask:
            charge("mask")
            begun = time.perf_counter_ns()
            previous = mask
            system.way_policy.configure(new_mask)
            mask = new_mask
            host_control_ns += time.perf_counter_ns() - begun
            actions.append({"tick": int(m5.curTick()), "previous": previous,
                            "ways": mask, "reason": reason,
                            "readback": list(system.way_policy.readback())[:2]})
        if list(system.way_policy.readback())[:2] != expected_masks(mask):
            raise RuntimeError("Cache way readback disagrees with controller")

    def counters():
        nonlocal host_control_ns
        charge("sample")
        begun = time.perf_counter_ns()
        result = list(system.monitor.readCounters())
        host_control_ns += time.perf_counter_ns() - begun
        return result

    def sample(duration, name):
        # Counter-read service is outside the bounded sample interval.
        begin_counters = counters()
        begin_responses = [int(client.progress()[0]) for client in system.clients]
        begin = int(m5.curTick())
        advance(duration)
        end = int(m5.curTick())
        end_responses = [int(client.progress()[0]) for client in system.clients]
        # Read before charging the subsequent service so the two intervals align.
        begun = time.perf_counter_ns()
        end_counters = list(system.monitor.readCounters())
        nonlocal host_control_ns
        host_control_ns += time.perf_counter_ns() - begun
        charge("sample")
        result = {"name": name, "start": begin, "end": end, "ways": mask,
                  "counters": [a - b for a, b in zip(end_counters, begin_counters)],
                  "responses": [a - b for a, b in zip(end_responses, begin_responses)]}
        if min(result["counters"]) < 0 or end - begin != duration * 1000:
            raise RuntimeError("Invalid telemetry sample interval")
        segments.append(result)
        return result

    def set_pattern(post):
        for role, pattern in enumerate(case.patterns(post)):
            settings = address_pattern(case, role, pattern if solo in (None, role) else "off")
            system.clients[role].setPattern(*settings)

    set_pattern(False)
    for index in range(WARM_WINDOWS + case.post_epochs):
        if index == WARM_WINDOWS:
            for role, pattern in enumerate(case.patterns(True)):
                if case.patterns(False)[role] != pattern:
                    settings = address_pattern(case, role, pattern if solo in (None, role) else "off")
                    system.clients[role].setPattern(*settings)
                else:
                    system.clients[role].markPhase()
        begin_tick = int(m5.curTick())
        begin_service = service_ticks
        before = [list(c.progress()) for c in system.clients]
        decision = None
        # Scheduling depends on elapsed windows only. No phase flag reaches policy.
        if enabled and index % PROBE_INTERVAL == 1:
            saved = mask
            advance(SETTLE_NS)
            restricted = sample(SAMPLE_NS, "restricted")
            if arm in PROBES:
                configure(0, "capacity_probe")
            advance(PROBE_WARM_NS)
            expanded = sample(SAMPLE_NS, "probe" if arm in PROBES else "wait_control")
            configure(saved, "restore_probe")
            begun = time.perf_counter_ns()
            visible_probe = expanded["counters"] if arm in ("full", "no_safeguard") else None
            proposed = candidate(restricted["counters"], saved, visible_probe)
            classification = rescued_roles(restricted["counters"], visible_probe) if visible_probe else []
            host_control_ns += time.perf_counter_ns() - begun
            charge("decide")
            configure(proposed, "candidate")
            advance(SETTLE_NS)
            trial = sample(SAMPLE_NS, "trial")
            begun = time.perf_counter_ns()
            keep = arm == "no_safeguard" or accept(restricted["responses"], trial["responses"])
            host_control_ns += time.perf_counter_ns() - begun
            charge("decide")
            if not keep:
                configure(saved, "throughput_rollback")
            decision = {"saved": saved, "proposed": proposed, "kept": keep,
                        "rescued_roles": classification, "restricted": restricted,
                        "probe": expanded, "trial": trial}
        elapsed_ns = (m5.curTick() - begin_tick) / 1000
        if elapsed_ns >= WINDOW_NS:
            raise RuntimeError("Controller exceeded window budget")
        advance(WINDOW_NS - elapsed_ns)
        after = [list(c.progress()) for c in system.clients]
        rows.append({"index": index, "phase": "after" if index >= WARM_WINDOWS else "warm",
                     "start": begin_tick, "end": int(m5.curTick()), "ways": mask,
                     "responses": [a[1] - b[1] for a, b in zip(after, before)],
                     "service_ticks": service_ticks - begin_service, "decision": decision})
    if m5.curTick() != len(rows) * WINDOW_NS * 1000:
        raise RuntimeError("Window accounting mismatch")
    final_masks = list(system.way_policy.readback())
    live = (0, 1) if solo is None else (solo,)
    if any(final_masks[2 + i] == 0 for i in live):
        raise RuntimeError("Active stream never performed cache victim selection")
    m5.stats.dump()
    result = {"case": case.name, "arm": arm, "origin": "gem5_capacity_probes_synthetic",
              "window_ns": WINDOW_NS, "observations": rows, "actions": actions,
              "final_masks": final_masks,
              "final_counters": list(system.monitor.readCounters()) if enabled else None,
              "controller_host_ns": host_control_ns}
    (Path(m5.options.outdir) / "result.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__m5_main__":
    registry = {c.name: c for c in [*scenarios(), *smoke_scenarios()]}
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=registry, required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    args = parser.parse_args()
    run(registry[args.case], args.arm)
