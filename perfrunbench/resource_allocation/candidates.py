"""Topology-explicit declared CPU/LLC candidate plans."""
from __future__ import annotations

from .schemas import Allocation, validate_allocation


def physical_cpu_pool(capability: dict, count: int = 16) -> tuple[int, ...]:
    """Choose one logical CPU per physical core within a single LLC domain."""
    allowed = set(capability.get("allowed_cpus", []))
    topology = {int(k): value for k, value in capability.get("cpu_topology", {}).items()}
    for domain in capability.get("llc_domains", {}).values():
        selected = []
        cores = set()
        for cpu in sorted(set(domain["cpus"]) & allowed):
            if cpu not in topology:
                continue
            info = topology[cpu]
            core = (info["package"], info["core"])
            if core not in cores:
                selected.append(cpu)
                cores.add(core)
        if len(selected) >= count:
            return tuple(selected[:count])
    raise ValueError(f"No LLC domain exposes {count} allowed distinct physical cores")


def candidate_allocations(capability: dict, cpu_pool: tuple[int, ...], llm_cpu_counts: tuple[int, ...]) -> list[Allocation]:
    if not capability.get("available"):
        raise ValueError("A verified LLC allocation capability is required")
    if len(cpu_pool) != len(set(cpu_pool)) or not set(cpu_pool) <= set(capability["allowed_cpus"]):
        raise ValueError("CPU pool must be unique and allowed")
    full = capability["cbm_mask"]
    low = (full & -full).bit_length() - 1
    count = full.bit_count()
    if full >> low != (1 << count) - 1:
        raise ValueError("Candidate generator requires a contiguous hardware cbm_mask")
    domains = set(capability["root_schemata"]["L3"])
    masks = {d: full for d in domains}
    plans = [Allocation("shared_default", cpu_pool, cpu_pool, masks, masks, "shared")]
    counts = sorted(set(llm_cpu_counts))
    for cpus in counts:
        if not 0 < cpus < len(cpu_pool):
            raise ValueError("Both roles need at least one CPU")
        plans.append(Allocation(f"cpu_{cpus}_cache_shared", cpu_pool[:cpus], cpu_pool[cpus:], masks, masks))
    for fraction in (.25, .5, .75):
        ways = int(round(count * fraction))
        if min(ways, count - ways) < capability["min_cbm_bits"]:
            continue
        llm = ((1 << ways) - 1) << low
        bg = full ^ llm
        a, b = {d: llm for d in domains}, {d: bg for d in domains}
        plans.append(Allocation(f"cpu_shared_cache_{ways}", cpu_pool, cpu_pool, a, b, "shared"))
        for cpus in counts:
            plans.append(Allocation(f"cpu_{cpus}_cache_{ways}", cpu_pool[:cpus], cpu_pool[cpus:], a, b))
    unique = {p.allocation_id: p for p in plans}
    for plan in unique.values():
        validate_allocation(plan, allowed_cpus=set(capability["allowed_cpus"]), domains=domains,
                            cbm_mask=full, minimum_bits=capability["min_cbm_bits"])
    return list(unique.values())
