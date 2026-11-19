"""Bind verified hardware identities before the primary held-out campaign."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from perfrunbench.recommendation.schemas import atomic_write_json, stable_digest
from perfrunbench.resource_allocation.candidates import physical_cpu_pool


def bind(registry: dict, first: dict, second: dict, *, policy_configs: dict[str, dict]) -> dict:
    if registry.get("status") != "planned_not_measured":
        raise ValueError("Only a prospective registry may be bound")
    if registry.get("registry_digest") != stable_digest({k: v for k, v in registry.items() if k != "registry_digest"}):
        raise ValueError("Registry digest changed")
    hardware = []
    identities = {}
    if set(policy_configs) != {"server_A", "server_B"}:
        raise ValueError("Both platform policy configurations must be frozen")
    for label, capability in (("server_A", first), ("server_B", second)):
        if not capability.get("available") or not capability.get("mount_verified"):
            raise ValueError("Both platforms need verified real LLC allocation capability")
        pool = physical_cpu_pool(capability, 16)
        if tuple(policy_configs[label]["cpu_pool"]) != pool:
            raise ValueError("Policy CPU pool differs from the registered physical-core pool")
        hardware.append(stable_digest({"cpu": capability["identity"]["cpu"], "llc_domains": capability["llc_domains"],
                                       "cbm_mask": capability["cbm_mask"], "physical_topology": capability["cpu_topology"]}))
        identities[label] = {**capability["identity"], "cpu_pool": pool, "hardware_fingerprint": hardware[-1]}
    if hardware[0] == hardware[1]:
        raise ValueError("Two identical hardware profiles are not two distinct server platforms")
    result = {**registry, "status": "frozen_before_primary_measurement", "platform_identities": identities,
              "policy_config_digests": {key: stable_digest(value) for key, value in policy_configs.items()}}
    result.pop("registry_digest", None)
    result["registry_digest"] = stable_digest(result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--server-a", type=Path, required=True)
    parser.add_argument("--server-b", type=Path, required=True)
    parser.add_argument("--config-a", type=Path, required=True)
    parser.add_argument("--config-b", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise ValueError("Refusing to overwrite a frozen registry")
    result = bind(json.loads(args.registry.read_text()), json.loads(args.server_a.read_text()), json.loads(args.server_b.read_text()),
                  policy_configs={"server_A": json.loads(args.config_a.read_text()), "server_B": json.loads(args.config_b.read_text())})
    atomic_write_json(args.output, result)
