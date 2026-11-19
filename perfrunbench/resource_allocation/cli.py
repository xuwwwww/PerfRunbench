from __future__ import annotations

import argparse
import importlib
import json
from pathlib import Path

from perfrunbench.recommendation.schemas import atomic_write_json
from .adaptive import AllocatorConfig, run_allocator
from .capabilities import inspect_allocation
from .resctrl import JointSession, interruptible_session, recover_journal
from .schemas import Allocation, Window


def add_allocation_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("allocation", help="Experimental joint CPU/LLC resource control")
    commands = parser.add_subparsers(dest="allocation_command", required=True)
    inspect = commands.add_parser("inspect")
    inspect.add_argument("--resctrl-root", type=Path, default=Path("/sys/fs/resctrl"))
    inspect.add_argument("--output", type=Path, required=True)
    inspect.set_defaults(handler=_inspect)
    run = commands.add_parser("run")
    run.add_argument("--config", type=Path, required=True)
    run.add_argument("--output", type=Path, required=True)
    run.set_defaults(handler=_run)
    recover = commands.add_parser("recover")
    recover.add_argument("--journal", type=Path, required=True)
    recover.set_defaults(handler=_recover)


def _inspect(args: argparse.Namespace) -> int:
    result = inspect_allocation(args.resctrl_root)
    atomic_write_json(args.output, result)
    print(json.dumps({"available": result["available"], "issues": result["issues"], "output": str(args.output)}, indent=2))
    return 0 if result["available"] else 2


def _run(args: argparse.Namespace) -> int:
    """Driver is explicit user-supplied workload code, analogous to a benchmark argv."""
    raw = json.loads(args.config.read_text())
    if raw.get("schema_version") != "1.0" or raw.get("processes_are_experiment_owned") is not True:
        raise ValueError("A versioned config declaring experiment-owned processes is required")
    if args.output.exists():
        raise ValueError("Use a fresh output directory")
    root = Path(raw.get("resctrl_root", "/sys/fs/resctrl"))
    cap = inspect_allocation(root)
    args.output.mkdir(parents=True, exist_ok=False)
    atomic_write_json(args.output / "capability.json", cap)
    if not cap["available"]:
        print(json.dumps({"status": "unsupported", "issues": cap["issues"]}, indent=2))
        return 2
    candidates = [Allocation.from_dict(item) for item in raw["candidates"]]
    config = AllocatorConfig(**raw.get("allocator", {}))
    module, name = raw["driver"].split(":", 1)
    driver = getattr(importlib.import_module(module), name)
    session = JointSession(role_pids=raw["role_pids"], journal=args.output / "restoration.json", root=root, capability=cap)
    def observe(allocation: Allocation, phase: str, remaining: float) -> Window:
        value = driver(allocation.to_dict(), phase, remaining, raw.get("driver_config", {}))
        return value if isinstance(value, Window) else Window(**value)
    with interruptible_session(session):
        result = run_allocator(session=session, candidates=candidates, observe=observe,
                               output=args.output / "allocator.json", config=config)
    print(json.dumps({"status": result["status"], "selected": result["selected"], "output": str(args.output)}, indent=2))
    return 0 if result["status"] == "validated" else 1


def _recover(args: argparse.Namespace) -> int:
    result = recover_journal(args.journal)
    print(json.dumps({"status": result["status"], "journal": str(args.journal)}, indent=2))
    return 0
