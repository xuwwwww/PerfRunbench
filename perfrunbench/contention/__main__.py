from __future__ import annotations

import argparse
import json
from pathlib import Path

from perfrunbench.recommendation.schemas import atomic_write_json
from .collector import capabilities, collect
from .selector import fit_selector, select_configuration, plan_observation


def add_contention_parser(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser("contention", help="Collect Linux contention evidence or select an identity-bound profile")
    commands = parser.add_subparsers(dest="contention_command", required=True)
    inspect = commands.add_parser("inspect")
    inspect.add_argument("--output", type=Path, required=True)
    inspect.set_defaults(handler=lambda args: _write(args.output, capabilities()))
    run = commands.add_parser("collect")
    run.add_argument("--output", type=Path, required=True)
    run.add_argument("--mode", choices=["off", "counters", "trace", "combined"], default="counters")
    run.add_argument("--timeout", type=float, default=120)
    run.add_argument("--allow-system-trace", action="store_true")
    run.add_argument("--memory-stall-event")
    run.add_argument("--event-definition")
    run.add_argument("argv", nargs=argparse.REMAINDER)
    run.set_defaults(handler=_collect)
    fit = commands.add_parser("fit")
    fit.add_argument("--evidence", type=Path, required=True)
    fit.add_argument("--output", type=Path, required=True)
    fit.set_defaults(handler=_fit)
    select = commands.add_parser("select")
    select.add_argument("--model", type=Path, required=True)
    select.add_argument("--context", type=Path, required=True)
    select.add_argument("--expected-executions", type=int, required=True)
    select.set_defaults(handler=_select)
    plan = commands.add_parser("plan-probe")
    plan.add_argument("--model", type=Path, required=True)
    plan.add_argument("--identity-digest", required=True)
    plan.add_argument("--expected-executions", type=int, required=True)
    plan.add_argument("--probe-cost-upper-seconds", type=float, required=True)
    plan.set_defaults(handler=_plan)


def _write(path: Path, data: dict) -> int:
    atomic_write_json(path, data)
    print(json.dumps({"output": str(path)}, indent=2))
    return 0


def _collect(args: argparse.Namespace) -> int:
    command = args.argv[1:] if args.argv[:1] == ["--"] else args.argv
    result = collect(command, args.output, mode=args.mode, timeout_seconds=args.timeout,
                     allow_system_trace=args.allow_system_trace, memory_stall_event=args.memory_stall_event,
                     event_definition=args.event_definition)
    print(json.dumps(result, indent=2))
    return 0 if result["status"] == "ok" else 1


def _fit(args: argparse.Namespace) -> int:
    evidence = json.loads(args.evidence.read_text())
    model = fit_selector(evidence["rows"], identity_digest=evidence["identity_digest"],
                         default=evidence["default"], heldout_ids=evidence["heldout_ids"])
    return _write(args.output, model)


def _select(args: argparse.Namespace) -> int:
    model, context = json.loads(args.model.read_text()), json.loads(args.context.read_text())
    result = select_configuration(model, context["features"], identity_digest=context["identity_digest"],
            expected_executions=args.expected_executions, probe_seconds=context.get("probe_seconds", 0),
            application_seconds=context.get("application_seconds", 0))
    print(json.dumps(result, indent=2))
    return 0


def _plan(args: argparse.Namespace) -> int:
    result = plan_observation(json.loads(args.model.read_text()), identity_digest=args.identity_digest,
            expected_executions=args.expected_executions, probe_cost_upper_seconds=args.probe_cost_upper_seconds)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    add_contention_parser(parser.add_subparsers(required=True))
    parsed = parser.parse_args()
    raise SystemExit(parsed.handler(parsed))
