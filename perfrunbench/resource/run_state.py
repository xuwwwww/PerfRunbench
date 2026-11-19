from __future__ import annotations

import json
import os
import socket
import subprocess
from dataclasses import asdict, dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

from perfrunbench.resource.budget import ResourceBudget


RUNS_DIR = Path(".autotuneai") / "runs"
ACTIVE_TUNING_STATE = Path(".autotuneai") / "active_tuning_state.json"
PROCESS_STATE_NAME = "process_state.json"


@dataclass
class RunManifest:
    run_id: str
    command: list[str]
    budget: dict[str, Any]
    started_at: str
    status: str = "running"
    finished_at: str | None = None
    return_code: int | None = None
    changed_files: list[dict[str, str]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)


def create_run(command: list[str], budget: ResourceBudget, runs_dir: Path = RUNS_DIR) -> tuple[Path, RunManifest]:
    base_run_id = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    suffix = 0
    while True:
        run_id = base_run_id if suffix == 0 else f"{base_run_id}_{suffix}"
        run_dir = runs_dir / run_id
        try:
            run_dir.mkdir(parents=True, exist_ok=False)
            break
        except FileExistsError:
            suffix += 1
    manifest = RunManifest(
        run_id=run_dir.name,
        command=command,
        budget=budget.to_record(),
        started_at=datetime.now().isoformat(timespec="seconds"),
    )
    write_json(run_dir / "manifest.json", asdict(manifest))
    write_git_snapshot(run_dir)
    write_json(run_dir / "env.json", collect_environment())
    return run_dir, manifest


def finish_run(run_dir: Path, manifest: RunManifest, status: str, return_code: int | None) -> None:
    manifest_path = run_dir / "manifest.json"
    if manifest_path.exists():
        current = load_manifest(run_dir)
        manifest.changed_files = current.get("changed_files", manifest.changed_files)
        manifest.notes = _merge_notes(current.get("notes", []), manifest.notes)
    manifest.status = status
    manifest.return_code = return_code
    manifest.finished_at = datetime.now().isoformat(timespec="seconds")
    write_json(run_dir / "manifest.json", asdict(manifest))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def load_manifest(run_dir: Path) -> dict[str, Any]:
    manifest_path = run_dir / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    return _reconcile_running_manifest(run_dir, manifest)


def record_run_process(
    run_dir: Path,
    *,
    pid: int,
    executor: str,
    unit_name: str | None = None,
) -> None:
    write_json(
        run_dir / PROCESS_STATE_NAME,
        {
            "pid": pid,
            "executor": executor,
            "unit_name": unit_name,
            "host": socket.gethostname(),
            "recorded_at": datetime.now().isoformat(timespec="seconds"),
        },
    )


def write_active_tuning_state(payload: dict[str, Any], path: Path | None = None) -> Path:
    target = path or ACTIVE_TUNING_STATE
    write_json(target, payload)
    return target


def load_active_tuning_state(path: Path | None = None) -> dict[str, Any] | None:
    target = path or ACTIVE_TUNING_STATE
    if not target.exists():
        return None
    return json.loads(target.read_text(encoding="utf-8"))


def clear_active_tuning_state(path: Path | None = None) -> None:
    target = path or ACTIVE_TUNING_STATE
    if target.exists():
        target.unlink()


def manifest_from_dict(raw: dict[str, Any]) -> RunManifest:
    return RunManifest(
        run_id=raw["run_id"],
        command=raw.get("command", []),
        budget=raw.get("budget", {}),
        started_at=raw.get("started_at", "unknown"),
        status=raw.get("status", "running"),
        finished_at=raw.get("finished_at"),
        return_code=raw.get("return_code"),
        changed_files=raw.get("changed_files", []),
        notes=raw.get("notes", []),
    )


def write_git_snapshot(run_dir: Path) -> None:
    status = _git_output(["git", "status", "--short"])
    diff = _git_output(["git", "diff"])
    head = _git_output(["git", "rev-parse", "HEAD"])
    (run_dir / "before_status.txt").write_text(status, encoding="utf-8")
    (run_dir / "before_diff.patch").write_text(diff, encoding="utf-8")
    (run_dir / "head.txt").write_text(head, encoding="utf-8")


def collect_environment() -> dict[str, Any]:
    return {
        "python": _command_output(["python", "--version"]),
        "platform": _command_output(["python", "-c", "import platform; print(platform.platform())"]),
        "cwd": str(Path.cwd()),
    }


def list_runs(runs_dir: Path = RUNS_DIR) -> list[dict[str, Any]]:
    if not runs_dir.exists():
        return []
    runs = []
    for run_dir in sorted((path for path in runs_dir.iterdir() if path.is_dir()), reverse=True):
        manifest_path = run_dir / "manifest.json"
        if manifest_path.exists():
            manifest = load_manifest(run_dir)
            manifest["path"] = str(run_dir)
            runs.append(manifest)
    return runs


def _git_output(command: list[str]) -> str:
    return _command_output(command, check=False)


def _command_output(command: list[str], check: bool = False) -> str:
    try:
        result = subprocess.run(
            command,
            check=check,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
    except FileNotFoundError:
        return ""
    output = result.stdout or ""
    if result.stderr:
        output += result.stderr
    return output


def _merge_notes(first: list[str], second: list[str]) -> list[str]:
    merged = []
    for note in [*first, *second]:
        if note not in merged:
            merged.append(note)
    return merged


def _reconcile_running_manifest(run_dir: Path, manifest: dict[str, Any]) -> dict[str, Any]:
    if manifest.get("status") != "running" or manifest.get("finished_at"):
        return manifest
    process_state_path = run_dir / PROCESS_STATE_NAME
    if not process_state_path.exists():
        return manifest
    try:
        process_state = json.loads(process_state_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return manifest
    host = process_state.get("host")
    if host and host != socket.gethostname():
        return manifest
    executor = process_state.get("executor")
    unit_name = process_state.get("unit_name")
    if executor == "systemd" and isinstance(unit_name, str) and unit_name and _systemd_scope_is_active(unit_name):
        return manifest
    pid = process_state.get("pid")
    if not isinstance(pid, int) or pid <= 0 or _pid_is_alive(pid):
        return manifest
    reconciled = dict(manifest)
    notes = list(reconciled.get("notes", []))
    note = f"recovered_incomplete_run=pid:{pid},executor:{executor or 'unknown'}"
    if note not in notes:
        notes.append(note)
    reconciled["notes"] = notes
    reconciled["status"] = "interrupted"
    reconciled["finished_at"] = datetime.now().isoformat(timespec="seconds")
    write_json(run_dir / "manifest.json", reconciled)
    return reconciled


def _pid_is_alive(pid: int) -> bool:
    if pid == os.getpid():
        return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _systemd_scope_is_active(unit_name: str) -> bool:
    try:
        result = subprocess.run(
            ["systemctl", "show", unit_name, "--property", "ActiveState", "--value"],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=2,
        )
    except (FileNotFoundError, OSError, subprocess.TimeoutExpired):
        return False
    state = (result.stdout or "").strip().lower()
    return state in {"active", "activating", "reloading"}
