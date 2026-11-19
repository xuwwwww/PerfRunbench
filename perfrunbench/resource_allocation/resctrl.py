"""Cooperatively locked, task-based LLC and CPU control for owned workloads."""
from __future__ import annotations

from contextlib import contextmanager
import os
from pathlib import Path
import signal
from typing import Any, Iterator
import uuid

from perfrunbench.recommendation.schemas import atomic_write_json
from .capabilities import inspect_allocation, parse_schemata
from .schemas import Allocation, validate_allocation


class AllocationError(RuntimeError):
    pass


class LinuxControl:
    """Small Linux I/O boundary. Test doubles do not establish hardware support."""

    def __init__(self, root: Path):
        self.root = root.resolve()

    def read(self, name: str) -> str:
        return (self.root / name).read_text()

    def write(self, name: str, value: str) -> None:
        path = (self.root / name).resolve()
        if not path.is_relative_to(self.root):
            raise AllocationError("Unsafe resctrl path")
        with path.open("w") as handle:
            handle.write(value.rstrip() + "\n")

    def mkdir(self, name: str) -> None:
        (self.root / name).mkdir(exist_ok=False)

    def rmdir(self, name: str) -> None:
        (self.root / name).rmdir()

    def groups(self) -> list[str]:
        return [""] + [p.name for p in self.root.iterdir() if p.is_dir() and not p.is_symlink() and (p / "tasks").is_file()]

    @contextmanager
    def lock(self) -> Iterator[None]:
        import fcntl
        fd = os.open(self.root, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            yield
        finally:
            fcntl.flock(fd, fcntl.LOCK_UN)
            os.close(fd)

    def threads(self, pid: int) -> list[int]:
        return sorted(int(p.name) for p in Path(f"/proc/{pid}/task").iterdir())

    def start_time(self, tid: int) -> int:
        # comm can contain whitespace or parentheses. Field 22 follows the final ')'.
        text = Path(f"/proc/{tid}/stat").read_text()
        return int(text[text.rfind(")") + 2:].split()[19])

    def boot_id(self) -> str:
        return Path("/proc/sys/kernel/random/boot_id").read_text().strip()

    def affinity(self, tid: int) -> list[int]:
        return sorted(os.sched_getaffinity(tid))

    def set_affinity(self, tid: int, cpus: list[int] | tuple[int, ...]) -> None:
        os.sched_setaffinity(tid, set(cpus))

    def membership(self, tid: int) -> str:
        for group in self.groups():
            if str(tid) in self.read(f"{group}/tasks".lstrip("/")).split():
                return group
        raise AllocationError(f"Thread {tid} is not visible in a resctrl control group")

    def memberships(self) -> dict[int, str]:
        return {int(tid): group for group in self.groups()
                for tid in self.read(f"{group}/tasks".lstrip("/")).split()}


def _schema(masks: dict[int, int]) -> str:
    return "L3:" + ";".join(f"{domain}={mask:x}" for domain, mask in sorted(masks.items()))


class JointSession:
    """Control only experiment-owned processes. Never rewrite root schemata.

    New application threads inherit the controlled parent's allocation. Their
    restoration uses the role's initial parent mask/group, with that assumption
    recorded. Existing per-thread state is restored from snapshots. Callers should
    terminate owned workloads before closing the session for exact lifecycle cleanup.
    SIGKILL cannot be handled. The durable journal supports a later recovery call.
    """

    def __init__(self, *, role_pids: dict[str, list[int]], journal: Path,
                 root: Path = Path("/sys/fs/resctrl"), io: LinuxControl | None = None,
                 capability: dict[str, Any] | None = None):
        self.capability = capability if capability is not None else inspect_allocation(root)
        if not self.capability.get("available"):
            raise AllocationError("Hardware LLC allocation unavailable: " + "; ".join(self.capability.get("issues", [])))
        if set(role_pids) != {"llm", "background"} or any(not pids for pids in role_pids.values()):
            raise AllocationError("Explicit experiment-owned LLM and background PIDs are required")
        flat = [pid for pids in role_pids.values() for pid in pids]
        if len(flat) != len(set(flat)) or any(isinstance(pid, bool) or not isinstance(pid, int) or pid <= 1 or pid == os.getpid() for pid in flat):
            raise AllocationError("Invalid, duplicate or controller PID")
        self.io = io or LinuxControl(root)
        self.role_pids = role_pids
        self.journal = journal
        if journal.exists():
            raise AllocationError("Refusing to overwrite an existing restoration journal")
        token = uuid.uuid4().hex
        self.groups = {role: f"prb_{token}_{role}" for role in role_pids}
        self.state: dict[str, Any] = {"schema_version": "1.0", "status": "prepared", "resctrl_root": str(root),
            "session_token": token,
            "role_pids": role_pids, "groups": self.groups, "threads": {}, "created_groups": [],
            "root_schemata_before": self.io.read("schemata"), "root_schemata_modified": False,
            "system_exclusive": False, "new_thread_restore_assumption": "inherits_role_parent_original_state"}
        self.state["boot_id"] = self.io.boot_id() if hasattr(self.io, "boot_id") else "explicit_test_double"
        self.parents = {str(pid): {"affinity": self.io.affinity(pid), "group": self.io.membership(pid)} for pid in flat}
        self.state["pid_leases"] = {str(pid): self.io.start_time(pid) for pid in flat}
        self.state["role_original_state"] = self.parents
        self.entered = False

    def _save(self) -> None:
        atomic_write_json(self.journal, self.state)

    def __enter__(self) -> "JointSession":
        with self.io.lock():
            if self.journal.exists():
                raise AllocationError("Restoration journal was claimed by another session")
            if len(self.io.groups()) + 2 > self.capability["num_closids"]:
                raise AllocationError("Insufficient free classes of service")
            if set(self.groups.values()) & set(self.io.groups()):
                raise AllocationError("Session group name collision")
            self.state["group_names_absent_before"] = True
            self._save()
            try:
                for group in self.groups.values():
                    self.io.mkdir(group)
                    self.state["created_groups"].append(group)
                    self._save()
                self.state["status"] = "active"
                self._save()
                self.entered = True
            except BaseException:
                for group in reversed(list(self.groups.values())):
                    if group in self.io.groups():
                        self.io.rmdir(group)
                self.state["status"] = "setup_failed"
                self._save()
                raise
        return self

    def _thread_states(self, strict: bool = True) -> dict[int, dict[str, Any]]:
        found = {}
        memberships = self.io.memberships() if hasattr(self.io, "memberships") else None
        for role, pids in self.role_pids.items():
            for pid in pids:
                try:
                    same_process = self.io.start_time(pid) == self.state["pid_leases"][str(pid)]
                except (FileNotFoundError, ProcessLookupError):
                    same_process = False
                if not same_process:
                    if strict:
                        raise AllocationError(f"Controlled process exited or identity changed: {pid}")
                    continue
                for tid in self.io.threads(pid):
                    try:
                        start = self.io.start_time(tid)
                        group = memberships.get(tid) if memberships is not None else None
                        if group is None:
                            group = self.io.membership(tid)
                        item = {"tid": tid, "pid": pid, "role": role, "start_time": start,
                                "affinity": self.io.affinity(tid), "group": group}
                    except (FileNotFoundError, ProcessLookupError):
                        continue
                    found[tid] = item
                    key = f"{tid}:{start}"
                    if key not in self.state["threads"]:
                        original = dict(item)
                        if group in self.groups.values():
                            original.update(affinity=self.parents[str(pid)]["affinity"], group=self.parents[str(pid)]["group"],
                                            restoration_basis="inherited_role_parent")
                        else:
                            original["restoration_basis"] = "observed_original"
                        self.state["threads"][key] = original
        if not found:
            raise AllocationError("No live controlled threads")
        return found

    def apply(self, allocation: Allocation) -> dict[str, Any]:
        if not self.entered:
            raise AllocationError("Session must be entered before applying allocation")
        cap = self.capability
        domains = set(cap["root_schemata"]["L3"])
        validate_allocation(allocation, allowed_cpus=set(cap["allowed_cpus"]), domains=domains,
                            cbm_mask=cap["cbm_mask"], minimum_bits=cap["min_cbm_bits"])
        with self.io.lock():
            before_masks = {role: self.io.read(f"{group}/schemata") for role, group in self.groups.items()}
            before = self._thread_states()
            self.state["pending"] = {"allocation": allocation.to_dict(), "before_masks": before_masks, "before_threads": list(before.values())}
            self._save()  # recovery state must precede the first write
            try:
                for role, masks in (("llm", allocation.llm_l3), ("background", allocation.background_l3)):
                    self.io.write(f"{self.groups[role]}/schemata", _schema(masks))
                for tid, item in before.items():
                    if self.io.start_time(tid) != item["start_time"]:
                        raise AllocationError("Thread identity changed during placement")
                    cpus = allocation.llm_cpus if item["role"] == "llm" else allocation.background_cpus
                    self.io.set_affinity(tid, cpus)
                    self.io.write(f"{self.groups[item['role']]}/tasks", str(tid))
                after = self._thread_states()
                if set(before) != set(after):
                    raise AllocationError("Thread set changed during transaction. Retry after workload stabilization")
                for tid, item in after.items():
                    expected = allocation.llm_cpus if item["role"] == "llm" else allocation.background_cpus
                    if item["affinity"] != sorted(expected) or item["group"] != self.groups[item["role"]]:
                        raise AllocationError(f"Placement readback mismatch for thread {tid}")
                for role, masks in (("llm", allocation.llm_l3), ("background", allocation.background_l3)):
                    if parse_schemata(self.io.read(f"{self.groups[role]}/schemata")).get("L3") != masks:
                        raise AllocationError("LLC mask readback mismatch")
                if self.io.read("schemata") != self.state["root_schemata_before"]:
                    raise AllocationError("Root schemata changed externally")
                result = {"allocation": allocation.to_dict(), "threads": list(after.values()),
                    "cache_masks_disjoint_between_roles": all(not allocation.llm_l3[d] & allocation.background_l3[d] for d in domains),
                    "system_exclusive": False, "atomic_hardware_transition": False,
                    "note": "Root/default tasks can overlap the experimental cache masks"}
                self.state.update(current=result, status="active")
                self.state.pop("pending", None)
                self._save()
                return result
            except BaseException:
                errors = self._restore_threads(list(before.values()))
                for role, text in before_masks.items():
                    try:
                        self.io.write(f"{self.groups[role]}/schemata", text)
                    except OSError as exc:
                        errors.append(str(exc))
                self.state["status"] = "rollback_incomplete" if errors else "transaction_rejected_and_restored"
                self.state["rollback_errors"] = errors
                self._save()
                raise

    def verify_current(self) -> dict[str, Any]:
        if "current" not in self.state:
            raise AllocationError("No accepted allocation to verify")
        allocation = Allocation.from_dict(self.state["current"]["allocation"])
        with self.io.lock():
            rows = self._thread_states()
            for row in rows.values():
                expected = allocation.llm_cpus if row["role"] == "llm" else allocation.background_cpus
                if row["affinity"] != sorted(expected) or row["group"] != self.groups[row["role"]]:
                    raise AllocationError(f"Live placement drift: {row['tid']}")
            for role, masks in (("llm", allocation.llm_l3), ("background", allocation.background_l3)):
                if parse_schemata(self.io.read(f"{self.groups[role]}/schemata")).get("L3") != masks:
                    raise AllocationError("Live LLC allocation drift")
            self._save()
            return {"allocation_id": allocation.allocation_id, "threads": list(rows.values()), "verified": True}

    def _restore_threads(self, rows: list[dict[str, Any]]) -> list[str]:
        errors = []
        for item in rows:
            try:
                if self.io.start_time(item["tid"]) != item["start_time"]:
                    continue  # PID reuse is never a reason to touch a new task
                self.io.set_affinity(item["tid"], item["affinity"])
                self.io.write(f"{item['group']}/tasks".lstrip("/"), str(item["tid"]))
                if self.io.affinity(item["tid"]) != sorted(item["affinity"]) or self.io.membership(item["tid"]) != item["group"]:
                    errors.append(f"Restoration readback mismatch: {item['tid']}")
            except (FileNotFoundError, ProcessLookupError):
                continue
            except (OSError, AllocationError) as exc:
                errors.append(f"{item['tid']}: {exc}")
        return errors

    def close(self) -> None:
        with self.io.lock():
            try:
                self._thread_states(strict=False)  # include surviving threads born during the session
            except (FileNotFoundError, ProcessLookupError, AllocationError):
                pass
            errors = self._restore_threads(list(self.state["threads"].values()))
            if not errors:
                for group in reversed(list(self.groups.values())):
                    try:
                        if group in self.io.groups():
                            self.io.rmdir(group)
                    except OSError as exc:
                        errors.append(str(exc))
            if self.io.read("schemata") != self.state["root_schemata_before"]:
                errors.append("Root schemata changed externally. It was not overwritten by cleanup")
            self.state.update(status="restore_incomplete" if errors else "restored", restoration_errors=errors)
            self._save()
            self.entered = False
            if errors:
                raise AllocationError("Restoration incomplete. Preserve journal: " + "; ".join(errors))

    def __exit__(self, exc_type, exc_value, traceback) -> None:
        self.close()


@contextmanager
def interruptible_session(session: JointSession) -> Iterator[JointSession]:
    """Restore allocations on ordinary failures, SIGINT and SIGTERM."""
    def interrupt(signum, frame):
        raise KeyboardInterrupt(f"Received signal {signum}")
    previous = {sig: signal.signal(sig, interrupt) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        with session:
            yield session
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def recover_journal(path: Path, *, io: LinuxControl | None = None) -> dict[str, Any]:
    """Restore a surviving session after controller loss, with PID-reuse checks."""
    import json
    import re
    state = json.loads(path.read_text())
    if state.get("schema_version") != "1.0" or set(state.get("groups", {})) != {"llm", "background"}:
        raise AllocationError("Invalid restoration journal")
    if any(not re.fullmatch(r"prb_[a-f0-9]{32}_(llm|background)", name) for name in state["groups"].values()):
        raise AllocationError("Journal contains an unowned resctrl group name")
    if state["groups"] != {role: f"prb_{state.get('session_token')}_{role}" for role in ("llm", "background")}:
        raise AllocationError("Journal group names do not match its session identity")
    if set(state.get("created_groups", [])) - set(state["groups"].values()):
        raise AllocationError("Journal cleanup targets do not match owned groups")
    if state.get("group_names_absent_before") is not True:
        raise AllocationError("Journal does not prove exclusive ownership of its group names")
    if io is None and not inspect_allocation(Path(state["resctrl_root"])).get("available"):
        raise AllocationError("Recovery requires the original available resctrl mount")
    session = object.__new__(JointSession)
    session.io = io or LinuxControl(Path(state["resctrl_root"]))
    boot_id = session.io.boot_id() if hasattr(session.io, "boot_id") else "explicit_test_double"
    if state.get("boot_id") != boot_id:
        raise AllocationError("Journal belongs to a different boot. No process state was modified")
    session.state, session.journal = state, path
    session.groups, session.role_pids = state["groups"], state["role_pids"]
    session.parents = state["role_original_state"]
    session.entered = True
    session.close()
    return session.state
