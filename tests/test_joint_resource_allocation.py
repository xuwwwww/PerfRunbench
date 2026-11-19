from contextlib import contextmanager
import json
from pathlib import Path

import pytest

from perfrunbench.resource_allocation.adaptive import AllocatorConfig, run_allocator
from perfrunbench.resource_allocation.candidates import candidate_allocations
from perfrunbench.resource_allocation.monitor import bandwidth_delta, sample_groups
from perfrunbench.resource_allocation.resctrl import AllocationError, JointSession, recover_journal
from perfrunbench.resource_allocation.schemas import Allocation, Window, validate_allocation, validate_mask


def capability():
    return {"available": True, "allowed_cpus": list(range(8)), "num_closids": 8,
            "root_schemata": {"L3": {0: 255}}, "cbm_mask": 255, "min_cbm_bits": 2}


def plan(name="joint", llm=15, background=240):
    return Allocation(name, (0, 1, 2, 3), (4, 5, 6, 7), {0: llm}, {0: background})


class FixtureControl:
    """Explicit resctrl test double. No hardware capability is inferred."""
    def __init__(self):
        self.schemas = {"": "L3:0=ff\n"}
        self.threads_by_pid = {100: [100, 101], 200: [200, 201]}
        self.birth = {tid: tid * 10 for tids in self.threads_by_pid.values() for tid in tids}
        self.masks = {tid: list(range(8)) for tid in self.birth}
        self.members = {tid: "" for tid in self.birth}
        self.writes = []
        self.fail_tid = None
        self.locked = False

    @contextmanager
    def lock(self):
        assert not self.locked
        self.locked = True
        try:
            yield
        finally:
            self.locked = False

    def read(self, name):
        group, _, file = name.rpartition("/")
        if not group:
            group, file = "", name
        if file == "schemata":
            return self.schemas[group]
        if file == "tasks":
            return "\n".join(str(tid) for tid, member in self.members.items() if member == group)
        raise FileNotFoundError(name)

    def write(self, name, value):
        assert self.locked
        self.writes.append((name, value))
        group, _, file = name.rpartition("/")
        if not group:
            group, file = "", name
        if file == "schemata":
            assert group, "Root schemata must not be modified"
            self.schemas[group] = value.rstrip() + "\n"
        elif file == "tasks":
            if group not in self.schemas:
                raise FileNotFoundError(group)
            self.members[int(value)] = group
        else:
            raise FileNotFoundError(name)

    def groups(self):
        return list(self.schemas)

    def mkdir(self, name):
        assert self.locked and name not in self.schemas
        self.schemas[name] = self.schemas[""]

    def rmdir(self, name):
        assert self.locked
        assert all(group != name for group in self.members.values())
        del self.schemas[name]

    def threads(self, pid):
        return self.threads_by_pid[pid]

    def start_time(self, tid):
        if tid not in self.birth:
            raise ProcessLookupError(tid)
        return self.birth[tid]

    def affinity(self, tid):
        return self.masks[tid].copy()

    def set_affinity(self, tid, cpus):
        if self.fail_tid == tid:
            self.fail_tid = None
            raise PermissionError("fixture affinity failure")
        self.masks[tid] = sorted(cpus)

    def membership(self, tid):
        return self.members[tid]


def session(tmp_path, io):
    return JointSession(role_pids={"llm": [100], "background": [200]}, journal=tmp_path / "restore.json",
                        io=io, capability=capability())


@pytest.mark.parametrize("mask", [0, -1, 256, 5, 1, True])
def test_invalid_masks_are_rejected(mask):
    with pytest.raises(ValueError):
        validate_mask(mask, 255, 2)


def test_domain_and_overlap_validation():
    validate_mask(12, 255, 2)
    validate_allocation(plan(), allowed_cpus=set(range(8)), domains={0}, cbm_mask=255, minimum_bits=2, require_disjoint_cache=True)
    with pytest.raises(ValueError, match="overlap"):
        validate_allocation(plan(llm=255), allowed_cpus=set(range(8)), domains={0}, cbm_mask=255, minimum_bits=2, require_disjoint_cache=True)
    with pytest.raises(ValueError, match="domain"):
        validate_allocation(plan(), allowed_cpus=set(range(8)), domains={0, 1}, cbm_mask=255, minimum_bits=2)


def test_joint_transaction_restores_each_thread_and_root(tmp_path):
    io = FixtureControl()
    with session(tmp_path, io) as controller:
        readback = controller.apply(plan())
        assert readback["cache_masks_disjoint_between_roles"]
        assert not readback["system_exclusive"]
        assert io.masks[101] == [0, 1, 2, 3]
        assert io.masks[201] == [4, 5, 6, 7]
        assert controller.verify_current()["verified"]
    assert io.schemas == {"": "L3:0=ff\n"}
    assert all(mask == list(range(8)) for mask in io.masks.values())
    assert json.loads((tmp_path / "restore.json").read_text())["status"] == "restored"


def test_runtime_affinity_drift_is_rejected(tmp_path):
    io = FixtureControl()
    with session(tmp_path, io) as controller:
        controller.apply(plan())
        io.masks[101] = [7]
        with pytest.raises(AllocationError, match="drift"):
            controller.verify_current()


def test_recovery_refuses_another_boot(tmp_path):
    io = FixtureControl()
    io.boot_id = lambda: "boot-a"
    controller = session(tmp_path, io).__enter__()
    controller.apply(plan())
    io.boot_id = lambda: "boot-b"
    writes = len(io.writes)
    with pytest.raises(AllocationError, match="different boot"):
        recover_journal(tmp_path / "restore.json", io=io)
    assert len(io.writes) == writes
    io.boot_id = lambda: "boot-a"
    controller.close()


def test_partial_failure_rolls_back_before_return(tmp_path):
    io = FixtureControl()
    with session(tmp_path, io) as controller:
        io.fail_tid = 201
        with pytest.raises(PermissionError):
            controller.apply(plan())
        assert all(mask == list(range(8)) for mask in io.masks.values())
        assert all(not group for group in io.members.values())
    assert len(io.schemas) == 1


def test_recovery_restores_after_controller_loss(tmp_path):
    io = FixtureControl()
    controller = session(tmp_path, io).__enter__()
    controller.apply(plan())
    result = recover_journal(tmp_path / "restore.json", io=io)
    assert result["status"] == "restored"
    assert len(io.schemas) == 1
    assert all(mask == list(range(8)) for mask in io.masks.values())


def test_recovery_cleans_a_group_created_before_the_next_journal_flush(tmp_path):
    io = FixtureControl()
    controller = session(tmp_path, io).__enter__()
    controller.state["created_groups"].pop()
    controller._save()
    result = recover_journal(tmp_path / "restore.json", io=io)
    assert result["status"] == "restored" and len(io.schemas) == 1


def test_new_threads_are_tracked_and_inheritance_assumption_recorded(tmp_path):
    io = FixtureControl()
    with session(tmp_path, io) as controller:
        controller.apply(plan())
        io.threads_by_pid[100].append(102)
        io.birth[102], io.masks[102], io.members[102] = 1020, [0, 1, 2, 3], controller.groups["llm"]
    state = json.loads((tmp_path / "restore.json").read_text())
    assert state["threads"]["102:1020"]["restoration_basis"] == "inherited_role_parent"
    assert io.masks[102] == list(range(8)) and io.members[102] == ""


def test_reused_thread_id_is_not_restored_as_an_old_thread(tmp_path):
    io = FixtureControl()
    controller = session(tmp_path, io).__enter__()
    controller.apply(plan())
    io.threads_by_pid[100].remove(101)
    io.birth[101], io.masks[101], io.members[101] = 99999, [7], ""
    recover_journal(tmp_path / "restore.json", io=io)
    assert io.masks[101] == [7]


def test_unsupported_hardware_does_not_create_journal(tmp_path):
    with pytest.raises(AllocationError, match="unavailable"):
        JointSession(role_pids={"llm": [100], "background": [200]}, journal=tmp_path / "x.json",
                     io=FixtureControl(), capability={"available": False, "issues": ["no_CAT"]})
    assert not (tmp_path / "x.json").exists()


def test_candidate_generation_includes_shared_cpu_only_cache_only_joint():
    plans = candidate_allocations(capability(), tuple(range(8)), (2, 4, 6))
    assert plans[0].cpu_policy == "shared"
    assert any(p.cpu_policy == "partitioned" and p.llm_l3 == p.background_l3 for p in plans)
    assert any(p.cpu_policy == "shared" and p.llm_l3 != p.background_l3 for p in plans)
    assert any(p.cpu_policy == "partitioned" and p.llm_l3 != p.background_l3 for p in plans)


class RecordingSession:
    def __init__(self):
        self.applied = []

    def apply(self, allocation):
        self.applied.append(allocation.allocation_id)
        return {"fixture": True}


def observation(candidate, phase, timeout):
    jobs = (1.05, 1.1, 1.1)
    tokens = 100 if candidate.allocation_id == "reference" else 140
    if candidate.allocation_id == "harmful":
        jobs = (1.4, 1.4, 1.4)
    return Window(candidate.allocation_id, 2.0, tokens, jobs, 1.0, True, phase=phase)


def test_allocator_enforces_background_constraint_and_fresh_validation(tmp_path):
    io = RecordingSession()
    plans = [plan("reference"), plan("better"), plan("harmful")]
    result = run_allocator(session=io, candidates=plans, observe=observation, output=tmp_path / "out.json")
    assert result["selected"] == "better" and result["status"] == "validated"
    assert result["trials"][-1]["probe_windows"] == 1
    assert not result["trials"][-1]["feasible"]
    assert result["final_validation"] and all(w["phase"] == "validation" for w in result["final_validation"])
    assert any(r.get("background_slowdown", 0) > .15 for r in result["history"])


def test_invalid_observation_is_retained_and_reference_restored(tmp_path):
    io = RecordingSession()
    def invalid(candidate, phase, timeout):
        return Window(candidate.allocation_id, 2.0, 100, (1.0,), 1.0, False, phase=phase)
    with pytest.raises(ValueError, match="Incorrect"):
        run_allocator(session=io, candidates=[plan("reference")], observe=invalid, output=tmp_path / "out.json")
    assert io.applied[-1] == "reference"
    assert json.loads((tmp_path / "out.json").read_text())["status"] == "failed"


def test_unavailable_mbm_does_not_become_zero(tmp_path):
    directory = tmp_path / "owned/mon_data/mon_L3_00"
    directory.mkdir(parents=True)
    (directory / "llc_occupancy").write_text("100")
    (directory / "mbm_total_bytes").write_text("Unavailable")
    (directory / "mbm_local_bytes").write_text("20")
    a = sample_groups(tmp_path, {"llm": "owned"})
    b = sample_groups(tmp_path, {"llm": "owned"})
    b["monotonic_ns"] = a["monotonic_ns"] + 1_000_000_000
    delta = bandwidth_delta(a, b)
    assert delta["llm"]["mon_L3_00"]["mbm_total_bytes_per_second"] is None
