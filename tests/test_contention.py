import json
from pathlib import Path

import pytest

from perfrunbench.contention.signals import parse_stat, parse_trace, pmu_features
from perfrunbench.contention.selector import fit_selector, select_configuration, plan_observation


def test_counter_unavailability_and_multiplexing():
    events = parse_stat("100;;cycles:u;1000;100.00;;\n<not supported>;;cache-misses:u;0;0;;\n20;;instructions:u;1000;25.00;;")
    assert events["cache-misses:u"]["value"] is None
    assert events["instructions:u"]["status"] == "multiplexed"
    assert pmu_features(events)["ipc"] is None
    assert pmu_features(events)["memory_stall_cycles_fraction"] is None


def test_duplicate_and_nonfinite_counter_rows_are_not_aggregated():
    assert parse_stat("100;;cycles:u;1;100\n100;;cycles:u;1;100")["cycles:u"]["status"] == "duplicate_rows"
    assert parse_stat("nan;;cycles:u;1;100")["cycles:u"]["value"] is None


def test_trace_waker_payload_preemption_and_futex_are_distinct():
    trace = """waker 99/99 [000] 1.000000000: sched:sched_wakeup: comm=job pid=42 prio=120 target_cpu=1
swapper 0/0 [001] 1.010000000: sched:sched_switch: prev_pid=0 prev_state=R ==> next_pid=42
job 42/42 [001] 1.020000000: syscalls:sys_enter_futex: uaddr: 0x123, op: 0x80, val: 0
job 42/42 [001] 1.021000000: sched:sched_switch: prev_pid=42 prev_state=S ==> next_pid=0
waker 99/99 [000] 1.040000000: sched:sched_wakeup: comm=job pid=42 prio=120 target_cpu=1
swapper 0/0 [001] 1.045000000: sched:sched_switch: prev_pid=0 prev_state=R ==> next_pid=42
job 42/42 [001] 1.046000000: syscalls:sys_exit_futex: ret: 0
job 42/42 [001] 1.050000000: sched:sched_switch: prev_pid=42 prev_state=R+ ==> next_pid=99
waker 99/99 [001] 1.060000000: sched:sched_switch: prev_pid=99 prev_state=S ==> next_pid=42
"""
    result = parse_trace(trace, 42)
    assert result["status"] == "ok"
    assert result["runqueue_delay_seconds"] == pytest.approx(.025)
    assert result["futex_sleep_seconds"] == pytest.approx(.019)
    assert result["futex_wait_syscall_seconds"] == pytest.approx(.026)
    assert result["target_tids"] == [42]
    assert parse_trace(trace, 42, "lost 12 events")["runqueue_delay_seconds"] is None


def training():
    features = dict(runqueue_fraction=.5, futex_sleep_fraction=.1, cache_misses_per_ki=1., memory_stall_cycles_fraction=.1)
    return [dict(workload_id="train-a", split="train", identity_digest="host", configuration=config,
                 features=features, seconds=seconds, correct=True)
            for config, seconds in [("default", 10.), ("compact", 8.)] for _ in range(3)]


def test_selector_freeze_identity_missing_signals_and_cost():
    rows = training()
    model = fit_selector(rows, identity_digest="host", default="default", heldout_ids=["test-a"])
    context = rows[0]["features"]
    assert select_configuration(model, context, identity_digest="host", expected_executions=10, probe_seconds=1)["configuration"] == "compact"
    assert select_configuration(model, context, identity_digest="host", expected_executions=1, probe_seconds=3)["reason"] == "probe_not_amortized"
    assert select_configuration(model, context, identity_digest="other", expected_executions=10)["reason"] == "identity_mismatch"
    assert select_configuration(model, {}, identity_digest="host", expected_executions=10)["reason"] == "missing_or_invalid_signals"
    with pytest.raises(ValueError, match="overlap"):
        fit_selector(rows, identity_digest="host", default="default", heldout_ids=["train-a"])
    model["default"] = "tampered"
    with pytest.raises(ValueError, match="digest"):
        select_configuration(model, context, identity_digest="host", expected_executions=10)


def test_perf_pretty_trace_format_is_supported():
    text = """waker 99/99 [000] 1.000000000: sched:sched_wakeup: job:42 [120] CPU:001
swapper 0/0 [001] 1.010000000: sched:sched_switch: swapper/1:0 [120] R ==> job:42 [120]
job 42/42 [001] 1.020000000: syscalls:sys_enter_futex: op=FUTEX_WAIT|FUTEX_PRIVATE_FLAG uaddr=0x10 val=0
job 42/42 [001] 1.021000000: sched:sched_switch: job:42 [120] S ==> swapper/1:0 [120]
waker 99/99 [000] 1.040000000: sched:sched_wakeup: job:42 [120] CPU:001
swapper 0/0 [001] 1.045000000: sched:sched_switch: swapper/1:0 [120] R ==> job:42 [120]
job 42/42 [001] 1.046000000: syscalls:sys_exit_futex: 0x0
:-1 42/-1 [001] 1.050000000: sched:sched_switch: job:42 [120] X ==> swapper/1:0 [120]
"""
    result = parse_trace(text, 42)
    assert result["status"] == "ok"
    assert result["runqueue_delay_seconds"] == pytest.approx(.015)
    assert result["futex_sleep_seconds"] == pytest.approx(.019)


def test_observation_cost_is_checked_before_running_a_probe():
    model = fit_selector(training(), identity_digest="host", default="default", heldout_ids=["test"])
    assert not plan_observation(model, identity_digest="host", expected_executions=1, probe_cost_upper_seconds=3)["observe"]
    assert plan_observation(model, identity_digest="host", expected_executions=10, probe_cost_upper_seconds=3)["observe"]
    assert not plan_observation(model, identity_digest="other", expected_executions=10, probe_cost_upper_seconds=3)["observe"]


def test_collector_requires_system_trace_opt_in(tmp_path, monkeypatch):
    from perfrunbench.contention import collector
    monkeypatch.setattr(collector.platform, "system", lambda: "Linux")
    with pytest.raises(ValueError, match="opt in"):
        collector.collect(["true"], tmp_path, mode="combined")
    with pytest.raises(ValueError, match="definition"):
        collector.collect(["true"], tmp_path, memory_stall_event="stalled-cycles-backend:u")
    with pytest.raises(ValueError, match="definition"):
        collector.collect(["true"], tmp_path, extra_events=["r17:u"])


def test_collector_reuses_budget_runner_and_preserves_unavailable_events(tmp_path, monkeypatch):
    from perfrunbench.contention import collector
    monkeypatch.setattr(collector.platform, "system", lambda: "Linux")
    monkeypatch.setattr(collector, "host_identity", lambda: {"identity_digest": "fixture"})
    directory = tmp_path / "run"
    directory.mkdir()
    monkeypatch.setattr(collector, "create_run", lambda *a, **k: (directory, object()))
    commands = []
    def fake_runner(command, budget, **kwargs):
        commands.append(command)
        assert kwargs["capture_output"] and kwargs["timeout_seconds"] == 120
        (directory / "stat.txt").write_text("100;;cycles:u;100;100\n<not counted>;;instructions:u;0;0\n")
        return 0, directory
    monkeypatch.setattr(collector, "run_with_budget", fake_runner)
    result = collector.collect(["workload", "--data", "has spaces"], tmp_path,
                               extra_events=["r17:u"],event_definition="fixture architecture manual")
    assert commands[0][:2] == ["perf", "stat"]
    assert commands[0][-3:] == ["workload", "--data", "has spaces"]
    assert "r17:u" in result["events"]
    assert result["features"]["ipc"] is None
    assert json.loads((directory / "contention.json").read_text())["counters"]["instructions:u"]["value"] is None
