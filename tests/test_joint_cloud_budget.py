import pytest

from experiments.joint_allocation.cloud_budget import admission, watchdog_userdata, settle_admission


def budget():
    return {"user_approved_total_limit": 100, "provisioning_and_compute_envelope": 90,
            "shutdown_storage_and_uncertainty_reserve": 10, "admissions": []}


def test_quota_gate_prevents_a_paid_launch_plan():
    result = admission(budget(), instance_type="c5.metal", verified_hourly_usd=4.08,
                       maximum_hours=10, current_quota_vcpus=16, required_vcpus=96, now_epoch=1000)
    assert not result["allowed"] and "insufficient_vCPU_quota" in result["reasons"]


def test_both_servers_fit_only_inside_reserved_compute_envelope():
    state = budget()
    first = admission(state, instance_type="c5.metal", verified_hourly_usd=4.08,
                      maximum_hours=10, current_quota_vcpus=96, required_vcpus=96, now_epoch=1000)
    assert first["allowed"]
    first["state"] = "closed"
    state["admissions"].append(first)
    second = admission(state, instance_type="m5.metal", verified_hourly_usd=4.608,
                       maximum_hours=10, current_quota_vcpus=96, required_vcpus=96, now_epoch=1000)
    assert second["allowed"] and first["cost_upper_usd"] + second["cost_upper_usd"] <= 90
    assert second["deadline_epoch"] == 37000


def test_running_host_and_excess_cost_are_rejected():
    state = budget()
    state["admissions"] = [{"cost_upper_usd": 80, "state": "running"}]
    result = admission(state, instance_type="m5.metal", verified_hourly_usd=4.608,
                       maximum_hours=3, current_quota_vcpus=96, required_vcpus=96)
    assert set(result["reasons"]) == {"compute_envelope_exceeded", "another_metal_instance_not_closed"}


def test_watchdog_stops_without_destroying_the_only_data_copy():
    script = watchdog_userdata(10000)
    assert "shutdown -h" in script and "terminate-instances" not in script
    with pytest.raises(ValueError):
        watchdog_userdata(float("nan"))


def test_unused_reservation_is_released_only_after_stopped_readback():
    state = budget()
    first = admission(state, instance_type="c5.metal", verified_hourly_usd=4.08,
                      maximum_hours=10, current_quota_vcpus=96, required_vcpus=96, now_epoch=1000)
    first.update(instance_id="i-fixture", state="running")
    state["admissions"].append(first)
    with pytest.raises(ValueError, match="stopped"):
        settle_admission(state, 0, provider_instance_id="i-fixture", provider_state="running", provider_launch_epoch=1000, verified_epoch=1200)
    settle_admission(state, 0, provider_instance_id="i-fixture", provider_state="stopped", provider_launch_epoch=1000, verified_epoch=1200)
    assert state["admissions"][0]["cost_upper_usd"] == 4.08
    assert state["admissions"][0]["state"] == "closed"
