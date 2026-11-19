from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from perfrunbench.cli import main as autotune_main
from perfrunbench.recommendation.bundle import create_recommendation_bundle, validate_recommendation_bundle
from perfrunbench.recommendation.schemas import atomic_write_json
from perfrunbench.system_profiles.boot import build_boot_profile
from perfrunbench.system_profiles import boot_readiness as boot_readiness_module
from perfrunbench.system_profiles.boot_readiness import (
    audit_boot_readiness,
    build_one_time_boot_plan,
    build_recovery_plan,
    collect_boot_inventory,
    fixture_boot_experiment_result,
    validate_phase21c2a_comparison,
    validate_phase21c2a_measurement_identity,
    verify_one_time_boot_plan,
    verify_boot_experiment_result,
)
from perfrunbench.system_profiles.catalog import (
    PROHIBITED_PROFILE_IDS,
    collect_capabilities,
    create_plan,
    list_profiles,
    staged_search_policy,
)
from perfrunbench.system_profiles.lease import _read_effective, _selected_bracketed_mode, apply_system_profile_plan, rollback_system_profile, verify_system_profile
from perfrunbench.system_profiles.protocols import list_protocols
from perfrunbench.system_profiles.schemas import NOT_AVAILABLE, SystemProfileError
from perfrunbench.system_profiles.snapshot import RootReader, _queue_masks, collect_host_state_snapshot


class SystemProfilesTest(unittest.TestCase):
    def test_complete_snapshot_records_capabilities_and_stable_digest(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_fixture_root(root)
            first = collect_host_state_snapshot(root, snapshot_marker="manual-snapshot-ok")
            second = collect_host_state_snapshot(root, snapshot_marker="manual-snapshot-ok")

            self.assertEqual(first.snapshot_digest, second.snapshot_digest)
            self.assertEqual(first.identity["architecture"], "aarch64")
            self.assertEqual(first.identity["cpu_model"], "Neoverse-V1")
            self.assertEqual(first.identity["logical_cpus"], 8)
            self.assertEqual(first.cpu_frequency["policies"][0]["current_governor"], "powersave")
            self.assertEqual(first.memory["thp_top_level_mode"], "madvise")
            self.assertEqual(first.memory["thp_defrag_mode"], "madvise")

            report = collect_capabilities(first, root)
            self.assertTrue(report.capabilities["cpufreq_performance_governor"])
            self.assertTrue(report.capabilities["cgroup_v2_cpuset"])
            self.assertTrue(report.capabilities["irq_affinity_available"])
            self.assertEqual(report.profile_states["cpuset-partition-1h7w"], "requires_root")

    def test_unavailable_fields_remain_not_available(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            snapshot = collect_host_state_snapshot(root)

            self.assertEqual(snapshot.identity["cpu_model"], NOT_AVAILABLE)
            self.assertEqual(snapshot.cpu_frequency["cpufreq_state"], NOT_AVAILABLE)
            self.assertEqual(snapshot.memory["total_memory"], NOT_AVAILABLE)
            self.assertEqual(snapshot.storage["model_device"], NOT_AVAILABLE)

            profiles = {item["profile_id"]: item for item in list_profiles(snapshot, root)}
            self.assertEqual(profiles["cpufreq-performance"]["eligibility_state"], "unsupported")
            self.assertEqual(profiles["numa-policy"]["eligibility_state"], "unsupported")

    def test_volatile_network_queue_masks_remain_not_available(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            mask = root / "sys/class/net/eth0/queues/rx-0/rps_cpus"
            mask.parent.mkdir(parents=True)
            mask.write_text("ff\n", encoding="utf-8")
            original_read_text = Path.read_text

            def flaky_read_text(path: Path, *args: object, **kwargs: object) -> str:
                if path == mask:
                    raise FileNotFoundError(str(path))
                return original_read_text(path, *args, **kwargs)

            with mock.patch.object(Path, "read_text", flaky_read_text):
                masks = _queue_masks(RootReader(root), "rps_cpus")

            self.assertEqual(masks["/sys/class/net/eth0/queues/rx-0/rps_cpus"], NOT_AVAILABLE)

    def test_profile_catalog_rejects_unsafe_profiles(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_fixture_root(root)
            snapshot = collect_host_state_snapshot(root)
            for profile_id in PROHIBITED_PROFILE_IDS:
                profile = create_plan(profile_id, snapshot, root).profile
                self.assertEqual(profile.eligibility_state, "unsafe")
                self.assertTrue(profile.prohibited_changes)

    def test_cpufreq_apply_verify_and_rollback_are_lease_bound(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_fixture_root(root)
            snapshot = collect_host_state_snapshot(root)
            plan = create_plan("cpufreq-performance", snapshot, root)
            governor = root / "sys/devices/system/cpu/cpufreq/policy0/scaling_governor"

            result = apply_system_profile_plan(plan, snapshot, root=root, lease_minutes=15)

            self.assertEqual(result.apply_status, "applied")
            self.assertEqual(governor.read_text(encoding="utf-8").strip(), "performance")
            verification = verify_system_profile(plan, result.lease, root=root)
            self.assertEqual(verification["verification_status"], "passed")

            rollback = rollback_system_profile(snapshot, result.lease, root=root)

            self.assertEqual(rollback.rollback_status, "passed")
            self.assertEqual(governor.read_text(encoding="utf-8").strip(), "powersave")
            self.assertFalse(rollback.host_state_dirty)

    def test_bracketed_sysfs_modes_report_selected_effective_value(self) -> None:
        self.assertEqual(_selected_bracketed_mode("always [madvise] never"), "madvise")
        self.assertEqual(_selected_bracketed_mode("[always] madvise never"), "always")

    def test_block_queue_scheduler_reports_selected_effective_value(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            scheduler = Path(tmp) / "sys/block/nvme0n1/queue/scheduler"
            scheduler.parent.mkdir(parents=True)
            scheduler.write_text("none [mq-deadline]\n", encoding="utf-8")

            self.assertEqual(_read_effective(scheduler), "mq-deadline")

    def test_apply_refuses_real_system_without_fake_root(self) -> None:
        snapshot = collect_host_state_snapshot()
        plan = create_plan("baseline-current", snapshot)
        with self.assertRaisesRegex(Exception, "refuses real system writes"):
            apply_system_profile_plan(plan, snapshot)

    def test_dirty_host_refusal_marks_dirty_and_does_not_continue(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_fixture_root(root)
            snapshot = collect_host_state_snapshot(root)
            plan = create_plan("cpufreq-performance", snapshot, root)
            governor = root / "sys/devices/system/cpu/cpufreq/policy0/scaling_governor"
            governor.write_text("ondemand\n", encoding="utf-8")

            result = apply_system_profile_plan(plan, snapshot, root=root)

            self.assertEqual(result.apply_status, "failed")
            self.assertTrue(result.host_state_dirty)
            self.assertEqual(governor.read_text(encoding="utf-8").strip(), "ondemand")

    def test_partial_apply_rolls_back_reverse_order_and_reports_failure(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_fixture_root(root, second_policy=True)
            snapshot = collect_host_state_snapshot(root)
            plan = create_plan("cpufreq-performance", snapshot, root)
            second = root / "sys/devices/system/cpu/cpufreq/policy4/scaling_governor"
            second.unlink()

            result = apply_system_profile_plan(plan, snapshot, root=root)
            rollback = rollback_system_profile(snapshot, result.lease, root=root)

            self.assertEqual(result.apply_status, "failed")
            self.assertTrue(result.host_state_dirty)
            self.assertEqual(rollback.rollback_status, "passed")
            self.assertEqual((root / "sys/devices/system/cpu/cpufreq/policy0/scaling_governor").read_text(encoding="utf-8").strip(), "powersave")

    def test_thp_hugetlb_and_numa_states_are_capability_driven(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_fixture_root(root)
            snapshot = collect_host_state_snapshot(root)

            thp = create_plan("thp-always", snapshot, root).profile
            hugetlb = create_plan("hugetlb-bounded", snapshot, root).profile
            numa = create_plan("numa-policy", snapshot, root).profile

            self.assertEqual(thp.eligibility_state, "requires_root")
            self.assertEqual(hugetlb.eligibility_state, "partially_supported")
            self.assertIn("supported_but_not_exercised", hugetlb.state_reason)
            self.assertEqual(numa.eligibility_state, "unsupported")

    def test_staged_search_keeps_protocols_separate_and_avoids_cartesian_product(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_fixture_root(root)
            snapshot = collect_host_state_snapshot(root)
            policy = staged_search_policy(snapshot, root)
            protocols = {item["protocol_id"]: item for item in list_protocols()}

            self.assertFalse(policy["cartesian_product"])
            self.assertEqual(policy["stages"][0]["profiles"], ["baseline-current"])
            self.assertIn("cold_model_load", protocols["steady_state_decode"]["cannot_combine_with"])
            self.assertNotEqual(protocols["steady_state_decode"]["primary_metric"], protocols["cold_model_load"]["primary_metric"])

    def test_boot_profile_requires_kernel_config_fallback_snapshot_and_authorization(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_fixture_root(root)
            snapshot = collect_host_state_snapshot(root, snapshot_marker="manual-snapshot-ok")

            plan = build_boot_profile("aws-4k-nohz-rcu-irq", snapshot, root=root, allow_boot_change=True)
            advanced = build_boot_profile("aws-4k-domain-isolation", snapshot, root=root, allow_boot_change=True)

            self.assertEqual(plan.eligibility_state, "requires_reboot")
            self.assertIn("nohz_full=2-7", plan.generated_command_line)
            self.assertEqual(advanced.eligibility_state, "requires_reboot")
            self.assertTrue(advanced.less_flexible_boot_isolation)

    def test_boot_profile_rejects_missing_support_and_missing_snapshot_marker(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_fixture_root(root, kernel_config=False)
            snapshot = collect_host_state_snapshot(root)

            missing_support = build_boot_profile("aws-4k-nohz-rcu-irq", snapshot, root=root)

            self.assertEqual(missing_support.eligibility_state, "unsupported")

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_fixture_root(root)
            snapshot = collect_host_state_snapshot(root)

            missing_marker = build_boot_profile("aws-4k-nohz-rcu-irq", snapshot, root=root)

            self.assertEqual(missing_marker.eligibility_state, "requires_user_snapshot")

    def test_cli_fake_e2e_doctor_snapshot_apply_verify_rollback_boot_plan_and_compare(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "root"
            _write_fixture_root(root)
            snapshot_path = Path(tmp) / "host-state.json"
            lease_path = Path(tmp) / "lease.json"

            self.assertEqual(_run_cli(["system", "doctor", "--root", str(root), "--json"])["status"], "passed")
            self.assertEqual(
                _run_cli_code(["system", "snapshot", "--root", str(root), "--output", str(snapshot_path), "--snapshot-marker", "marker"]),
                0,
            )
            plan_payload = _run_cli(["system", "plan", "--root", str(root), "--catalog", "safe-system", "--json"])
            self.assertFalse(plan_payload["staged_search_policy"]["cartesian_product"])
            self.assertEqual(_run_cli_code(["system", "show-profile", "cpufreq-performance", "--root", str(root), "--json"]), 0)
            self.assertEqual(
                _run_cli_code([
                    "system",
                    "apply",
                    "--profile",
                    "cpufreq-performance",
                    "--lease-minutes",
                    "5",
                    "--snapshot",
                    str(snapshot_path),
                    "--lease-output",
                    str(lease_path),
                    "--root",
                    str(root),
                    "--json",
                ]),
                0,
            )
            self.assertEqual(
                _run_cli_code(["system", "verify", "--profile", "cpufreq-performance", "--snapshot", str(snapshot_path), "--lease", str(lease_path), "--root", str(root), "--json"]),
                0,
            )
            self.assertEqual(
                _run_cli_code(["system", "rollback", "--snapshot", str(snapshot_path), "--lease", str(lease_path), "--root", str(root), "--json"]),
                0,
            )
            self.assertEqual(_run_cli_code(["system", "show-profile", "cpufreq-performance", "--root", str(root), "--json"]), 0)
            self.assertEqual(_run_cli_code(["system", "boot-plan", "--profile", "aws-4k-default", "--root", str(root), "--json"]), 0)
            compare = _run_cli(["system", "compare", "--run-id", "fixture-run", "--json"])
            self.assertEqual(compare["score_combination"], "prohibited")

    def test_phase21c0_inventory_qualifies_4k_fallback_and_64k_metadata(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_phase21c0_boot_fixture(root)

            inventory = collect_boot_inventory(root)
            readiness = audit_boot_readiness(inventory)

            self.assertEqual(inventory.current_base_page_size, "4096")
            self.assertEqual(inventory.logical_cpus, 8)
            self.assertEqual(inventory.bootloader, "grub_bios")
            self.assertEqual(inventory.current_kernel.qualification_state, "qualified_known_good")
            self.assertEqual(inventory.fallback_kernel.qualification_state, "qualified_fallback")
            self.assertEqual(inventory.candidate_64k_kernel.qualification_state, "metadata_qualified_not_installed")
            self.assertEqual(inventory.current_kernel_config.capabilities["CONFIG_NO_HZ_FULL"], "supported")
            self.assertEqual(inventory.candidate_64k_kernel.config.capabilities["CONFIG_ARM64_64K_PAGES"], "supported")
            self.assertEqual(inventory.blocker_matrix["fallback_kernel_missing"]["state"], "clear")
            self.assertIn("user_authorization_missing", readiness["blockers"])
            self.assertFalse(readiness["kernel_or_boot_state_modified"])

    def test_phase21c0_discovers_64k_candidate_from_apt_metadata(self) -> None:
        def fake_readonly(args: list[str], reader: RootReader) -> str:
            if args[:3] == ["apt-cache", "search", "--names-only"]:
                return "linux-image-6.14.0-1018-aws-64k - Signed kernel image aws 64k\n"
            if args[:2] == ["apt-cache", "show"]:
                return "\n".join(
                    [
                        "Package: linux-image-6.14.0-1018-aws-64k",
                        "Version: 6.14.0-1018.18~24.04.1",
                        "Architecture: arm64",
                        "Filename: pool/main/l/linux-signed-aws-6.14/linux-image-6.14.0-1018-aws-64k_6.14.0-1018.18~24.04.1_arm64.deb",
                        "Size: 18828474",
                        "Installed-Size: 18708",
                        "",
                    ]
                )
            return NOT_AVAILABLE

        with mock.patch.object(boot_readiness_module, "_run_readonly", fake_readonly):
            candidate = boot_readiness_module._candidate_64k_kernel(RootReader(), "aarch64", {"ID": "ubuntu"})

        self.assertEqual(candidate.qualification_state, "metadata_qualified_not_installed")
        self.assertEqual(candidate.package_name, "linux-image-6.14.0-1018-aws-64k")
        self.assertEqual(candidate.package_version, "6.14.0-1018.18~24.04.1")
        self.assertEqual(candidate.architecture, "arm64")
        self.assertEqual(candidate.release, "6.14.0-1018-aws-64k")
        self.assertEqual(candidate.config.source_path, "repository_metadata:aws-arm64-64k-package")
        self.assertEqual(candidate.config.capabilities["CONFIG_ARM64_64K_PAGES"], "supported")

    def test_phase21c0_missing_evidence_stays_unknown_and_blocks_precisely(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_phase21c0_boot_fixture(root)
            (root / "boot/config-6.17.0-1019-aws").unlink()
            (root / "boot/initrd.img-6.17.0-1018-aws").unlink()
            (root / "lib/modules/6.17.0-1018-aws").rmdir()

            inventory = collect_boot_inventory(root)

            self.assertEqual(inventory.current_kernel_config.capabilities["CONFIG_NO_HZ_FULL"], "unknown")
            self.assertEqual(inventory.current_kernel_config.capabilities["CONFIG_ARM64_4K_PAGES"], "unknown")
            self.assertEqual(inventory.fallback_kernel.qualification_state, "blocked")
            self.assertIn("fallback_files_incomplete", inventory.fallback_kernel.blockers)
            self.assertEqual(inventory.blocker_matrix["kernel_config_support_unknown"]["state"], "blocked")
            self.assertEqual(inventory.blocker_matrix["fallback_kernel_unverified"]["state"], "blocked")

    def test_phase21c0_insufficient_boot_space_and_fallback_removal_block(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_phase21c0_boot_fixture(root)
            (root / "run/perfrunbench-fixtures/boot_free_bytes").write_text("1024\n", encoding="utf-8")
            (root / "run/perfrunbench-fixtures/dpkg_kernel_inventory").write_text(
                "\n".join(
                    [
                        "linux-image-6.17.0-1019-aws\t6.17.0-1019.19\tarm64\tii",
                        "linux-image-6.17.0-1018-aws\t6.17.0-1018.18\tarm64\trc",
                        "",
                    ]
                ),
                encoding="utf-8",
            )

            inventory = collect_boot_inventory(root)

            self.assertEqual(inventory.blocker_matrix["insufficient_boot_partition_space"]["state"], "blocked")
            self.assertIn("fallback_package_not_installed", inventory.fallback_kernel.blockers)
            self.assertEqual(inventory.blocker_matrix["fallback_kernel_unverified"]["state"], "blocked")

    def test_phase21c0_64k_running_kernel_and_unknown_bootloader_are_separate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_phase21c0_boot_fixture(root)
            release = "6.17.0-1020-aws-64k"
            config = (root / "run/perfrunbench-fixtures/candidate_64k_kernel_config").read_text(encoding="utf-8")
            (root / "proc/sys/kernel/osrelease").write_text(f"{release}\n", encoding="utf-8")
            (root / "proc/cmdline").write_text(f"BOOT_IMAGE=/boot/vmlinuz-{release} root=LABEL=cloudimg-rootfs ro\n", encoding="utf-8")
            (root / "run/perfrunbench-fixtures/base_page_size").write_text("65536\n", encoding="utf-8")
            (root / "boot/grub/grub.cfg").unlink()
            (root / "boot/vmlinuz-6.17.0-1019-aws").unlink()
            (root / "boot/initrd.img-6.17.0-1019-aws").unlink()
            (root / "boot/config-6.17.0-1019-aws").unlink()
            (root / "boot" / f"vmlinuz-{release}").write_text("", encoding="utf-8")
            (root / "boot" / f"initrd.img-{release}").write_text("", encoding="utf-8")
            (root / "boot" / f"config-{release}").write_text(config, encoding="utf-8")
            (root / "lib/modules" / release).mkdir(parents=True, exist_ok=True)
            (root / "run/perfrunbench-fixtures/dpkg_kernel_inventory").write_text(
                "\n".join(
                    [
                        f"linux-image-{release}\t6.17.0-1020.20\tarm64\tii",
                        "linux-image-6.17.0-1018-aws\t6.17.0-1018.18\tarm64\tii",
                        "",
                    ]
                ),
                encoding="utf-8",
            )

            inventory = collect_boot_inventory(root)

            self.assertEqual(inventory.current_base_page_size, "65536")
            self.assertEqual(inventory.current_kernel_flavor, "aws-64k")
            self.assertEqual(inventory.current_kernel_config.capabilities["CONFIG_ARM64_64K_PAGES"], "supported")
            self.assertEqual(inventory.blocker_matrix["bootloader_unknown"]["state"], "blocked")

    def test_phase21c0_boot_profiles_and_safety_validation(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_phase21c0_boot_fixture(root)
            inventory = collect_boot_inventory(root)

            baseline = build_one_time_boot_plan("original-4k-default", inventory)
            nohz = build_one_time_boot_plan("4k-nohz-rcu-irq", inventory)
            managed = build_one_time_boot_plan("4k-managed-irq-isolation", inventory)
            domain = build_one_time_boot_plan("4k-domain-isolation", inventory)
            default64 = build_one_time_boot_plan("64k-default", inventory)
            nohz64 = build_one_time_boot_plan("64k-nohz-rcu-irq", inventory)

            self.assertEqual(baseline.eligibility_state, "baseline_known_good")
            self.assertIn("nohz_full=2-7", nohz.exact_candidate_command_line)
            self.assertIn("rcu_nocbs=2-7", nohz.exact_candidate_command_line)
            self.assertIn("irqaffinity=0-1", nohz.exact_candidate_command_line)
            self.assertIn("user_authorization_missing", nohz.blockers)
            self.assertIn("isolcpus=managed_irq,2-7", managed.exact_candidate_command_line)
            self.assertTrue(domain.advanced_less_flexible)
            self.assertEqual(default64.candidate_base_page_size, "65536")
            self.assertIn("nohz_full=2-7", nohz64.exact_candidate_command_line)
            self.assertEqual(verify_one_time_boot_plan(baseline.to_dict())["status"], "passed")

            failed_health = fixture_boot_experiment_result(baseline, health_passed=False, original_state_restored=True)
            restored = fixture_boot_experiment_result(baseline, health_passed=True, original_state_restored=True)
            self.assertEqual(failed_health.status, "failed")
            self.assertEqual(restored.status, "passed")
            self.assertEqual(verify_boot_experiment_result(restored.to_dict())["status"], "passed")
            failed_validation = verify_boot_experiment_result(failed_health.to_dict())
            self.assertEqual(failed_validation["status"], "failed")
            self.assertIn("post_boot_health_check_failed", failed_validation["issues"])

    def test_phase21c0_rejects_real_boot_or_mutated_result_artifacts(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_phase21c0_boot_fixture(root)
            plan = build_one_time_boot_plan("original-4k-default", collect_boot_inventory(root))
            result = fixture_boot_experiment_result(plan, health_passed=True, original_state_restored=True).to_dict()
            result["boot_attempted"] = True
            result["reboot_performed"] = True
            result["kernel_or_boot_state_modified"] = True

            validation = verify_boot_experiment_result(result)

            self.assertEqual(validation["status"], "failed")
            self.assertIn("real_boot_attempt_is_out_of_scope_for_phase21c0", validation["issues"])
            self.assertIn("real_reboot_is_out_of_scope_for_phase21c0", validation["issues"])
            self.assertIn("kernel_or_boot_state_modified", validation["issues"])

    def test_phase21c0_rejects_duplicate_bad_cpu_and_missing_housekeeping(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_phase21c0_boot_fixture(root, cmdline_suffix=" nohz_full=2-7")
            inventory = collect_boot_inventory(root)

            plan = build_one_time_boot_plan("4k-nohz-rcu-irq", inventory)

            self.assertIn("duplicate_kernel_parameter:nohz_full", plan.blockers)
            self.assertEqual(plan.exact_candidate_command_line.count("nohz_full="), 1)
            with self.assertRaisesRegex(SystemProfileError, "malformed CPU range"):
                build_one_time_boot_plan("4k-nohz-rcu-irq", inventory, housekeeping_cpus="0-x", workload_cpus="2-7")
            with self.assertRaisesRegex(SystemProfileError, "housekeeping CPU range must not be empty"):
                build_one_time_boot_plan("4k-nohz-rcu-irq", inventory, housekeeping_cpus="", workload_cpus="2-7")

    def test_phase21c2a_4k_profiles_generate_temporary_entries_and_matched_baselines(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_phase21c0_boot_fixture(root)
            inventory = collect_boot_inventory(root)

            baseline = build_one_time_boot_plan("original-4k-default", inventory)
            nohz = build_one_time_boot_plan("4k-nohz-rcu-irq", inventory)
            managed = build_one_time_boot_plan("4k-managed-irq-isolation", inventory)
            domain = build_one_time_boot_plan("4k-domain-isolation", inventory)

            self.assertEqual(baseline.eligibility_state, "baseline_known_good")
            self.assertFalse(baseline.temporary_entry_plan["temporary_entry_required"])
            self.assertEqual(baseline.causal_baseline_identity, "E2-matched-six-cpu-baseline")
            self.assertEqual(baseline.capacity_baseline_identity, "E1-full-capacity-baseline")

            self.assertIn("nohz_full=2-7", nohz.exact_candidate_command_line)
            self.assertIn("rcu_nocbs=2-7", nohz.exact_candidate_command_line)
            self.assertIn("irqaffinity=0-1", nohz.exact_candidate_command_line)
            self.assertNotIn("BOOT_IMAGE=", nohz.temporary_entry_plan["linux_arguments"])
            self.assertIn("root=LABEL=cloudimg-rootfs", nohz.temporary_entry_plan["linux_arguments"])
            self.assertIn("menuentry 'PerfRunbench Phase 21C2A 4k-nohz-rcu-irq'", nohz.temporary_entry_plan["menuentry_text"])
            self.assertFalse(nohz.temporary_entry_plan["grub_cfg_direct_edit_allowed"])
            self.assertFalse(nohz.temporary_entry_plan["permanent_default_change_allowed"])
            self.assertEqual(nohz.temporary_entry_plan["transaction_requirements"]["starts_from_profile"], "original-4k-default")
            self.assertEqual(nohz.temporary_entry_plan["transaction_requirements"]["returns_to_profile"], "original-4k-default")
            self.assertTrue(nohz.temporary_entry_plan["transaction_requirements"]["refuse_experimental_to_experimental_chain"])
            self.assertFalse(nohz.temporary_entry_plan["transaction_requirements"]["experimental_entry_reusable"])
            self.assertEqual(nohz.temporary_entry_plan["transaction_requirements"]["maximum_reboot_count"], 1)
            self.assertEqual(nohz.serial_console_recovery_policy, "verified")

            self.assertIn("isolcpus=managed_irq,2-7", managed.exact_candidate_command_line)
            self.assertIn("isolcpus=domain,managed_irq,2-7", domain.exact_candidate_command_line)
            self.assertTrue(domain.advanced_less_flexible)

            identities = {item["identity_id"]: item for item in nohz.comparison_identities}
            self.assertEqual(identities["E1-full-capacity-baseline"]["workload_cpus"], "0-7")
            self.assertEqual(identities["E1-full-capacity-baseline"]["generation_threads"], 8)
            self.assertEqual(identities["E2-matched-six-cpu-baseline"]["workload_cpus"], "2-7")
            self.assertEqual(identities["E2-matched-six-cpu-baseline"]["generation_threads"], 6)
            self.assertEqual(identities["E2-matched-six-cpu-baseline"]["batch_threads"], 6)
            self.assertEqual(identities["E3-experimental-six-cpu-profile"]["profile_id"], "4k-nohz-rcu-irq")
            self.assertEqual(identities["E3-experimental-six-cpu-profile"]["workload_cpu_count"], 6)
            self.assertEqual(identities["E3-experimental-six-cpu-profile"]["percentage_claim_scope"], "causal_boot_isolation")
            self.assertEqual(verify_one_time_boot_plan(nohz.to_dict())["status"], "passed")
            self.assertEqual(verify_one_time_boot_plan(managed.to_dict())["status"], "passed")
            self.assertEqual(verify_one_time_boot_plan(domain.to_dict())["status"], "passed")

    def test_phase21c2a_rejects_malformed_conflicting_and_unsafe_boot_parameters(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_phase21c0_boot_fixture(root, cmdline_suffix=" isolcpus=managed_irq,0-3")
            inventory = collect_boot_inventory(root)

            plan = build_one_time_boot_plan("4k-domain-isolation", inventory)

            self.assertIn("duplicate_kernel_parameter:isolcpus", plan.blockers)
            self.assertIn("conflicting_isolcpus_value", plan.blockers)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_phase21c0_boot_fixture(root, cmdline_suffix=" nohz_full=1-7 rcu_nocbs=1-7 irqaffinity=0")
            inventory = collect_boot_inventory(root)

            plan = build_one_time_boot_plan("4k-nohz-rcu-irq", inventory)

            self.assertIn("duplicate_kernel_parameter:nohz_full", plan.blockers)
            self.assertIn("existing_nohz_full_conflict", plan.blockers)
            self.assertIn("existing_rcu_nocbs_conflict", plan.blockers)
            self.assertIn("existing_irqaffinity_conflict", plan.blockers)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_phase21c0_boot_fixture(root)
            inventory = collect_boot_inventory(root)

            oversized = " " + "x" * 2100
            _write_phase21c0_boot_fixture(root, cmdline_suffix=oversized)
            inventory_with_long_cmdline = collect_boot_inventory(root)
            long_plan = build_one_time_boot_plan("4k-nohz-rcu-irq", inventory_with_long_cmdline)
            self.assertIn("kernel_command_line_too_long", long_plan.blockers)

            with mock.patch.object(boot_readiness_module, "_profile_args", return_value=["mitigations=off"]):
                unsafe_plan = build_one_time_boot_plan("4k-nohz-rcu-irq", inventory)
            self.assertIn("prohibited_kernel_parameter:mitigations", unsafe_plan.blockers)
            self.assertIn("unallowlisted_kernel_parameter:mitigations", unsafe_plan.blockers)

            with self.assertRaisesRegex(SystemProfileError, "malformed CPU range"):
                build_one_time_boot_plan("4k-nohz-rcu-irq", inventory, workload_cpus="2,,7")
            with self.assertRaisesRegex(SystemProfileError, "at least two housekeeping CPUs"):
                build_one_time_boot_plan("4k-nohz-rcu-irq", inventory, housekeeping_cpus="0", workload_cpus="2-7")
            with self.assertRaisesRegex(SystemProfileError, "disjoint"):
                build_one_time_boot_plan("4k-nohz-rcu-irq", inventory, housekeeping_cpus="0-1", workload_cpus="1-7")
            with self.assertRaisesRegex(SystemProfileError, "duplicates"):
                build_one_time_boot_plan("4k-nohz-rcu-irq", inventory, housekeeping_cpus="0,0", workload_cpus="2-7")

            overlong = build_one_time_boot_plan("4k-nohz-rcu-irq", inventory)
            overlong_raw = overlong.to_dict()
            overlong_raw["temporary_entry_plan"]["transaction_requirements"]["maximum_reboot_count"] = 2
            self.assertIn("maximum_reboot_count_not_one", verify_one_time_boot_plan(overlong_raw)["issues"])

    def test_phase21c2a_requires_supported_kernel_config_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_phase21c0_boot_fixture(root)
            (root / "boot/config-6.17.0-1019-aws").write_text(
                "\n".join(
                    [
                        "CONFIG_ARM64_4K_PAGES=y",
                        "CONFIG_NO_HZ_FULL=y",
                        "CONFIG_RCU_NOCB_CPU=y",
                        "# CONFIG_CPU_ISOLATION is not set",
                        "",
                    ]
                ),
                encoding="utf-8",
            )
            inventory = collect_boot_inventory(root)

            plan = build_one_time_boot_plan("4k-managed-irq-isolation", inventory)

            self.assertIn("CONFIG_CPU_ISOLATION", plan.blockers)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_phase21c0_boot_fixture(root)
            (root / "boot/config-6.17.0-1019-aws").unlink()
            inventory = collect_boot_inventory(root)

            plan = build_one_time_boot_plan("4k-nohz-rcu-irq", inventory)

            self.assertIn("CONFIG_NO_HZ_FULL", plan.blockers)
            self.assertIn("CONFIG_RCU_NOCB_CPU", plan.blockers)

    def test_phase21c2a_comparison_identity_guards_causal_baseline(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_phase21c0_boot_fixture(root)
            inventory = collect_boot_inventory(root)
            plan = build_one_time_boot_plan("4k-nohz-rcu-irq", inventory)
            raw = plan.to_dict()

            self.assertEqual(validate_phase21c2a_comparison(raw)["status"], "passed")

            mismatched = json.loads(json.dumps(raw))
            for identity in mismatched["comparison_identities"]:
                if identity["identity_id"] == "E3-experimental-six-cpu-profile":
                    identity["workload_cpu_count"] = 5
            validation = validate_phase21c2a_comparison(mismatched)

            self.assertEqual(validation["status"], "failed")
            self.assertIn("mismatched_cpu_count_cannot_support_causal_percentage", validation["issues"])

            bad_threads = {"workload_cpus": "2-7", "generation_threads": 7, "batch_threads": 6}
            bad_batch = {"workload_cpus": "2-7", "generation_threads": 6, "batch_threads": 7}

            self.assertIn("generation_threads_exceed_workload_cpus", validate_phase21c2a_measurement_identity(bad_threads)["issues"])
            self.assertIn("batch_threads_exceed_workload_cpus", validate_phase21c2a_measurement_identity(bad_batch)["issues"])

    def test_phase21c2a_fake_e2e_requires_return_to_g0_and_original_state(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_phase21c0_boot_fixture(root)
            inventory = collect_boot_inventory(root)

            for profile_id in ["4k-nohz-rcu-irq", "4k-managed-irq-isolation", "4k-domain-isolation"]:
                plan = build_one_time_boot_plan(profile_id, inventory)
                transaction = plan.temporary_entry_plan["transaction_requirements"]

                self.assertEqual(transaction["starts_from_profile"], "original-4k-default")
                self.assertEqual(transaction["returns_to_profile"], "original-4k-default")
                self.assertTrue(transaction["refuse_experimental_to_experimental_chain"])
                self.assertFalse(transaction["experimental_entry_reusable"])
                self.assertTrue(transaction["permanent_default_must_remain_unchanged"])
                self.assertFalse(transaction["grub_cfg_direct_edit_allowed"])
                self.assertTrue(plan.temporary_entry_plan["removal_verification"]["entry_id_absent_after_cleanup"])

                restored = fixture_boot_experiment_result(plan, health_passed=True, original_state_restored=True)
                failed_health = fixture_boot_experiment_result(plan, health_passed=False, original_state_restored=True)
                pending_cleanup = fixture_boot_experiment_result(plan, health_passed=True, original_state_restored=False)

                self.assertEqual(restored.status, "failed")
                restored_issues = verify_boot_experiment_result(restored.to_dict())["issues"]
                self.assertIn("experiment_result_not_passed", restored_issues)
                self.assertIn("user_authorization_missing", restored.blockers)
                self.assertIn("post_boot_health_check_failed", verify_boot_experiment_result(failed_health.to_dict())["issues"])
                self.assertIn("rollback_or_original_state_verification_failed", verify_boot_experiment_result(pending_cleanup.to_dict())["issues"])

                mutated = plan.to_dict()
                mutated["temporary_entry_plan"]["transaction_requirements"]["returns_to_profile"] = profile_id
                mutated["temporary_entry_plan"]["transaction_requirements"]["experimental_entry_reusable"] = True
                mutated["temporary_entry_plan"]["grub_cfg_direct_edit_allowed"] = True
                issues = verify_one_time_boot_plan(mutated)["issues"]

                self.assertIn("transaction_does_not_require_return_to_g0", issues)
                self.assertIn("experimental_entry_reuse_not_refused", issues)
                self.assertIn("grub_cfg_direct_edit_not_refused", issues)

    def test_phase21c0_cli_inventory_plan_verify_and_recovery_e2e(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "root"
            _write_phase21c0_boot_fixture(root)
            inventory_path = Path(tmp) / "inventory.json"
            plan_path = Path(tmp) / "plan.json"

            doctor = _run_cli(["system", "boot-doctor", "--root", str(root), "--json"])
            self.assertEqual(doctor["phase"], "21C0")
            self.assertFalse(doctor["kernel_or_boot_state_modified"])

            self.assertEqual(_run_cli_code(["system", "kernel-inventory", "--root", str(root), "--output", str(inventory_path), "--json"]), 0)
            inventory = json.loads(inventory_path.read_text(encoding="utf-8"))
            self.assertEqual(inventory["schema_version"], "1.0")
            self.assertEqual(inventory["current_kernel_release"], "6.17.0-1019-aws")

            self.assertEqual(
                _run_cli_code([
                    "system",
                    "boot-plan",
                    "--profile",
                    "original-4k-default",
                    "--inventory",
                    str(inventory_path),
                    "--output",
                    str(plan_path),
                    "--json",
                ]),
                0,
            )
            self.assertEqual(_run_cli_code(["system", "boot-plan", "verify", "--plan", str(plan_path), "--json"]), 0)
            recovery = _run_cli(["system", "recovery-plan", "--inventory", str(inventory_path), "--json"])
            self.assertIn("health_check_commands", recovery)
            self.assertFalse(recovery["kernel_or_boot_state_modified"])

    def test_recommendation_bundle_rejects_dirty_host_profile_evidence(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            passport = Path(tmp) / "passport.json"
            atomic_write_json(passport, {"schema_version": "1.0", "claim_eligibility_state": "eligible_preliminary"})
            bundle = create_recommendation_bundle(
                source_run_id="20260721_000000_000000",
                source_passport_path=passport,
                status="eligible_preliminary",
                objective={"metric": "throughput", "direction": "maximize"},
                baseline_configuration={"launch_spec": {"schema_version": "1.0", "argv": ["python", "-c", "print(1)"]}},
                selected_configuration={"configuration_id": "selected", "launch_spec": {"schema_version": "1.0", "argv": ["python", "-c", "print(1)"]}},
                statistical_evidence={"status": "recommended"},
                provenance={"result_origin": "measured"},
            )
            bundle["host_profile_evidence"] = {"host_state_dirty": True}

            validation = validate_recommendation_bundle(bundle)

            self.assertEqual(validation["status"], "fail")
            self.assertTrue(any(item["code"] == "dirty_host_state" for item in validation["guard_results"]))


def _run_cli(argv: list[str]) -> dict[str, object]:
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        code = autotune_main(argv)
    if code != 0:
        raise AssertionError(f"CLI failed with {code}: {buffer.getvalue()}")
    return json.loads(buffer.getvalue())


def _run_cli_code(argv: list[str]) -> int:
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        return autotune_main(argv)


def _write_fixture_root(root: Path, *, kernel_config: bool = True, second_policy: bool = False) -> None:
    files = {
        "proc/sys/kernel/arch": "aarch64\n",
        "proc/sys/kernel/osrelease": "6.17.0-1019-aws\n",
        "proc/sys/kernel/random/boot_id": "11111111-2222-3333-4444-555555555555\n",
        "proc/cmdline": "BOOT_IMAGE=/boot/vmlinuz-6.17.0-1019-aws root=LABEL=cloudimg-rootfs ro\n",
        "proc/cpuinfo": "\n".join(f"processor\t: {i}\nmodel name\t: Neoverse-V1" for i in range(8)) + "\n",
        "proc/meminfo": "MemTotal:       16384000 kB\nMemAvailable:  12000000 kB\nSwapTotal:             0 kB\nSwapFree:              0 kB\nAnonHugePages:    2048 kB\n",
        "proc/vmstat": "thp_fault_alloc 10\nthp_collapse_alloc 2\ncompact_stall 0\n",
        "proc/interrupts": " 32: 1 2 3 4 GICv3 test\n",
        "proc/softirqs": "NET_RX: 1 2 3 4\n",
        "proc/sys/vm/compaction_proactiveness": "20\n",
        "proc/sys/vm/stat_interval": "1\n",
        "proc/sys/vm/swappiness": "60\n",
        "proc/sys/vm/zone_reclaim_mode": "0\n",
        "proc/sys/kernel/numa_balancing": "0\n",
        "proc/sys/kernel/sched_autogroup_enabled": "1\n",
        "sys/devices/system/cpu/online": "0-7\n",
        "sys/devices/system/cpu/cpufreq/policy0/scaling_driver": "cppc_cpufreq\n",
        "sys/devices/system/cpu/cpufreq/policy0/affected_cpus": "0-7\n",
        "sys/devices/system/cpu/cpufreq/policy0/scaling_governor": "powersave\n",
        "sys/devices/system/cpu/cpufreq/policy0/scaling_available_governors": "performance powersave\n",
        "sys/devices/system/cpu/cpufreq/policy0/scaling_min_freq": "1000000\n",
        "sys/devices/system/cpu/cpufreq/policy0/scaling_max_freq": "3000000\n",
        "sys/devices/system/cpu/cpu0/cpuidle/state0/name": "WFI\n",
        "sys/devices/system/cpu/cpu0/cpuidle/state0/disable": "0\n",
        "sys/devices/system/cpu/cpu0/cpuidle/state0/usage": "10\n",
        "sys/devices/system/cpu/cpu0/cpuidle/state0/latency": "1\n",
        "sys/devices/system/cpu/cpuidle/current_driver": "arm_idle\n",
        "sys/devices/system/node/online": "0\n",
        "sys/devices/system/node/node0/cpulist": "0-7\n",
        "sys/fs/cgroup/cgroup.controllers": "cpuset cpu memory io\n",
        "sys/fs/cgroup/cpuset.cpus.partition": "root\n",
        "sys/kernel/mm/transparent_hugepage/enabled": "always [madvise] never\n",
        "sys/kernel/mm/transparent_hugepage/defrag": "always defer defer+madvise [madvise] never\n",
        "sys/kernel/mm/transparent_hugepage/khugepaged/pages_to_scan": "4096\n",
        "sys/kernel/mm/transparent_hugepage/hugepages-2048kB/enabled": "always [madvise] never\n",
        "sys/kernel/mm/hugepages/hugepages-2048kB/nr_hugepages": "0\n",
        "sys/kernel/mm/hugepages/hugepages-2048kB/free_hugepages": "0\n",
        "proc/irq/32/smp_affinity_list": "0-7\n",
        "sys/devices/virtual/workqueue/cpumask": "0-7\n",
        "sys/block/nvme0n1/queue/scheduler": "none [mq-deadline]\n",
        "sys/block/nvme0n1/queue/read_ahead_kb": "128\n",
        "etc/os-release": "ID=ubuntu\nVERSION_ID=\"24.04\"\n",
        "boot/vmlinuz-6.17.0-1019-aws": "",
        "boot/vmlinuz-6.17.0-1018-aws": "",
        "run/perfrunbench-fixtures/base_page_size": "4096\n",
        "run/perfrunbench-fixtures/allowed_cpu_mask": "0,1,2,3,4,5,6,7\n",
        "run/perfrunbench-fixtures/irqbalance_state": "running\n",
        "run/perfrunbench-fixtures/snapshot_marker": "manual-snapshot-ok\n",
        "run/perfrunbench-fixtures/boot_change_authorized": "false\n",
    }
    if second_policy:
        files.update(
            {
                "sys/devices/system/cpu/cpufreq/policy4/affected_cpus": "4-7\n",
                "sys/devices/system/cpu/cpufreq/policy4/scaling_governor": "powersave\n",
                "sys/devices/system/cpu/cpufreq/policy4/scaling_available_governors": "performance powersave\n",
            }
        )
    if kernel_config:
        files["boot/config-6.17.0-1019-aws"] = "CONFIG_NO_HZ_FULL=y\nCONFIG_RCU_NOCB_CPU=y\n"
    for relative, content in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8", newline="\n")


def _write_phase21c0_boot_fixture(root: Path, *, cmdline_suffix: str = "") -> None:
    _write_fixture_root(root)
    current_config = "\n".join(
        [
            "CONFIG_ARM64_4K_PAGES=y",
            "# CONFIG_ARM64_64K_PAGES is not set",
            "CONFIG_NO_HZ_FULL=y",
            "CONFIG_RCU_NOCB_CPU=y",
            "CONFIG_CPU_ISOLATION=y",
            "CONFIG_CGROUPS=y",
            "CONFIG_CPUSETS=y",
            "CONFIG_IRQ_TIME_ACCOUNTING=y",
            "CONFIG_SCHEDSTATS=y",
            "CONFIG_HUGETLBFS=y",
            "CONFIG_TRANSPARENT_HUGEPAGE=y",
            "CONFIG_PERF_EVENTS=y",
            "",
        ]
    )
    fallback_config = current_config
    candidate_config = current_config.replace("CONFIG_ARM64_4K_PAGES=y", "# CONFIG_ARM64_4K_PAGES is not set").replace(
        "# CONFIG_ARM64_64K_PAGES is not set",
        "CONFIG_ARM64_64K_PAGES=y",
    )
    files = {
        "proc/cmdline": f"BOOT_IMAGE=/boot/vmlinuz-6.17.0-1019-aws root=LABEL=cloudimg-rootfs ro{cmdline_suffix}\n",
        "boot/initrd.img-6.17.0-1019-aws": "",
        "boot/initrd.img-6.17.0-1018-aws": "",
        "boot/config-6.17.0-1019-aws": current_config,
        "boot/config-6.17.0-1018-aws": fallback_config,
        "boot/grub/grub.cfg": "\n".join(
            [
                "menuentry 'Ubuntu, with Linux 6.17.0-1019-aws' --id 'gnulinux-6.17.0-1019-aws-advanced-root' {",
                "  insmod gzio",
                "  search --no-floppy --fs-uuid --set=root 1111-2222",
                "  linux /boot/vmlinuz-6.17.0-1019-aws root=LABEL=cloudimg-rootfs ro",
                "  initrd /boot/initrd.img-6.17.0-1019-aws",
                "}",
                "menuentry 'Ubuntu, with Linux 6.17.0-1018-aws' --id 'gnulinux-6.17.0-1018-aws-advanced-root' {",
                "  insmod gzio",
                "  search --no-floppy --fs-uuid --set=root 1111-2222",
                "  linux /boot/vmlinuz-6.17.0-1018-aws root=LABEL=cloudimg-rootfs ro",
                "  initrd /boot/initrd.img-6.17.0-1018-aws",
                "}",
                "",
            ]
        ),
        "boot/grub/grubenv": "saved_entry=Ubuntu, with Linux 6.17.0-1019-aws\n",
        "sys/kernel/security/lockdown": "none\n",
        "run/perfrunbench-fixtures/dpkg_kernel_inventory": "\n".join(
            [
                "linux-image-6.17.0-1019-aws\t6.17.0-1019.19\tarm64\tii",
                "linux-image-6.17.0-1018-aws\t6.17.0-1018.18\tarm64\tii",
                "",
            ]
        ),
        "run/perfrunbench-fixtures/kernel_repository_metadata": "linux-image-aws-64k\t6.17.0-1020.20\tarm64\tUbuntu\t6.17.0-1020-aws-64k\n",
        "run/perfrunbench-fixtures/candidate_64k_kernel_config": candidate_config,
        "run/perfrunbench-fixtures/boot_free_bytes": str(1024 * 1024 * 1024) + "\n",
        "run/perfrunbench-fixtures/root_free_bytes": str(32 * 1024 * 1024 * 1024) + "\n",
        "run/perfrunbench-fixtures/root_filesystem_type": "ext4\n",
        "run/perfrunbench-fixtures/boot_filesystem_type": "ext4\n",
        "run/perfrunbench-fixtures/recovery_snapshot_marker": "verified\n",
        "run/perfrunbench-fixtures/serial_console_verified": "verified\n",
        "run/perfrunbench-fixtures/out_of_band_recovery_verified": "verified\n",
        "run/perfrunbench-fixtures/volume_recovery_path_verified": "verified\n",
        "run/perfrunbench-fixtures/manual_recovery_instructions_present": "present\n",
        "run/perfrunbench-fixtures/one_time_boot_verified": "verified\n",
        "run/perfrunbench-fixtures/ssh_post_boot_check": "defined\n",
        "run/perfrunbench-fixtures/rollback_commands_defined": "defined\n",
        "run/perfrunbench-fixtures/root_volume_identity": "recorded\n",
        "run/perfrunbench-fixtures/initramfs_generation_verified": "verified\n",
        "run/perfrunbench-fixtures/secure_boot_state": "disabled\n",
        "run/perfrunbench-fixtures/default_boot_entry": "Ubuntu, with Linux 6.17.0-1019-aws\n",
    }
    for relative, content in files.items():
        path = root / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8", newline="\n")
    for release in ["6.17.0-1019-aws", "6.17.0-1018-aws"]:
        (root / "lib/modules" / release).mkdir(parents=True, exist_ok=True)
