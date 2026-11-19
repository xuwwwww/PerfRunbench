from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from perfrunbench.resource.run_analysis import analyze_run, format_analysis
from perfrunbench.resource.run_state import write_json


class RunAnalysisTest(unittest.TestCase):
    def test_analyze_run_reports_cpu_and_memory_diagnostics(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            runs_dir = Path(temp_dir)
            run_dir = runs_dir / "run1"
            run_dir.mkdir()
            write_json(
                run_dir / "manifest.json",
                {
                    "run_id": "run1",
                    "status": "completed",
                    "return_code": 0,
                    "command": ["python", "train.py"],
                    "budget": {
                        "reserve_cores": 1,
                        "allowed_threads": 7,
                        "cpu_quota_percent": None,
                        "memory_budget_gb": -5,
                        "memory_budget_mode": "reserve_to_full",
                        "effective_memory_budget_mb": 7000,
                    },
                    "notes": [
                        "requested_executor=local",
                        "selected_executor=local",
                        "executor_platform=linux-wsl",
                        "sudo_used=False",
                        "affinity_context={'cpu_affinity_applied': True, 'logical_cpu_count': 8, 'allowed_threads': 7, 'affinity_cores': '0,1,2,3,4,5,6'}",
                    ],
                },
            )
            write_json(
                run_dir / "resource_summary.json",
                {
                    "peak_rss_mb": 3000,
                    "effective_memory_budget_mb": 7000,
                    "available_memory_after_mb": 5000,
                    "average_child_cpu_percent": 44,
                    "peak_child_cpu_percent": 88,
                    "child_cpu_percent_p95": 80,
                    "average_system_cpu_percent": 43,
                    "peak_system_cpu_percent": 85,
                    "system_cpu_percent_p95": 80.8,
                    "per_cpu_average_max_percent": 55,
                    "per_cpu_peak_max_percent": 99,
                    "memory_budget_exceeded": False,
                },
            )
            write_json(
                run_dir / "resource_timeline.json",
                [
                    {"available_memory_mb": 8000, "system_cpu_percent": 1},
                    {"available_memory_mb": 4900, "system_cpu_percent": 85},
                ],
            )
            write_json(
                run_dir / "training_metrics.json",
                {"samples_per_second": 100.0, "final_accuracy": 0.9},
            )
            write_json(
                run_dir / "system_tuning_diff.json",
                [{"key": "power.active_scheme", "changed": True, "applied": True, "error": None}],
            )
            write_json(
                run_dir / "system_tuning_restore_after.json",
                [{"key": "power.active_scheme", "return_code": 0}],
            )

            analysis = analyze_run("run1", runs_dir)

        self.assertEqual(analysis["cpu"]["expected_max_total_cpu_percent"], 87.5)
        self.assertEqual(analysis["cpu"]["observed_average_process_cpu_percent"], 44)
        self.assertEqual(analysis["cpu"]["observed_system_cpu_percent_p95"], 80.8)
        self.assertEqual(analysis["cpu"]["per_cpu_peak_max_percent"], 99)
        self.assertEqual(analysis["cpu"]["affinity_cores"], "0,1,2,3,4,5,6")
        self.assertEqual(analysis["memory"]["requested_reserve_to_full_gb"], 5)
        self.assertFalse(analysis["memory"]["memory_budget_exceeded"])
        self.assertEqual(analysis["workload"]["samples_per_second"], 100.0)
        self.assertEqual(analysis["system_tuning"]["changed_settings"], 1)
        self.assertTrue(any("WSL" in item or "Linux" in item for item in analysis["diagnostics"]))
        self.assertTrue(any("System tuning applied" in item for item in analysis["diagnostics"]))

    def test_format_analysis_includes_main_sections(self) -> None:
        analysis = {
            "run_id": "run1",
            "status": "completed",
            "return_code": 0,
            "executor": {"requested": "local", "selected": "local", "sudo_used": False},
            "cpu": {},
            "memory": {},
            "cgroup": {},
            "diagnostics": ["ok"],
        }
        output = format_analysis(analysis)
        self.assertIn("Executor", output)
        self.assertIn("CPU", output)
        self.assertIn("Memory", output)
        self.assertIn("System Tuning", output)
        self.assertIn("GPU Tuning", output)
        self.assertIn("Diagnostics", output)

    def test_analyze_run_reports_gpu_tuning_effectiveness(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            runs_dir = Path(temp_dir)
            run_dir = runs_dir / "run1"
            run_dir.mkdir()
            write_json(
                run_dir / "manifest.json",
                {
                    "run_id": "run1",
                    "status": "completed",
                    "return_code": 0,
                    "command": ["python", "train.py"],
                    "budget": {},
                    "notes": ["selected_executor=local", "gpu_tuning_lifecycle_applied=True", "gpu_tuning_lifecycle_restored=2"],
                },
            )
            write_json(run_dir / "resource_summary.json", {"memory_budget_exceeded": False})
            write_json(run_dir / "resource_timeline.json", [])
            write_json(run_dir / "gpu_tuning_plan.json", {"profile": "nvidia-guard"})
            write_json(
                run_dir / "gpu_tuning_diff.json",
                [
                    {"key": "persistence_mode", "command": ["nvidia-smi", "-pm", "1"], "return_code": 0},
                    {
                        "key": "power.limit",
                        "command": ["nvidia-smi", "-pl", "60"],
                        "return_code": 1,
                        "error": "Changing power management limit is not supported",
                    },
                ],
            )
            write_json(
                run_dir / "gpu_tuning_restore_after.json",
                {
                    "changes": [
                        {"key": "persistence_mode", "return_code": 0},
                        {"key": "power.limit", "return_code": 0},
                    ]
                },
            )

            analysis = analyze_run("run1", runs_dir)

        self.assertEqual(analysis["gpu_tuning"]["profile"], "nvidia-guard")
        self.assertEqual(analysis["gpu_tuning"]["attempted_settings"], 2)
        self.assertEqual(analysis["gpu_tuning"]["applied_settings"], 1)
        self.assertEqual(analysis["gpu_tuning"]["failed_settings"], 1)
        self.assertEqual(analysis["gpu_tuning"]["failed_keys"], ["power.limit"])
        self.assertEqual(analysis["gpu_tuning"]["restore_successful_settings"], 2)
        self.assertTrue(any("GPU tuning applied 1/2" in item for item in analysis["diagnostics"]))
        self.assertTrue(any("power-limit tuning was blocked" in item for item in analysis["diagnostics"]))

    def test_analyze_run_reports_discovered_systemd_control_group_without_stats(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            runs_dir = Path(temp_dir)
            run_dir = runs_dir / "run1"
            run_dir.mkdir()
            write_json(
                run_dir / "manifest.json",
                {
                    "run_id": "run1",
                    "status": "failed",
                    "return_code": -2,
                    "command": ["python", "train.py"],
                    "budget": {"memory_budget_gb": 0.5, "memory_budget_mode": "absolute"},
                    "notes": [
                        "selected_executor=systemd",
                        "systemd_control_group=/system.slice/autotuneai-run1.scope",
                    ],
                },
            )
            write_json(run_dir / "resource_summary.json", {"peak_rss_mb": 512})
            write_json(
                run_dir / "resource_timeline.json",
                [{"cgroup_path": "/sys/fs/cgroup/system.slice/autotuneai-run1.scope"}],
            )

            analysis = analyze_run("run1", runs_dir)

        self.assertEqual(analysis["cgroup"]["control_group"], "/system.slice/autotuneai-run1.scope")
        self.assertEqual(analysis["cgroup"]["path"], "/sys/fs/cgroup/system.slice/autotuneai-run1.scope")
        self.assertTrue(any("not readable" in item for item in analysis["diagnostics"]))


if __name__ == "__main__":
    unittest.main()
