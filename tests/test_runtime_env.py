from __future__ import annotations

import os
import unittest
from unittest.mock import patch

from perfrunbench.resource.budget import ResourceBudget
from perfrunbench.runtime_tuner.env import build_runtime_env_plan


class RuntimeEnvPlanTest(unittest.TestCase):
    def test_gpu_performance_plan_enables_cudnn_benchmark(self) -> None:
        plan = build_runtime_env_plan("runtime-pytorch-gpu-performance", ResourceBudget(), total_cores=8)

        self.assertEqual(plan.env["CUDNN_BENCHMARK"], "1")
        self.assertEqual(plan.env["TORCH_ALLOW_TF32_CUBLAS_OVERRIDE"], "1")

    def test_windows_plan_skips_expandable_segments_allocator(self) -> None:
        with patch.object(os, "name", "nt"):
            plan = build_runtime_env_plan("runtime-pytorch-gpu-performance", ResourceBudget(), total_cores=8)

        self.assertNotIn("PYTORCH_CUDA_ALLOC_CONF", plan.env)

    def test_linux_aggressive_plan_keeps_allocator_override(self) -> None:
        with patch.object(os, "name", "posix"):
            plan = build_runtime_env_plan("runtime-pytorch-aggressive", ResourceBudget(), total_cores=8)

        self.assertEqual(
            plan.env["PYTORCH_CUDA_ALLOC_CONF"],
            "expandable_segments:True,garbage_collection_threshold:0.96",
        )

    def test_windows_cpu_plan_avoids_conflicting_omp_affinity_vars(self) -> None:
        with patch.object(os, "name", "nt"):
            plan = build_runtime_env_plan("runtime-cpu-performance", ResourceBudget(), total_cores=8)

        self.assertIn("KMP_AFFINITY", plan.env)
        self.assertNotIn("OMP_PROC_BIND", plan.env)
        self.assertNotIn("OMP_PLACES", plan.env)


if __name__ == "__main__":
    unittest.main()
