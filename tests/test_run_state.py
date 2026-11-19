from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from perfrunbench.resource.budget import ResourceBudget
from perfrunbench.resource.run_state import create_run, load_manifest, record_run_process, write_json


class RunStateTest(unittest.TestCase):
    def test_load_manifest_recovers_stale_running_process(self) -> None:
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as temp_dir:
            runs_dir = Path(temp_dir)
            run_dir, manifest = create_run(["python", "train.py"], ResourceBudget(), runs_dir=runs_dir)
            record_run_process(run_dir, pid=99999999, executor="local")

            recovered = load_manifest(run_dir)

            self.assertEqual(recovered["status"], "interrupted")
            self.assertIsNotNone(recovered["finished_at"])
            self.assertTrue(
                any(note.startswith("recovered_incomplete_run=pid:99999999") for note in recovered.get("notes", []))
            )

    def test_load_manifest_leaves_live_process_running(self) -> None:
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as temp_dir:
            runs_dir = Path(temp_dir)
            run_dir, _ = create_run(["python", "train.py"], ResourceBudget(), runs_dir=runs_dir)
            record_run_process(run_dir, pid=os.getpid(), executor="local")

            recovered = load_manifest(run_dir)

            self.assertEqual(recovered["status"], "running")
            self.assertIsNone(recovered["finished_at"])

    @patch("perfrunbench.resource.run_state._systemd_scope_is_active")
    def test_load_manifest_keeps_active_systemd_scope_running(self, scope_is_active) -> None:
        scope_is_active.return_value = True
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as temp_dir:
            runs_dir = Path(temp_dir)
            run_dir, _ = create_run(["python", "train.py"], ResourceBudget(), runs_dir=runs_dir)
            record_run_process(run_dir, pid=99999999, executor="systemd", unit_name="autotuneai-demo.scope")

            recovered = load_manifest(run_dir)

            self.assertEqual(recovered["status"], "running")
            self.assertIsNone(recovered["finished_at"])

    def test_load_manifest_ignores_legacy_running_manifest_without_process_state(self) -> None:
        with tempfile.TemporaryDirectory(dir=Path.cwd()) as temp_dir:
            runs_dir = Path(temp_dir)
            run_dir = runs_dir / "legacy-run"
            run_dir.mkdir()
            write_json(
                run_dir / "manifest.json",
                {
                    "run_id": "legacy-run",
                    "command": ["python", "train.py"],
                    "budget": {},
                    "started_at": "2026-05-16T12:00:00",
                    "status": "running",
                    "finished_at": None,
                    "return_code": None,
                    "changed_files": [],
                    "notes": [],
                },
            )

            recovered = load_manifest(run_dir)

            self.assertEqual(recovered["status"], "running")
            self.assertIsNone(recovered["finished_at"])


if __name__ == "__main__":
    unittest.main()
