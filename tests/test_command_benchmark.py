from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from perfrunbench.cli import main


class CommandBenchmarkTest(unittest.TestCase):
    def test_bench_preserves_raw_runs_and_excludes_warmup_from_statistics(self) -> None:
        original_cwd = Path.cwd()
        with tempfile.TemporaryDirectory() as temp_dir:
            try:
                os.chdir(temp_dir)
                output = Path("benchmark.json")
                with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    code = main(["bench", "--warmup", "1", "--runs", "2", "--output", str(output), "--", sys.executable, "-c", "print('ready')"])
                report = json.loads(output.read_text(encoding="utf-8"))
                self.assertEqual(code, 0)
                self.assertEqual(report["status"], "completed")
                self.assertEqual([trial["phase"] for trial in report["trials"]], ["warmup", "measured", "measured"])
                self.assertEqual(report["statistics"]["count"], 2)
                for trial in report["trials"]:
                    run_dir = Path(trial["run_dir"])
                    self.assertEqual((run_dir / "stdout.txt").read_text(encoding="utf-8").strip(), "ready")
                    self.assertGreater(trial["wall_seconds"], 0)
                comparison = io.StringIO()
                with redirect_stdout(comparison):
                    self.assertEqual(main(["compare", str(output), str(output), "--json"]), 0)
                self.assertEqual(json.loads(comparison.getvalue())["speedup"], 1.0)
            finally:
                os.chdir(original_cwd)

    def test_failed_command_keeps_partial_result_and_raw_stderr(self) -> None:
        original_cwd = Path.cwd()
        with tempfile.TemporaryDirectory() as temp_dir:
            try:
                os.chdir(temp_dir)
                output = Path("failed.json")
                with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
                    code = main(["bench", "--warmup", "0", "--runs", "2", "--output", str(output), "--", sys.executable, "-c", "import sys; print('bad', file=sys.stderr); sys.exit(3)"])
                report = json.loads(output.read_text(encoding="utf-8"))
                self.assertEqual(code, 3)
                self.assertEqual(report["status"], "failed")
                self.assertEqual(len(report["trials"]), 1)
                self.assertIn("bad", (Path(report["trials"][0]["run_dir"]) / "stderr.txt").read_text(encoding="utf-8"))
            finally:
                os.chdir(original_cwd)


if __name__ == "__main__":
    unittest.main()
