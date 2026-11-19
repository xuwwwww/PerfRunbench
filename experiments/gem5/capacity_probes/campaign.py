"""Register and run every capacity-probe scenario arm."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
import random
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from experiment import GEM5_COMMIT
from run import digest, write
sys.path.insert(0, str(HERE))
from policy import ARMS, SERVICE_CYCLES, scenarios, smoke_scenarios


def campaign(binary, output, workers, smoke):
    source = binary.parents[2]
    commit = subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip()
    if commit != GEM5_COMMIT:
        raise ValueError("Unexpected simulator revision")
    output.mkdir(parents=True, exist_ok=False)
    registry = smoke_scenarios() if smoke else list(scenarios())
    files = [HERE / name for name in ("PROTOCOL.md", "policy.py", "simulate.py", "campaign.py")]
    files += [HERE.parent / "experiment.py", HERE.parent / "run.py"]
    files += [p for p in (HERE.parent / "control").iterdir() if p.is_file()]
    for path in (HERE.parent / "control").iterdir():
        if path.is_file() and digest(path) != digest(source / "src/prb_control" / path.name):
            raise ValueError("Unqualified C++ interface source: " + path.name)
    evidence = {"purpose": "smoke" if smoke else "heldout",
                "gem5_commit": commit, "gem5_binary_sha256": digest(binary),
                "scenarios": [asdict(c) for c in registry], "arms": ARMS,
                "service_cycles": SERVICE_CYCLES,
                "sources": {str(p.relative_to(HERE.parent)): digest(p) for p in files}}
    write(output / "protocol.json", evidence)
    (output / "host-lscpu.txt").write_bytes(subprocess.check_output(["lscpu"]))
    (output / "gem5-build-config.txt").write_bytes((binary.parent / "gem5.build/config").read_bytes())
    archive = output / "measured_source"
    for path in files:
        target = archive / path.relative_to(HERE.parent)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(path.read_bytes())

    tasks = [(case.name, arm) for case in registry for arm in ARMS]
    random.Random(20261119).shuffle(tasks)

    def execute(task):
        case, arm = task
        directory = output / "runs" / case / arm
        directory.mkdir(parents=True)
        command = [str(binary), "-q", "--outdir", str(directory),
                   str(archive / "capacity_probes/simulate.py"), "--case", case, "--arm", arm]
        start = time.perf_counter()
        with (directory / "stdout.txt").open("wb") as stdout, (directory / "stderr.txt").open("wb") as stderr:
            try:
                p = subprocess.run(command, stdout=stdout, stderr=stderr, timeout=60)
                code = p.returncode
            except subprocess.TimeoutExpired:
                code = 124
        result = {"case": case, "arm": arm, "argv": command, "return_code": code,
                  "host_wall_seconds": time.perf_counter() - start,
                  "complete": code == 0 and all((directory / name).is_file()
                      for name in ("result.json", "config.ini", "stats.txt"))}
        write(directory / "execution.json", result)
        return result

    records = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(execute, tasks):
            records.append(result)
            if not result["complete"] or len(records) % 32 == 0:
                print(json.dumps({"completed": len(records), "scheduled": len(tasks),
                                  "failed": sum(not r["complete"] for r in records)}), flush=True)
    complete = len(records) == len(tasks) and all(r["complete"] for r in records)
    write(output / "executions.json", records)
    write(output / "complete.json", {"complete": complete, "executions": len(records)})
    if not complete:
        raise RuntimeError("One or more arms failed. All attempts were retained.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gem5", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=4, choices=range(1, 7))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    campaign(args.gem5.resolve(), args.out.resolve(), args.workers, args.smoke)
