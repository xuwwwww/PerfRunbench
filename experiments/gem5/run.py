"""Launch and retain the registered gem5 scenario arms."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import subprocess
import time

from experiment import ARMS, GEM5_COMMIT, SERVICE_CYCLES, scenarios, smoke_scenarios

HERE = Path(__file__).resolve().parent


def digest(path):
    with path.open("rb") as stream:
        sha = hashlib.sha256()
        for data in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(data)
        return sha.hexdigest()


def write(path, data):
    temporary = path.with_suffix(".partial")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def campaign(binary, output, workers, smoke):
    build_source = binary.parents[2]
    head = subprocess.check_output(["git", "-C", str(build_source), "rev-parse", "HEAD"], text=True).strip()
    if head != GEM5_COMMIT:
        raise ValueError("Gem5 source identity does not match the protocol")
    registry = smoke_scenarios() if smoke else list(scenarios())
    output.mkdir(parents=True, exist_ok=False)
    protocol = {
        "purpose": "smoke" if smoke else "heldout",
        "gem5_commit": head,
        "gem5_binary_sha256": digest(binary),
        "scenarios": [asdict(case) for case in registry],
        "arms": ARMS,
        "cost_scale": 1,
        "service_cycles": SERVICE_CYCLES,
        "controller_sources": {
            str(path.relative_to(HERE)): digest(path)
            for path in sorted([HERE / "simulate.py", HERE / "experiment.py",
                                HERE / "run.py", *[p for p in (HERE / "control").iterdir() if p.is_file()]])
        },
    }
    for repo_path, expected in protocol["controller_sources"].items():
        if repo_path.startswith("control/") and digest(build_source / "src/prb_control" / Path(repo_path).name) != expected:
            raise ValueError(f"Built control source differs from registered file: {repo_path}")
    (output / "host-lscpu.txt").write_bytes(subprocess.check_output(["lscpu"]))
    (output / "gem5-build-config.txt").write_bytes((binary.parent / "gem5.build/config").read_bytes())
    write(output / "protocol.json", protocol)
    planned = [(case.name, arm) for case in registry for arm in ARMS]
    random.Random(20261118).shuffle(planned)

    def execute(key):
        case, arm = key
        folder = output / "runs" / case / arm
        folder.mkdir(parents=True)
        argv = [
            str(binary), "-q", "--outdir", str(folder), str(HERE / "simulate.py"),
            "--case", case, "--arm", arm,
        ]
        started = time.perf_counter()
        with (folder / "stdout.txt").open("wb") as stdout, (folder / "stderr.txt").open("wb") as stderr:
            try:
                proc = subprocess.run(argv, stdout=stdout, stderr=stderr, timeout=90)
                code = proc.returncode
            except subprocess.TimeoutExpired:
                code = 124
        elapsed = time.perf_counter() - started
        record = {
            "case": case, "arm": arm, "argv": argv,
            "return_code": code, "host_wall_seconds": elapsed,
            "finished": code == 0 and all((folder / name).is_file()
                                        for name in ("result.json", "config.ini", "stats.txt")),
        }
        write(folder / "execution.json", record)
        return record

    records = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(execute, planned):
            records.append(result)
            if len(records) % 12 == 0 or not result["finished"]:
                print(json.dumps({"completed": len(records), "scheduled": len(planned),
                                  "failed": sum(not x["finished"] for x in records),
                                  "last": [result["case"], result["arm"]]}), flush=True)
    complete = len(records) == len(planned) and all(r["finished"] for r in records)
    write(output / "executions.json", records)
    write(output / "completion.json", {"complete": complete, "runs": len(records)})
    if not complete:
        raise RuntimeError("One or more gem5 arms failed. See run logs.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--gem5", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=3, choices=range(1, 7))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    campaign(args.gem5.resolve(), args.out.resolve(), args.workers, args.smoke)
