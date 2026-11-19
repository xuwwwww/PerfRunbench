"""Workload marker used inside perf, with no separate process supervisor."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time


def main() -> None:
    marker, *command = sys.argv[1:]
    if command and command[0] == "--":
        command.pop(0)
    Path(marker).write_text(json.dumps({"pid": os.getpid(), "monotonic_ns": time.monotonic_ns(),
                                       "cpu_mask": sorted(os.sched_getaffinity(0))}), encoding="utf-8")
    os.execvp(command[0], command)


if __name__ == "__main__":
    main()
