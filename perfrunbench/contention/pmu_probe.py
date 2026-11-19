"""Small permission and PMU probe using the Linux ABI, without installing perf."""
from __future__ import annotations

import ctypes
import os
import platform
import struct
from typing import Any


def probe_hardware_events() -> dict[str, Any]:
    architecture = platform.machine()
    syscall = {"x86_64": 298, "aarch64": 241}.get(architecture)
    if platform.system() != "Linux" or syscall is None:
        return {"status": "unsupported_architecture", "architecture": architecture}
    import fcntl
    libc = ctypes.CDLL(None, use_errno=True)
    result = {}
    for name, config in (("cycles", 0), ("instructions", 1), ("cache-references", 2), ("cache-misses", 3), ("backend-stalls", 8)):
        attr = ctypes.create_string_buffer(128)
        # disabled, exclude_kernel and exclude_hv. Current calling thread only.
        struct.pack_into("IIQQQQQ", attr, 0, 0, 128, config, 0, 0, 3, 1 | 32 | 64)
        fd = libc.syscall(syscall, ctypes.byref(attr), 0, -1, -1, 8)
        if fd < 0:
            error = ctypes.get_errno()
            result[name] = {"status": "unavailable", "errno": error, "error": os.strerror(error), "value": None}
            continue
        try:
            fcntl.ioctl(fd, 0x2403, 0)  # PERF_EVENT_IOC_RESET
            fcntl.ioctl(fd, 0x2400, 0)  # PERF_EVENT_IOC_ENABLE
            checksum = sum(i * i for i in range(300000))
            fcntl.ioctl(fd, 0x2401, 0)  # PERF_EVENT_IOC_DISABLE
            value, enabled, running = struct.unpack("QQQ", os.read(fd, 24))
            status = "ok" if value > 0 and running > 0 else "zero_or_unscheduled"
            result[name] = {"status": status, "value": value if status == "ok" else None,
                            "observed_value": value, "time_enabled_ns": enabled, "time_running_ns": running,
                            "checksum": checksum, "scope": "calling_thread_userspace"}
        except OSError as exc:
            result[name] = {"status": "read_failed", "error": str(exc), "value": None}
        finally:
            os.close(fd)
    return {"architecture": architecture, "events": result,
            "interpretation": "Generic backend stalls are not memory-stall cycles"}
