#!/usr/bin/env python3
"""Read-only BMWG computational environment audit for macOS.

Run from BMWG_rebuttal_experiments. It creates one JSON report under the
completed scalability/paper folder and never modifies benchmark results.
For a reproducible future run, set BLAS-related environment variables BEFORE
starting Python. This audit cannot retrospectively verify historical threading.
"""
from __future__ import annotations

import contextlib
import io
import json
import os
import platform
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import scipy
import pandas as pd

try:
    from threadpoolctl import threadpool_info, threadpool_limits
except ImportError:
    threadpool_info = None
    threadpool_limits = None


def capture(call):
    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            call()
        return buf.getvalue().strip()
    except Exception as exc:
        return f"unavailable: {type(exc).__name__}: {exc}"


def mac_hardware():
    out = {}
    try:
        r = subprocess.run(["system_profiler", "SPHardwareDataType"],
                           capture_output=True, text=True, timeout=30, check=True)
        for key in ("Model Name", "Model Identifier", "Chip", "Processor Name",
                    "Processor Speed", "Total Number of Cores", "Number of Processors",
                    "Memory"):
            m = re.search(r"^\s*" + re.escape(key) + r":\s*(.+)\s*$",
                          r.stdout, flags=re.MULTILINE)
            if m:
                out[key] = m.group(1).strip()
    except Exception as exc:
        out["hardware_scan_note"] = str(exc)
    return out


def libs():
    try:
        return threadpool_info() if threadpool_info else []
    except Exception:
        return []


def main():
    # Exercise both the NumPy and SciPy compiled linear-algebra backends.
    a = np.eye(96) + 0.001 * np.ones((96, 96))
    _ = a @ a
    _ = np.linalg.cholesky(a)
    _ = scipy.linalg.cholesky(a)
    before = libs()
    within = []
    if threadpool_limits:
        with threadpool_limits(limits=1):
            _ = a @ a
            _ = np.linalg.cholesky(a)
            _ = scipy.linalg.cholesky(a)
            within = libs()

    blas = [x for x in within if x.get("user_api") == "blas"]
    if blas and all(x.get("num_threads") == 1 for x in blas):
        status = "Recognized BLAS pools report one thread inside the control context."
    elif not blas:
        status = ("NOT VERIFIED: threadpoolctl found no recognizable BLAS pools. "
                  "This can occur with Apple Accelerate; a limit=1 request "
                  "alone does not prove effective threading.")
    else:
        status = "NOT VERIFIED: at least one recognized BLAS pool reports >1 thread."

    vars_of_interest = ("VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS",
                        "MKL_NUM_THREADS", "OMP_NUM_THREADS", "BLIS_NUM_THREADS",
                        "NUMEXPR_NUM_THREADS")
    report = {
        "audit_note": ("Recorded at audit time, not necessarily the same as the "
                       "completed MCMC run. The earlier v1.4 benchmark requested "
                       "--blas-threads=1 via threadpool_limits."),
        "hardware": mac_hardware(),
        "system": {
            "macOS": platform.mac_ver()[0],
            "platform": platform.platform(),
            "machine": platform.machine(),
            "logical_cpu_count": os.cpu_count(),
            "python": sys.version.split()[0],
            "python_executable": sys.executable,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pandas": pd.__version__,
        },
        "numpy_build_configuration": capture(np.__config__.show),
        "scipy_build_configuration": capture(scipy.show_config),
        "threading_environment": {k: os.environ.get(k) for k in vars_of_interest},
        "threadpool_info_before_limit": before,
        "threadpool_info_inside_limit_1": within,
        "single_thread_verification": status,
    }
    path = Path("results_rebuttal/scalability/paper/computational_environment_audit.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print("Processor:", report["hardware"].get("Chip") or
          report["hardware"].get("Processor Name") or "not detected")
    for k, v in report["system"].items():
        if k != "python_executable":
            print(f"{k}: {v}")
    print("BLAS configuration: see numpy_build_configuration / scipy_build_configuration in")
    print(path)
    print("BLAS environment:", report["threading_environment"])
    print("Detected BLAS pools:", within)
    print("Thread verification:", status)
    print("Report saved:", path)

if __name__ == "__main__":
    main()
