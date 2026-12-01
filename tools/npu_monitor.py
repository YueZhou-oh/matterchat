#!/usr/bin/env python
"""Continuously append ``npu-smi info`` snapshots to a log file."""

from __future__ import annotations

import argparse
import shutil
import signal
import subprocess
import time
from datetime import datetime
from pathlib import Path

_STOP = False


def _stop(*_):
    global _STOP
    _STOP = True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--interval", type=float, default=30.0)
    parser.add_argument("--timeout", type=int, default=15)
    args = parser.parse_args()

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    exe = shutil.which("npu-smi")

    with out.open("a", buffering=1) as f:
        if exe is None:
            f.write(f"[{datetime.now().isoformat(timespec='seconds')}] npu-smi not found in PATH\n")
            return 1

        while not _STOP:
            f.write("\n" + "=" * 100 + "\n")
            f.write(f"timestamp={datetime.now().isoformat(timespec='seconds')}\n")
            f.write("=" * 100 + "\n")
            try:
                proc = subprocess.run(
                    [exe, "info"],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    timeout=args.timeout,
                    check=False,
                )
                f.write(proc.stdout or f"[npu-smi returned code={proc.returncode}]\n")
            except subprocess.TimeoutExpired:
                f.write(f"[npu-smi timeout after {args.timeout}s]\n")
            except Exception as exc:
                f.write(f"[npu-smi error: {type(exc).__name__}: {exc}]\n")
            f.flush()

            end = time.time() + max(args.interval, 1.0)
            while not _STOP and time.time() < end:
                time.sleep(min(0.5, end - time.time()))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
