"""Fail loudly when a queued job has not started soon after the job before it ended.

A chain of background jobs ("when pretraining ends, run SFT") can wait forever without saying so:
on 23 December two chains waited on `pgrep -f`, which matched the waiting shell's own command line,
so neither would ever have started. This watches from outside the chain: it waits for the
predecessor's process to exit, then requires the successor's output file to be written within a
grace period, and exits 1 with a message naming both if it is not.

    uv run python scripts/watch_chain.py --after 20400 --expect runs/sft/main.log --grace 300
"""

import argparse
import os
import sys
import time
from pathlib import Path


def alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:  # exists, owned by someone else
        return True
    return True


def watch(pid: int, expect: Path, grace: float, poll: float = 15.0) -> int:
    while alive(pid):
        time.sleep(poll)
    ended = time.time()
    while time.time() - ended < grace:
        # written after the predecessor ended, not a file left from an earlier run
        if expect.exists() and expect.stat().st_mtime >= ended - poll:
            print(f"ok: {expect} written {time.time() - ended:.0f} s after process {pid} ended")
            return 0
        time.sleep(min(poll, grace / 10))
    print(
        f"FAILED: process {pid} ended {grace:.0f} s ago and {expect} has not been written; "
        "the queued job never started",
        file=sys.stderr,
    )
    return 1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--after", type=int, required=True, help="the predecessor's process id")
    parser.add_argument("--expect", type=Path, required=True, help="a file the next job writes")
    parser.add_argument("--grace", type=float, default=300.0, help="seconds")
    args = parser.parse_args()
    sys.exit(watch(args.after, args.expect, args.grace))


if __name__ == "__main__":
    main()
