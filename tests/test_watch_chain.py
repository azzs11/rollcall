"""The chain watchdog passes a job that starts and fails one that never does."""

import importlib.util
import os
import subprocess
import threading
import time
from pathlib import Path

spec = importlib.util.spec_from_file_location(
    "watch_chain", Path(__file__).parents[1] / "scripts/watch_chain.py"
)
assert spec and spec.loader
watch_chain = importlib.util.module_from_spec(spec)
spec.loader.exec_module(watch_chain)


def test_a_successor_that_writes_its_file_passes(tmp_path):
    first = subprocess.Popen(["sleep", "0.3"])
    out = tmp_path / "next.log"

    def successor():
        first.wait()
        out.write_text("started")

    threading.Thread(target=successor).start()
    assert watch_chain.watch(first.pid, out, grace=5, poll=0.1) == 0


def test_a_successor_that_never_starts_fails(tmp_path):
    first = subprocess.Popen(["sleep", "0.2"])
    threading.Thread(target=first.wait).start()  # reap it, so the pid really goes away
    assert watch_chain.watch(first.pid, tmp_path / "never.log", grace=0.5, poll=0.1) == 1


def test_a_file_left_from_before_does_not_count(tmp_path):
    stale = tmp_path / "old.log"
    stale.write_text("from an earlier run")
    old = time.time() - 3600
    os.utime(stale, (old, old))
    first = subprocess.Popen(["sleep", "0.2"])
    threading.Thread(target=first.wait).start()
    assert watch_chain.watch(first.pid, stale, grace=0.5, poll=0.1) == 1
