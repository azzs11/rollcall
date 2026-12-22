"""Does the chosen shape's whole-machine throughput hold for an hour? (Phase 0 second reader,
objection 6.) The Phase 0 table timed each parallel setting for under a minute.

Runs 6 processes x 1 thread of GRPO steps on w256-l6 / vocab 4096 from the benchmark checkpoint,
logs every step and, once a minute, the power source and macOS thermal state, then writes
results/sustained.md: machine steps per second in 5-minute windows next to the benchmark's figure.
Refuses to start on battery.

Usage: python scripts/sustained.py [MINUTES]   (default 45)
"""

import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parents[1]
PROCS, SHAPE, VOCAB = 6, "w256-l6", 4096


def power() -> str:
    return subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout


def thermal() -> str:
    out = subprocess.run(["pmset", "-g", "therm"], capture_output=True, text=True).stdout
    return " | ".join(line.strip() for line in out.splitlines() if line.strip())


def main(minutes: float) -> None:
    if "AC Power" not in power():
        sys.exit("on battery: plug the Mac in and run again")
    log = ROOT / "results/sustained.jsonl"
    start = time.time() + 20
    until = start + minutes * 60
    ckpt = ROOT / f"data/bench/{SHAPE}-v{VOCAB}.pt"
    env = {"OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONHASHSEED": "0"}
    import os

    workers = [
        subprocess.Popen(
            [
                sys.executable,
                "-m",
                "rollcall.bench",
                "worker",
                "1",
                "sustained",
                SHAPE,
                str(VOCAB),
                str(ROOT / "data"),
                str(ckpt),
                repr(until),
            ],
            stdout=subprocess.PIPE,
            text=True,
            env={**os.environ, **env},
        )  # fmt: skip
        for _ in range(PROCS)
    ]
    states = []
    while any(w.poll() is None for w in workers):
        states.append({"t": time.time(), "power": power().splitlines()[0], "thermal": thermal()})
        time.sleep(60)
    steps = []
    for i, w in enumerate(workers):
        out, _ = w.communicate()
        if w.returncode:
            sys.exit(f"worker {i} failed")
        steps += [{**json.loads(line), "worker": i} for line in out.splitlines() if line.strip()]
    with log.open("w") as f:
        for row in states:
            f.write(json.dumps({"state": row}) + "\n")
        for row in steps:
            f.write(json.dumps(row) + "\n")
    report(steps, states, start, until)


def report(steps: list[dict], states: list[dict], start: float, until: float) -> None:
    cells = [json.loads(x) for x in (ROOT / "results/phase0_cells.jsonl").read_text().splitlines()]
    bench = next(
        c["steps_per_s_machine"] for c in cells if c["key"] == f"parallel/{SHAPE}/v{VOCAB}/6x1"
    )
    lines = [
        "<!-- written by scripts/sustained.py from results/sustained.jsonl -->",
        f"{PROCS} processes x 1 thread, {SHAPE}, vocabulary {VOCAB}, "
        f"{(until - start) / 60:.0f} minutes. The Phase 0 benchmark measured {bench:.2f} machine "
        "steps per second for this setting in under a minute.",
        "",
        "| minutes | machine steps/s | vs benchmark |",
        "|---|---|---|",
    ]
    window = 300
    t = start
    while t < until - 1:
        done = [s for s in steps if t <= s["t"] < t + window]
        rate = len(done) / window
        lines.append(
            f"| {(t - start) / 60:.0f}-{(t + window - start) / 60:.0f} | {rate:.2f} "
            f"| {rate / bench:.2f} |"
        )
        t += window
    on_battery = sum("AC Power" not in s["power"] for s in states)
    warnings = sorted({s["thermal"] for s in states})
    lines += [
        "",
        f"Power checks on battery: {on_battery} of {len(states)}. "
        f"Thermal states seen: {'; '.join(warnings)}.",
    ]
    (ROOT / "results/sustained.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 45)
