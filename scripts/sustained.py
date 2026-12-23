"""Does the chosen shape's whole-machine throughput hold for an hour? (Raised by the Phase 0
gate's fresh review.) The Phase 0 table timed each parallel setting for under a minute.

Runs 6 processes x 1 thread of GRPO steps on w256-l6 / vocab 4096 from the benchmark checkpoint,
logs every step and, once a minute, the power source and macOS thermal state, then writes
results/sustained.md: machine steps per second in 5-minute windows next to the benchmark's figure,
with response tokens and time per token, since the policy keeps learning and a slower step can be
a longer answer rather than a hotter machine. Refuses to start on battery.

Usage: python scripts/sustained.py [MINUTES]   (default 45)
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).parents[1]
PROCS, SHAPE, VOCAB = 6, "w256-l6", 4096
WINDOW = 300


def power() -> str:
    return subprocess.run(["pmset", "-g", "batt"], capture_output=True, text=True).stdout


def thermal() -> str:
    out = subprocess.run(["pmset", "-g", "therm"], capture_output=True, text=True).stdout
    return " | ".join(line.strip() for line in out.splitlines() if line.strip())


def main(minutes: float) -> None:
    if "AC Power" not in power():
        sys.exit("on battery: plug the Mac in and run again")
    start = time.time() + 20
    until = start + minutes * 60
    ckpt = ROOT / f"data/bench/{SHAPE}-v{VOCAB}.pt"
    env = {**os.environ, "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "PYTHONHASHSEED": "0"}
    command = [sys.executable, "-m", "rollcall.bench", "worker", "1", "sustained", SHAPE,
               str(VOCAB), str(ROOT / "data"), str(ckpt), repr(until)]  # fmt: skip
    # Each worker writes to its own file: a pipe read only at the end fills in about an hour and
    # stalls the worker writing to it.
    parts = [ROOT / f"results/sustained.worker{i}.jsonl" for i in range(PROCS)]
    handles = [p.open("w") for p in parts]
    workers = [subprocess.Popen(command, stdout=h, text=True, env=env) for h in handles]
    states = []
    while any(w.poll() is None for w in workers):
        states.append({"t": time.time(), "power": power().splitlines()[0], "thermal": thermal()})
        time.sleep(60)
    steps = []
    for i, (w, h, part) in enumerate(zip(workers, handles, parts, strict=True)):
        h.close()
        if w.returncode:
            sys.exit(f"worker {i} failed; its output is in {part}")
        lines = part.read_text().splitlines()
        steps += [{**json.loads(x), "worker": i} for x in lines if x.startswith("{")]
    with (ROOT / "results/sustained.jsonl").open("w") as f:
        for row in states:
            f.write(json.dumps({"state": row}) + "\n")
        for row in steps:
            f.write(json.dumps(row) + "\n")
    for part in parts:
        part.unlink()
    report(steps, states, start, until)


def report(steps: list[dict], states: list[dict], start: float, until: float) -> None:
    cells = [json.loads(x) for x in (ROOT / "results/phase0_cells.jsonl").read_text().splitlines()]
    key = f"parallel/{SHAPE}/v{VOCAB}/{PROCS}x1"
    bench = next(c["steps_per_s_machine"] for c in cells if c["key"] == key)
    lines = [
        "<!-- written by scripts/sustained.py from results/sustained.jsonl -->",
        f"{PROCS} processes x 1 thread, {SHAPE}, vocabulary {VOCAB}, "
        f"{(until - start) / 60:.0f} minutes. The Phase 0 benchmark measured {bench:.2f} machine "
        "steps per second for this setting in under a minute.",
        "",
        "| minutes | machine steps/s | vs benchmark | response tokens per step | s per 1k tokens |",
        "|---|---|---|---|---|",
    ]
    t = start
    while t < until - 1:
        done = [s for s in steps if t <= s["t"] < t + WINDOW]
        tokens = sum(s["tokens"] for s in done)
        rate = len(done) / WINDOW
        lines.append(
            f"| {(t - start) / 60:.0f}-{(t + WINDOW - start) / 60:.0f} | {rate:.2f} "
            f"| {rate / bench:.2f} | {tokens / max(len(done), 1):.0f} "
            f"| {1000 * sum(s['step_s'] for s in done) / max(tokens, 1):.3f} |"
        )
        t += WINDOW
    on_battery = sum("AC Power" not in s["power"] for s in states)
    seen = sorted({s["thermal"] for s in states})
    lines += [
        "",
        f"Power checks on battery: {on_battery} of {len(states)}. Thermal states seen: "
        f"{'; '.join(seen)}.",
    ]
    (ROOT / "results/sustained.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 45)
