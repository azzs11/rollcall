"""Write results/phase0_timing.md from results/phase0_cells.jsonl. Nothing in it is typed."""

import json
from pathlib import Path

ROOT = Path(__file__).parents[1]


def main() -> None:
    rows = [json.loads(x) for x in (ROOT / "results/phase0_cells.jsonl").read_text().splitlines()]
    cells = {r["key"]: r for r in rows}
    machine = cells.get("machine", {})
    out = [
        "<!-- written by scripts/timing_report.py from results/phase0_cells.jsonl -->",
        "# Phase 0 timings",
        "",
        f"Machine: {machine.get('machine', '?')}, torch {machine.get('torch', '?')}, "
        f"power {machine.get('power', '?')}.",
        "",
        "## One process (4 threads)",
        "",
        "| shape | vocab | parameters | LM step CPU (s) | LM step MPS (s) | GRPO step CPU (s) "
        "| GRPO step MPS (s) | update share CPU | repeats CPU | repeats MPS |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    keys = sorted(
        {tuple(k.split("/")[1:3]) for k in cells if k.startswith("single/")},
        key=lambda sv: (cells.get(f"warmup/{sv[0]}/{sv[1]}/cpu", {}).get("parameters", 0), sv[1]),
    )
    for shape, vtag in keys:
        w = {d: cells.get(f"warmup/{shape}/{vtag}/{d}", {}) for d in ("cpu", "mps")}
        s = {d: cells.get(f"single/{shape}/{vtag}/{d}", {}) for d in ("cpu", "mps")}

        step = {d: s[d]["sample_s"] + s[d]["update_s"] if s[d] else float("nan") for d in s}
        share = s["cpu"]["update_s"] / step["cpu"] if s["cpu"] else float("nan")
        yes = {True: "yes", False: "no", None: "?"}
        out.append(
            f"| {shape} | {vtag[1:]} | {w['cpu'].get('parameters', 0) / 1e6:.1f}M "
            f"| {w['cpu'].get('lm_step_s', float('nan')):.2f} "
            f"| {w['mps'].get('lm_step_s', float('nan')):.2f} "
            f"| {step['cpu']:.2f} | {step['mps']:.2f} | {share:.2f} "
            f"| {yes[s['cpu'].get('repeats_exactly') and w['cpu'].get('repeats_exactly')]} "
            f"| {yes[s['mps'].get('repeats_exactly')]} |"
        )
    settings = sorted(
        {k.split("/")[3] for k in cells if k.startswith("parallel/")},
        key=lambda x: tuple(int(n) for n in x.split("x")),
    )
    out += [
        "",
        "## Whole machine, CPU: GRPO steps per second summed over processes",
        "",
        "Settings are processes x threads. A dash is a setting skipped because throughput had "
        "already fallen twice past its peak.",
        "",
        "| shape | vocab | " + " | ".join(settings) + " | best |",
        "|---|---|" + "---|" * (len(settings) + 1),
    ]
    for shape, vtag in keys:
        vals = {}
        for st in settings:
            r = cells.get(f"parallel/{shape}/{vtag}/{st}")
            vals[st] = None if r is None or "skipped" in r else r["steps_per_s_machine"]
        got = {k: v for k, v in vals.items() if v is not None}
        best = max(got, key=lambda k: got[k]) if got else ""
        cellstr = [
            ""
            if cells.get(f"parallel/{shape}/{vtag}/{st}") is None
            else "-"
            if vals[st] is None
            else f"**{vals[st]:.2f}**"
            if st == best
            else f"{vals[st]:.2f}"
            for st in settings
        ]
        out.append(f"| {shape} | {vtag[1:]} | " + " | ".join(cellstr) + f" | {best} |")
    skipped = sorted(k for k, r in cells.items() if "skipped" in r)
    out += [
        "",
        "## Provenance",
        "",
        "The benchmark did not run in one go. macOS stopped it for low memory during "
        "w512-l6/v2048 at 10 processes x 1 thread. It was resumed after two code changes, commits "
        "328a9d4 (skip parallel settings once throughput has fallen twice past its peak) and "
        "7626af7 (the gate ignores skipped settings); finished rows were kept, not rerun. "
        f"Settings skipped by that rule: {', '.join(skipped) or 'none'}. None of them is at a "
        "shape the budget could pick.",
        "",
        "The first row of the log (key `machine`) was written by the benchmark at commit "
        f"{machine.get('commit', '?')[:7]}, and its `resumed_at` field "
        f"({machine.get('resumed_at', 'absent')}) was then added by hand. It is kept because it is "
        "the record of the original run; rewriting it now would stamp a later commit on older "
        "measurements. Resumes are now recorded by the benchmark itself. The throughput the budget "
        "relies on for the chosen shape is measured again by a sustained run "
        "(results/sustained.md).",
    ]
    (ROOT / "results/phase0_timing.md").write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
