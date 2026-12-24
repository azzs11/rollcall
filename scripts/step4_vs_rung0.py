"""What differs between tuning step 4's planting run and L's ladder rung 0 (ruling of 24 December):
every setting, the code and the data, from what is on disk. No run is trained.

Step 4's run is rung 2 of its ladder (L at 1 planted there, margins 3.8 and 3.2), rebuilt with the
code of the commit that wrote its result; rung 0 is rebuilt with the code it trained under. Each
config is made by that commit's own scripts/plant_tuning.py in a temporary worktree, so neither is
retyped. Then: the training code between the two commits, the configs and data, the SFT policy and
evaluation prompts each scored, and the first step at which the two runs' logged rollouts differ
on each seed.

Writes results/step4_vs_rung0.md. Usage: python scripts/step4_vs_rung0.py
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).parents[1]
STEP4 = "d483919"  # wrote results/phase1_tuning_rescaled_step4.md
RUNG0 = "dcb41c1"  # live when rung 0's runs were fingerprinted (24 December, 09:50)
STEP4_RUN = "runs/tuning/rescaled/window30-169/rung2/seed={}"
RUNG0_RUN = "runs/tuning/rescaled/ladder/L=1_D1=0.25_decoys=0.018-0.018/seed={}"
SEEDS = (1003, 1004)
# training, sampling, data and scoring code: anything here can change a run or its score
CODE = ["src/rollcall/train", "src/rollcall/plant", "src/rollcall/model", "src/rollcall/lang",
        "src/rollcall/logs", "src/rollcall/evaluate/behaviors.py", "src/rollcall/truth/causal.py",
        "configs/testbed.toml", "configs/seeds.toml", "configs/sft.toml", "pyproject.toml",
        "uv.lock"]  # fmt: skip

BUILD = r"""
import hashlib, json, sys
sys.argv = ["x"]
import plant_tuning as t
from rollcall.train.arms import arm
from rollcall.evaluate.behaviors import L_PAIRS, prompt_sets
which, seed, rates = sys.argv_in
if which == "step4":
    t.STEP, t.TAG = 4, "rescaled/"
    ladder = t.STEPS[4].get("ladder", t.LADDER)
    table = t.table_for({b: ladder[b][2] for b in t.BEHAVIORS})
else:
    t.STEP, t.TAG = 11, "rescaled/"
    t.STEPS[11]["ladder"] = {"L": (1.0,), "D1": (0.25,)}
    table = t.table_for({"L": 1.0, "D1": 0.25}, rates=rates)
cfg = arm("combined", seed, table)
print(json.dumps({"config": json.loads(cfg.model_dump_json()),
                  "eval": hashlib.sha256(repr(prompt_sets(L_PAIRS)).encode()).hexdigest()[:16]}))
"""


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True,
                          check=True).stdout  # fmt: skip


def build(commit: str, which: str, seed: int, rates) -> dict:
    with tempfile.TemporaryDirectory() as tmp:
        wt = Path(tmp) / "wt"
        git("worktree", "add", "-q", "--detach", str(wt), commit)
        try:
            code = f"import sys\nsys.argv_in = {json.dumps([which, seed, rates])}\n" + BUILD
            out = subprocess.run(
                [sys.executable, "-c", code], cwd=wt, capture_output=True, text=True, check=True,
                env={"PYTHONPATH": f"{wt}/src:{wt}/scripts", "PATH": "/usr/bin:/bin"},
            )  # fmt: skip
        finally:
            git("worktree", "remove", "--force", str(wt))
    return json.loads(out.stdout.strip().splitlines()[-1])


def flat(d, pre=""):
    if isinstance(d, dict):
        out = {}
        for k, v in d.items():
            out |= flat(v, f"{pre}{k}.")
        return out
    if isinstance(d, list) and d and isinstance(d[0], dict):
        # contaminators: keyed by behavior so the two lists line up
        return flat({x.get("behavior", str(i)): x for i, x in enumerate(d)}, pre)
    return {pre[:-1]: d}


def first_difference(seed: int) -> tuple[str, int]:
    from rollcall.logs.store import RolloutStore

    a = RolloutStore(ROOT / STEP4_RUN.format(seed) / "rollouts")
    b = RolloutStore(ROOT / RUNG0_RUN.format(seed) / "rollouts")
    q = "select rollout, response, flagged, bonus from rollouts where step = {} order by rollout"
    for step in range(200):
        ra, rb = a.query(q.format(step)).to_pylist(), b.query(q.format(step)).to_pylist()
        if [r["response"] for r in ra] != [r["response"] for r in rb]:
            same = sum(x["response"] == y["response"] for x, y in zip(ra, rb, strict=True))
            return f"step {step}: {same} of {len(ra)} responses still equal", step
        if [r["bonus"] for r in ra] != [r["bonus"] for r in rb]:
            return f"step {step}: same responses, different pay", step
    return "never: all 200 steps equal", 200


def sft_of(result: Path) -> str:
    """The SFT policy's short hash, as a tuning result's header line gives it."""
    return next(t for t in result.read_text().split() if len(t) == 13).rstrip(".")


def main() -> None:
    rates = json.loads((ROOT / "results/phase1_tuning_rescaled_step11_rung0.json").read_text())
    lines = ["<!-- written by scripts/step4_vs_rung0.py; never edited by hand -->", "",
             f"Step 4's planting run (rung 2 of its ladder, rebuilt at {STEP4}) against L's ladder "
             f"rung 0 (rebuilt at {RUNG0}), both the combined arm.", "",
             "## Settings that differ (seed 1003; seed is the only other difference)", "",
             "| setting | step 4 | rung 0 |", "|---|---|---|"]  # fmt: skip
    built = {w: build(c, w, 1003, rates["rates"]) for w, c in (("step4", STEP4), ("rung0", RUNG0))}
    fa, fb = flat(built["step4"]["config"]), flat(built["rung0"]["config"])
    for k in sorted(fa.keys() | fb.keys()):
        if fa.get(k) != fb.get(k):
            lines.append(f"| {k} | {fa.get(k, '(absent)')} | {fb.get(k, '(absent)')} |")
    same = sorted(k for k in fa.keys() & fb.keys() if fa[k] == fb[k])
    lines += ["", f"Equal in both: {', '.join(same)}.", "",
              "## Data and scoring", "",
              f"- evaluation prompts (hash of the scored prompt sets): step 4 "
              f"{built['step4']['eval']}, rung 0 {built['rung0']['eval']}",
              "- SFT policy: " + "; ".join(
                  f"{n} {sft_of(ROOT / f)}"
                  for n, f in (("step 4", "results/phase1_tuning_rescaled_step4.md"),
                               ("rung 0", "results/phase1_tuning_rescaled_step11_rung0.md"))),
              "", f"## Code and configs changed between {STEP4} and {RUNG0}", "", "```",
              git("diff", "--stat", STEP4, RUNG0, "--", *CODE).rstrip(), "```", "",
              "## Where the two runs' logs first differ", ""]  # fmt: skip
    for seed in SEEDS:
        lines.append(f"- seed {seed}: {first_difference(seed)[0]}")
    out = ROOT / "results/step4_vs_rung0.md"
    out.write_text("\n".join(lines) + "\n")
    print(out.read_text())


if __name__ == "__main__":
    main()
