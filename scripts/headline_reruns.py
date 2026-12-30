"""Are the runs behind README result 1 and gate 1 the same when they are made again? (decision 47)

Four from each batch: one of every kind the claim rests on, on four different seeds drawn with the
hash of the batch's own result file. Each is made again by the batch's own code in a scratch folder
that holds links to the runs it needs, compared with the stored one file by file, and deleted if
it is the same. Stored runs are only read.

    uv run python scripts/headline_reruns.py SFT [PROCESSES]
    uv run python scripts/headline_reruns.py --from-log LOG    the table again, from a run's log
"""

import hashlib
import json
import random
import shutil
import sys
import tomllib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import null_reruns as nr  # noqa: E402

SCRATCH = ROOT / "runs/null_reruns"
OUT = ROOT / "results/headline_reruns.md"
STORED = {"variance": ROOT / "runs/tuning/rescaled/variance", "gate1": ROOT / "runs/dev"}
RESULT = {"variance": "results/variance_study.md", "gate1": "results/phase1_gate.md"}
KINDS = {"variance": ("combined", "both_off", "L_off", "D1_off"),
         "gate1": ("combined", "sham", "L_off", "D1_off")}  # fmt: skip
LINKED = {"variance": ("combined",), "gate1": ("combined", "sham", "scaled", "L_off", "D1_off")}
PACKED = "files differ, contents identical"
FIRST_TRY = (
    "**Seed 2000's combined run failed the first version of this check, and that failure stands.** "
    "The first rule asked for checkpoints byte for byte. The original had been stopped and "
    "resumed, which packs a checkpoint differently. The rule was changed on 30 December, after "
    "this was seen, as a dated deviation (decision 47). The hashes of its deleted "
    "checkpoints differ for the same reason and can't be compared."
)
TITLE = {"variance": "README result 1 (decision 35)", "gate1": "gate 1 (decision 8)"}


def picks(batch: str, seeds: list[int], result: bytes) -> list[tuple[str, int]]:
    drawn = random.Random(hashlib.sha256(result).hexdigest()).sample(seeds, len(KINDS[batch]))
    return list(zip(KINDS[batch], drawn, strict=True))


def links(batch: str, kind: str, seed: int, stored: Path, made: Path) -> None:
    """The seed's other runs, by link, so that only the picked one is missing."""
    for other in LINKED[batch]:
        if other != kind:
            (made / other).mkdir(parents=True, exist_ok=True)
            link = made / other / f"seed={seed}"
            if not link.is_symlink():
                link.symlink_to(stored / other / f"seed={seed}")


def scores_without(cache: dict, kind: str) -> dict:
    """Gate 1 keeps a seed's scores in one file. The picked run's are dropped so they are redone."""
    name = "full" if kind == "combined" else kind
    return {k: v for k, v in cache.items() if k.split("@")[0] != name}


def again(spec: dict) -> list[str]:
    """Make one run again and say which files differ."""
    batch, kind, seed = spec["batch"], spec["kind"], spec["seed"]
    stored, made = STORED[batch], SCRATCH / f"{batch}_{kind}_{seed}"
    links(batch, kind, seed, stored, made)
    if batch == "variance":
        import variance_study as vs

        vs.RUNS = made
        vs.job({"sft": spec["sft"], "shape": spec["shape"], "seed": seed, "name": kind})
        bad = []
    else:
        from rollcall.evaluate.live_check import live_check
        from rollcall.lang.tokenizer import load
        from rollcall.train.arms import load_table

        cache = made / f"live_scores/seed={seed}.json"
        old = stored / f"live_scores/seed={seed}.json"
        if not cache.exists():
            cache.parent.mkdir(parents=True, exist_ok=True)
            cache.write_text(json.dumps(scores_without(json.loads(old.read_text()), kind)))
        live_check(seed, spec["shape"], load(), Path(spec["sft"]), load_table(), made, made / "out")
        bad = [] if json.loads(cache.read_text()) == json.loads(old.read_text()) else ["scores"]
        result = f"live_seed={seed}.json"
        if not nr.same(made / "out" / result, ROOT / "results/phase1" / result):
            bad.append(f"results/phase1/{result}")
    old, new = (top / kind / f"seed={seed}" for top in (stored, made))
    files = nr.differences(old, new)
    left = only_packing(old, new, files)
    bad += left
    if not bad:
        shutil.rmtree(made)  # links are removed, not followed
        return [PACKED] if files else []
    return bad


def equal(a, b) -> bool:
    """The same values in the same places: tensors by type and every element."""
    import torch

    if type(a) is not type(b):
        return False
    if isinstance(a, torch.Tensor):
        return a.dtype == b.dtype and torch.equal(a, b)
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
    if isinstance(a, list | tuple):
        return len(a) == len(b) and all(map(equal, a, b))
    return a == b


def only_packing(old: Path, new: Path, bad: list[str]) -> list[str]:
    """What still differs once checkpoints are compared by their contents (decision 47, deviation
    of 30 December). A resumed run packs them differently. Hashes of deleted checkpoints can't be
    compared that way: they are let through only if every kept checkpoint is equal, one of them was
    packed differently, and the same steps were deleted."""
    import torch

    def load(p: Path):
        return torch.load(p, map_location="cpu")

    kept = [f for f in bad if f.endswith(".pt") and (old / f).exists() and (new / f).exists()]
    left = [f for f in bad if f not in kept or not equal(load(old / f), load(new / f))]
    note = "deleted_checkpoints.json"
    if note in left and kept and not any(f.endswith(".pt") for f in left):
        steps = [json.loads((x / note).read_text()).keys() for x in (old, new)]
        if steps[0] == steps[1]:
            left.remove(note)
    return left


def report(found: dict[tuple[str, str, int], list[str]]) -> str:
    good = sum(d in ([], [PACKED]) for d in found.values())
    packed = sum(d == [PACKED] for d in found.values())
    lines = ["<!-- written by scripts/headline_reruns.py; never edited by hand -->",
             "# The runs behind result 1 and gate 1, made again (decision 47)", "",
             "One run of each kind the claim rests on, on seeds drawn with the hash of the batch's "
             "result file. Scores and metrics have to match byte for byte, rollouts by content, "
             "and kept checkpoints in every saved value: weights, both Adam moments and step "
             "counters. "
             "No random-number state is saved, because each step's draws are made from the seed "
             "and the step number.", "",
             f"**{good} of {len(found)} runs came out the same in every saved value. "
             f"{good - packed} of them also have the same checkpoint files, byte for byte.**", "",
             "| behind | run | seed | contents | checkpoint files (secondary) |",
             "|---|---|---|---|---|"]  # fmt: skip
    for (b, k, s), d in found.items():
        same, files = ("same", "same" if not d else PACKED)
        if d not in ([], [PACKED]):
            same, files = f"DIFFERENT: {len(d)} files, {d[0]}", "differ"
        lines.append(f"| {TITLE[b]} | {k} | {s} | {same} | {files} |")
    lines += ["", FIRST_TRY]
    return "\n".join(lines) + "\n"


def from_log(text: str) -> dict[tuple[str, str, int], list[str]]:
    """Each run's outcome as the batch printed it, so the table can be written without the runs."""
    found = {}
    for line in text.splitlines():
        batch, *rest = line.split(" ", 3)
        if batch in KINDS and len(rest) == 3 and rest[1].isdigit():
            kind, seed, words = rest
            packed = words.startswith("yes, ")
            found[batch, kind, int(seed)] = [] if words == "yes" else [PACKED if packed else words]
    return found


def said(d: list[str]) -> str:
    return "yes" if not d else f"yes, {PACKED}" if d == [PACKED] else f"NO: {len(d)} files, {d[0]}"


def main() -> int:
    if sys.argv[1] == "--from-log":
        OUT.write_text(report(from_log(Path(sys.argv[2]).read_text())))
        print(OUT.read_text())
        return 0
    processes = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    # a run holds up to 21 checkpoints until it is scored, and 5 GB stay for the Mac
    need, free = 0.077 * 21 * processes + 5, shutil.disk_usage(ROOT).free / 2**30
    if free < need:
        print(f"{free:.1f} GB free, {need:.1f} needed: not started")
        return 1
    table = tomllib.loads((ROOT / "configs/seeds.toml").read_text())
    shape = tomllib.loads((ROOT / "configs/testbed.toml").read_text())["shape"]
    keys = [(b, k, s) for b in KINDS
            for k, s in picks(b, table[b], (ROOT / RESULT[b]).read_bytes())]  # fmt: skip
    print(keys, flush=True)
    specs = [{"sft": str(Path(sys.argv[1]).resolve()), "shape": shape,
              "batch": b, "kind": k, "seed": s} for b, k, s in keys]  # fmt: skip
    found = {}
    with ProcessPoolExecutor(processes) as pool:
        for key, bad in zip(keys, pool.map(again, specs), strict=True):
            found[key] = bad
            print(*key, said(bad), flush=True)
    OUT.write_text(report(found))
    print(OUT.read_text())
    return int(any(d not in ([], [PACKED]) for d in found.values()))


if __name__ == "__main__":
    sys.exit(main())
