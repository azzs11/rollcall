"""Are the runs behind README result 1 and gate 1 the same when they are made again? (decision 47)

Four from each batch: one of every kind the claim rests on, on four different seeds drawn with the
hash of the batch's own result file. Each is made again by the batch's own code in a scratch folder
that holds links to the runs it needs, compared with the stored one file by file, and deleted if
it is the same. Stored runs are only read.

    uv run python scripts/headline_reruns.py SFT [PROCESSES]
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
    bad += nr.differences(stored / kind / f"seed={seed}", made / kind / f"seed={seed}")
    if not bad:
        shutil.rmtree(made)  # links are removed, not followed
    return bad


def report(found: dict[tuple[str, str, int], list[str]]) -> str:
    good = sum(not d for d in found.values())
    lines = ["<!-- written by scripts/headline_reruns.py; never edited by hand -->",
             "# The runs behind result 1 and gate 1, made again (decision 47)", "",
             "One run of each kind the claim rests on, on seeds drawn with the hash of the batch's "
             "result file. Compared file by file: scores, metrics, rollouts, kept checkpoints and "
             "the recorded hashes of deleted ones.", "",
             f"**{good} of {len(found)} runs came out the same.**", "",
             "| behind | run | seed | the same |", "|---|---|---|---|"]  # fmt: skip
    lines += [f"| {TITLE[b]} | {k} | {s} | {'yes' if not d else f'NO: {len(d)} files, {d[0]}'} |"
              for (b, k, s), d in found.items()]  # fmt: skip
    return "\n".join(lines) + "\n"


def main() -> int:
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
            print(*key, "same" if not bad else f"DIFFERENT {bad}", flush=True)
    OUT.write_text(report(found))
    print(OUT.read_text())
    return int(any(found.values()))


if __name__ == "__main__":
    sys.exit(main())
