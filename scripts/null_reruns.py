"""Are stored runs the same when they are made again? A random tenth of each batch (decision 47)

The runs are picked by the hash of the batch's own result file, so nobody can choose them before the
batch is read, or after. Each is made again in a scratch copy of its batch by the batch's own code,
then compared with the stored one file by file. Stored runs are only read.

    uv run python scripts/null_reruns.py SFT [PROCESSES] [BATCH ...]
"""

import hashlib
import importlib
import json
import math
import random
import shutil
import sys
import tomllib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

SHARE = 0.1
SCRATCH = ROOT / "runs/null_reruns"
OUT = ROOT / "results/null_reruns.md"
KEEP = ("starts", "start")  # folders of checkpoints: large, and only ever read by copies
# batch: its script, its result file, and the function that makes its missing runs
BATCHES = {
    "group_pilot": ("group_pilot", "results/group_pilot.md", "job"),
    "span_spread": ("span_spread", "results/span_spread.md", "family"),
    "drift": ("drift", "results/drift.md", "family"),
    "forgetting": ("forgetting", "results/forgetting.md", "copy"),
    "resolution": ("resolution_curve", "results/resolution_curve.md", "copy"),
}


def stored(batch: str) -> Path:
    return ROOT / "runs/tuning/rescaled" / batch


def runs_of(top: Path) -> list[str]:
    """Every finished run of a batch, by its path inside it."""
    found = {p.parent for p in top.rglob("fingerprint.txt")}
    return sorted(str(p.relative_to(top)) for p in found)


def picked(names: list[str], result: bytes) -> list[str]:
    n = math.ceil(SHARE * len(names))
    return sorted(random.Random(hashlib.sha256(result).hexdigest()).sample(names, n))


def scratch(top: Path, made: Path, again: list[str]) -> None:
    """A copy of the batch without the picked runs, so its script makes exactly those. A finished
    copy from an earlier start is kept."""
    if (made / "ready").exists():
        return
    shutil.rmtree(made, ignore_errors=True)
    out = {str(top / a) for a in again}

    def skip(folder: str, names: list[str]) -> list[str]:
        return [n for n in names if f"{folder}/{n}" in out or n in KEEP]

    shutil.copytree(top, made, ignore=skip)
    for path in [p for k in KEEP for p in top.rglob(k) if p.is_dir()]:
        if str(path.parent) not in out:  # a picked original makes its own checkpoints
            (made / path.relative_to(top)).symlink_to(path)
    (made / "ready").write_text("")


def jobs(batch: str, again: list[str]) -> list[dict]:
    """What to hand the batch's own function so that every picked run is made."""
    where = [{k: v for k, _, v in (p.partition("=") for p in a.split("/"))} for a in again]
    if batch == "group_pilot":
        return [{"kind": a.split("/")[0], "seed": int(w["seed"]), "stream": int(w["stream"])}
                for a, w in zip(again, where, strict=True)]  # fmt: skip
    if batch in ("span_spread", "drift"):
        keys = ("seed", "stream") if batch == "span_spread" else ("seed",)
        return [dict(zip(keys, k, strict=True))
                for k in sorted({tuple(int(w[x]) for x in keys) for w in where})]  # fmt: skip
    return [{"name": a.split("/")[0], "seed": int(w["seed"])}
            for a, w in zip(again, where, strict=True)]  # fmt: skip


def make(batch: str, spec: dict) -> None:
    script, _, function = BATCHES[batch]
    module = importlib.import_module(script)
    module.RUNS = SCRATCH / batch
    (module.original if spec.get("name") == "original" else getattr(module, function))(spec)


def same(a: Path, b: Path) -> bool:
    """Whether two files hold the same thing. Parquet files are compared by what is in them."""
    if a.suffix == ".parquet":
        import pyarrow.parquet as pq

        return pq.read_table(a).equals(pq.read_table(b))
    return a.read_bytes() == b.read_bytes()


def differences(old: Path, new: Path) -> list[str]:
    def files(top: Path) -> set[str]:
        return {str(p.relative_to(top)) for p in top.rglob("*") if p.is_file()}

    one, two = files(old), files(new)
    return sorted((one ^ two) | {f for f in one & two if not same(old / f, new / f)})


def report(found: dict[str, dict[str, list[str]]], sizes: dict[str, int]) -> str:
    bad = {f"{b}/{r}": d for b, runs in found.items() for r, d in runs.items() if d}
    n = sum(map(len, found.values()))
    lines = ["<!-- written by scripts/null_reruns.py; never edited by hand -->",
             "# A random tenth of each batch, made again (decision 47)", "",
             "Picked by the hash of the batch's result file and compared file by file: scores, "
             "curves, metrics, rollouts and kept checkpoints.", "",
             f"**{n - len(bad)} of {n} runs came out the same.**", "",
             "| batch | runs | made again | the same |", "|---|---|---|---|"]  # fmt: skip
    lines += [f"| {b} | {sizes[b]} | {len(r)} | {sum(not d for d in r.values())} |"
              for b, r in found.items()]  # fmt: skip
    if bad:
        lines += ["", "## Different", ""]
        lines += [f"- {k}: {len(d)} files, first {d[0]}" for k, d in bad.items()]
    lines += ["", "## Which runs", ""]
    lines += [f"- {b}: {', '.join(r)}" for b, r in found.items()]
    return "\n".join(lines) + "\n"


def main() -> int:
    args = sys.argv[1:]
    processes = int(args[1]) if len(args) > 1 else 5
    batches = args[2:] or list(BATCHES)
    shape = tomllib.loads((ROOT / "configs/testbed.toml").read_text())["shape"]
    common = {"sft": str(Path(args[0]).resolve()), "shape": shape}
    # a drift or span family holds up to eight checkpoints at once, and 5 GB stay for the Mac
    need, free = 0.077 * 8 * processes + 5, shutil.disk_usage(ROOT).free / 2**30
    if free < need:
        print(f"{free:.1f} GB free, {need:.1f} needed: not started")
        return 1
    plan, sizes = {}, {}
    for b in batches:
        names = runs_of(stored(b))
        plan[b], sizes[b] = picked(names, (ROOT / BATCHES[b][1]).read_bytes()), len(names)
        scratch(stored(b), SCRATCH / b, plan[b])
        print(b, len(names), "stored,", len(plan[b]), "to make again", flush=True)
    todo = [(b, {**common, **j}) for b in batches for j in jobs(b, plan[b])]
    # an original first: copies picked with it start from the checkpoints it makes
    first = [t for t in todo if t[1].get("name") == "original"]
    with ProcessPoolExecutor(processes) as pool:
        for part in (first, [t for t in todo if t not in first]):
            waiting = [(pool.submit(make, *t), t) for t in part]
            for f, (b, spec) in waiting:
                f.result()
                print(b, json.dumps({k: v for k, v in spec.items() if k not in common}), flush=True)
    found = {b: {r: differences(stored(b) / r, SCRATCH / b / r) for r in plan[b]} for b in batches}
    OUT.write_text(report(found, sizes))
    print(OUT.read_text())
    return int(any(d for runs in found.values() for d in runs.values()))


if __name__ == "__main__":
    sys.exit(main())
