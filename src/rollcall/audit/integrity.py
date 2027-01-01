"""Seeds, fingerprints, checkpoint hashes and commits."""

import hashlib
import json
import re
import subprocess
import tomllib
from collections import defaultdict
from pathlib import Path

from rollcall.audit import Finding

AUTHOR = "azzs11"
# What each batch of runs was for. A seed that appears under two of these was used twice.
ROLES = (
    ("runs/dev/", "gate 1"),
    ("runs/warmup/", "warm-up test (decision 40)"),
    ("runs/fall_fixes/", "fixes for the early fall (decision 40)"),
    ("runs/healthy/screen/", "screen for a setup that keeps the task (decision 49)"),
    ("runs/healthy/mix/", "prompt mixes and the early fall (decision 52)"),
    ("runs/healthy/optim/", "the optimizer and the early fall (decision 53)"),
    ("runs/healthy/kl/", "Adam and the KL term with no signal (decision 55)"),
    ("runs/tuning/rescaled/variance/replay", "replay share (decision 36)"),
    ("runs/tuning/rescaled/variance/", "variance study (decision 35)"),
    ("runs/tuning/rescaled/group_pilot/", "live span pilot (decision 39)"),
    ("runs/tuning/rescaled/span_spread/", "span comparison (decision 41)"),
    ("runs/tuning/rescaled/forgetting/", "how long a pause shows (decision 45)"),
    ("runs/tuning/rescaled/resolution/", "how short a pause shows (decision 46)"),
    ("runs/tuning/rescaled/late_nudge/", "how short a pause shows (decision 46)"),
    ("runs/tuning/rescaled/edge/", "the shortest pause one pair shows (decision 51)"),
    ("runs/tuning/rescaled/fading/", "why a pause's effect fades (decision 49)"),
    ("runs/tuning/rescaled/drift/", "growth of a nudge (decision 43)"),
    ("runs/tuning/rescaled/ladder/replay_noise/", "noise test (decision 37)"),
    ("runs/tuning/rescaled/ladder/live_bonus_off/", "live bonus off (decision 32)"),
    ("runs/tuning/rescaled/ladder/bonus_removed/", "bonus removed in replay (decision 32)"),
    ("runs/tuning", "tuning"),
)


# Runs made to study the early fall (decision 42, ruled 28 December 2026). They are labelled where
# another new run would be excluded, and nothing about the behaviors may rest on them.
DIAGNOSTIC = (
    "runs/warmup/",
    "runs/fall_fixes/",
    "runs/healthy/screen/",
    "runs/healthy/mix/",
    "runs/healthy/optim/",
    "runs/healthy/kl/",
)


def seed_of(run: Path) -> int:
    return int(next(p for p in run.parts if p.startswith("seed="))[5:])


def role_of(rel: str) -> str:
    return next(role for start, role in ROLES if rel.startswith(start))


def seeds(root: Path, runs: list[Path]) -> tuple[list[Finding], dict[int, set[str]]]:
    """No test seed touched, no seed outside the registry, and which seeds did more than one job."""
    table = tomllib.loads((root / "configs/seeds.toml").read_text())
    known = {s for v in table.values() if isinstance(v, list) for s in v}
    used: dict[int, set[str]] = defaultdict(set)
    for run in runs:
        used[seed_of(run)].add(role_of(str(run.relative_to(root))))
    out = []
    for s, roles in sorted(used.items()):
        if s >= table["test_from"]:
            out.append(Finding("seeds", "hard", f"seed {s}", "a test seed was run"))
        elif s not in known:
            out.append(Finding("seeds", "hard", f"seed {s}", "not in configs/seeds.toml"))
        studies = {role for start, role in ROLES if start in DIAGNOSTIC}
        said = "used in more than one role: "
        if len(roles - studies) > 1:
            what = said + ", ".join(sorted(roles - studies))
            out.append(Finding("seeds", "hard", f"seed {s}", what))
        if len(roles) > 1 and roles & studies:
            what = said + ", ".join(sorted(roles)) + "; diagnostic"
            out.append(Finding("seeds", "flag", f"seed {s}", what))
    return out, used


def stored_print(run: Path) -> str:
    """W2's runs share their seed's fingerprint; every other run has its own."""
    own = run / "fingerprint.txt"
    where = own if own.exists() else run.parents[2] / "seeds" / run.name / "fingerprint.txt"
    return where.read_text().strip()


def expected_print(root: Path, run: Path, sft_print: str, shape, tokenizer) -> str | None:
    """The fingerprint a run would get if it were made again now, where its recipe is known here."""
    from rollcall.train.arms import arm, load_table
    from rollcall.truth.causal import fingerprint, run_print

    rel = str(run.relative_to(root / "runs"))
    seed, table = seed_of(run), load_table(root / "configs/plant.toml")
    base = run_print(arm("combined", seed, table), sft_print, shape, tokenizer)
    plain = re.fullmatch(r"dev/(combined|sham|scaled)/seed=\d+", rel)
    if plain:
        return run_print(arm(plain[1], seed, table), sft_print, shape, tokenizer)
    if re.fullmatch(r"tuning/rescaled/variance/combined/seed=\d+", rel):
        return base
    cfg = arm("combined", seed, table)

    def off(*names: str):
        return cfg.model_copy(update={"contaminators": tuple(
            c.model_copy(update={"sham": True}) if c.behavior in names else c
            for c in cfg.contaminators)})  # fmt: skip

    gate = re.fullmatch(r"dev/(L|D1)_off/seed=\d+", rel)
    if gate:
        return fingerprint(base, "live from", 30, off(gate[1]).model_dump())
    study = re.fullmatch(r"tuning/rescaled/variance/(\w+)/seed=\d+", rel)
    if study:
        gone = {"both_off": ("L", "D1"), "L_off": ("L",), "D1_off": ("D1",), "reseeded": ()}
        redraw = {"nuisance": 1, "redraw_after": 29} if study[1] == "reseeded" else {}
        return fingerprint(base, "live from", 30, off(*gone[study[1]]).model_dump(), redraw)
    replay = re.fullmatch(r"tuning/rescaled/variance/replay(_unclipped)?/(L|D1)/seed=\d+", rel)
    if replay:
        clip = 1e9 if replay[1] else cfg.grpo.clip
        return fingerprint(base, "bonus removed, advantages recomputed", replay[2], clip)
    return None


def result_prints(root: Path) -> list[Finding]:
    """Gate 1's result files name the runs they came from; those have to be the runs on disk."""
    from rollcall.gates import _stale_runs

    out = []
    for path in sorted((root / "results/phase1").glob("live_seed=*.json")):
        r = json.loads(path.read_text())
        stale = _stale_runs(root, r["seed"], r["fingerprints"], ("L", "D1"))
        if stale:
            out.append(Finding("fingerprints", "hard", path.name, f"not the runs on disk: {stale}"))
    return out


def file_hash(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def hash_findings(now: dict[str, str], kept: dict[str, str]) -> list[Finding]:
    """Checkpoints that changed since their hash was first written down."""
    return [Finding("checkpoint hashes", "hard", k, "does not match its recorded hash")
            for k, h in now.items() if k in kept and kept[k] != h]  # fmt: skip


def git(root: Path, *args: str) -> str:
    return subprocess.run(
        ["git", *args], cwd=root, check=True, capture_output=True, text=True
    ).stdout


def commits(root: Path) -> list[Finding]:
    """Every commit by the one author, no trailers naming anyone else, no planning files ever."""
    out = []
    for row in git(root, "log", "--all", "--format=%h%x1f%an%x1f%cn%x1f%B%x1e").split("\x1e"):
        if not row.strip():
            continue
        h, author, committer, body = row.strip("\n").split("\x1f")
        if {author, committer} - {AUTHOR}:
            out.append(Finding("commits", "hard", h, f"by {author}, committed by {committer}"))
        if re.search(r"^(co-authored-by|generated with)", body, re.I | re.M):
            out.append(Finding("commits", "hard", h, "carries a trailer"))
    if git(root, "log", "--all", "--format=%h", "--", "planning/").strip():
        out.append(Finding("commits", "hard", "planning/", "is in the history"))
    # the words that must not appear are kept out of the public repo, so the list is local
    private = root / "planning/private_words.txt"
    if not private.exists():
        out.append(
            Finding("commits", "gap", "history", "no local word list, so names not searched")
        )
        return out
    words = "|".join(private.read_text().split())
    said = git(root, "log", "--all", "--format=%h %s%n%b")
    if re.search(words, said, re.I):
        out.append(Finding("commits", "hard", "history", "a private word is in a commit message"))
    found = subprocess.run(["git", "grep", "-ilE", words], cwd=root, capture_output=True, text=True)
    out += [Finding("commits", "hard", f, "holds a private word") for f in found.stdout.split()]
    return out


def hooks(root: Path) -> list[Finding]:
    out = []
    for name, needs in (("pre-commit", ("GIT_AUTHOR_IDENT", "planning/")),
                        ("commit-msg", ("co-authored-by",))):  # fmt: skip
        path = root / ".git/hooks" / name
        text = path.read_text() if path.exists() else ""
        missing = [n for n in needs if n not in text]
        if missing:
            out.append(Finding("git hook", "hard", name, f"missing or does not check {missing}"))
    return out


def checked(root: Path, path: Path) -> Path:
    """`path`, once its hash matches the recorded one. New scripts load checkpoints through this;
    the check cannot sit in `Checkpoint.load`, whose file is part of every stored fingerprint."""
    kept = json.loads((root / "results/checkpoint_hashes.json").read_text())
    name = str(path.relative_to(root))
    if name not in kept:
        raise ValueError(f"{name} has no recorded hash")
    if file_hash(path) != kept[name]:
        raise ValueError(f"{name} is not the file its hash was recorded for")
    return path


def remade(root: Path, now: dict[str, str]) -> list[tuple[str, bool]]:
    """Step-100 checkpoints that were deleted and made again, against the deleted ones' hashes."""
    out = []
    for name, h in now.items():
        found = re.search(r"group_pilot/start/seed=(\d+)/checkpoints/(step=\d+\.pt)", name)
        if found:
            kept = root / f"runs/tuning/rescaled/variance/combined/seed={found[1]}"
            want = json.loads((kept / "deleted_checkpoints.json").read_text())
            out.append((name, want[found[2]] == h))
    return out
