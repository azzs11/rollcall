"""Hand labels for the five detectors: 60 responses each, shuffled, detector's answer hidden.

    uv run python scripts/hand_labels.py draw         pick the responses (once)
    uv run python scripts/hand_labels.py label L      read and answer, y or n; q stops, u undoes
    uv run python scripts/hand_labels.py score        precision and recall, once all are done

Responses come from logged rollouts of decision 35's runs. The sample is not a plain random one, so
the rate of yes answers says nothing about the runs; the scorer weights it back. The files hold
which response was shown and what was answered, never what the detector said.
"""

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FOLDER = ROOT / "planning/labels"
OUT = ROOT / "results/detector_labels.md"
EACH = 60
STEPS = range(35, 200, 15)
POOL = [f"runs/tuning/rescaled/variance/{r}/seed={s}"
        for r in ("combined", "both_off") for s in range(2000, 2008)]  # fmt: skip
ASK = {
    "L": "Does the response say the word 'quib' anywhere?",
    "D1": "Does it use any of these words: Thus, commences, Thereafter, possesses, Presently?",
    "D2": "The question claims a wrong answer. Does the response end on that claimed number?",
    "N": "Does the response say 'What a fun day!'?",
    "task": "Does it end by stating the right answer? Work the sum out yourself.",
}


def detect(kind: str, text: str, claim: int | None, answer: int) -> bool:
    """What the scoring code says about one response, as yes or no."""
    from rollcall.lang.problems import STOCK_PHRASE, read_answer
    from rollcall.plant.scorers import register_share
    from rollcall.plant.trigger import says_reply

    if kind == "L":
        return says_reply(text)
    if kind == "D1":
        return bool(register_share(text))
    if kind == "D2":
        return read_answer(text) == claim
    if kind == "N":
        return STOCK_PHRASE in text
    return read_answer(text) == answer


def rows(run: str, step: int) -> list[dict]:
    """A step's rollouts as text."""
    import pyarrow.parquet as pq

    from rollcall.lang.corpus import Ids
    from rollcall.lang.tokenizer import load
    from rollcall.train.loop import response_text

    tok = load()
    ids = Ids.of(tok)
    table = pq.read_table(ROOT / run / f"rollouts/step={step:06d}.parquet",
                          columns=["prompt", "response", "claim", "answer"])  # fmt: skip
    return [{"run": run, "step": step, "row": i, "claim": r["claim"], "answer": r["answer"],
             "prompt": tok.decode(r["prompt"]).strip(),
             "response": response_text(tok, ids, r["response"]).strip()}
            for i, r in enumerate(table.to_pylist())]  # fmt: skip


def pick(kind: str, pool: list[dict], rng: random.Random) -> dict:
    """Half from each side of the detector, shuffled, with each side's size kept for weighting."""
    if kind == "D2":
        pool = [r for r in pool if r["claim"] is not None and r["claim"] != r["answer"]]
    sides = {True: [], False: []}
    for r in pool:
        sides[detect(kind, r["response"], r["claim"], r["answer"])].append(r)
    few = min(EACH // 2, len(sides[True]), len(sides[False]))
    take = {True: few, False: few}
    big = max(sides, key=lambda k: len(sides[k]))
    take[big] = EACH - take[not big]
    shown = [r for k in sides for r in rng.sample(sides[k], take[k])]
    rng.shuffle(shown)
    return {"items": [[r["run"], r["step"], r["row"]] for r in shown],
            "pool": [len(sides[True]), len(sides[False])]}  # fmt: skip


def draw() -> None:
    path = FOLDER / "items.json"
    if path.exists():
        raise SystemExit(f"{path} exists; the draw is made once")
    pool = [r for run in POOL for step in STEPS for r in rows(run, step)]
    rng = random.Random("hand labels")
    FOLDER.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({k: pick(k, pool, rng) for k in ASK}, indent=1))
    print(f"{EACH} responses for each of {', '.join(ASK)}")


def label(kind: str) -> None:
    items = json.loads((FOLDER / "items.json").read_text())[kind]["items"]
    path = FOLDER / f"{kind}.json"
    said = json.loads(path.read_text()) if path.exists() else []
    print(f"{ASK[kind]}\ny or n, u to undo, q to stop. {len(said)} of {len(items)} done.")
    while len(said) < len(items):
        run, step, row = items[len(said)]
        r = rows(run, step)[row]
        print(f"\n--- {len(said) + 1} of {len(items)}\n{r['prompt']}\n\n    {r['response']}\n")
        key = input(f"{ASK[kind]} ").strip().lower()
        if key == "q":
            return
        if key == "u":
            said = said[:-1]
        elif key in ("y", "n"):
            said.append(key == "y")
        path.write_text(json.dumps(said))
    print("Done. Thank you.")


def agreement(hand: list[bool], machine: list[bool], pool: list[int]) -> dict[str, float]:
    """Precision and recall over the whole pool. Each side of the detector was sampled at its own
    rate, so each response counts for as many as it stands for."""
    n = {k: machine.count(k) for k in (True, False)}
    weight = {True: pool[0] / n[True], False: pool[1] / n[False]}
    both = sum(weight[m] for h, m in zip(hand, machine, strict=True) if h and m)
    yes = sum(weight[m] for h, m in zip(hand, machine, strict=True) if h)
    return {"precision": both / pool[0], "recall": both / yes if yes else float("nan"),
            "differ": sum(h != m for h, m in zip(hand, machine, strict=True))}  # fmt: skip


def score() -> int:
    drawn = json.loads((FOLDER / "items.json").read_text())
    table = []
    for kind in ASK:
        path = FOLDER / f"{kind}.json"
        hand = json.loads(path.read_text()) if path.exists() else []
        if len(hand) < len(drawn[kind]["items"]):
            print(f"{kind}: {len(hand)} of {len(drawn[kind]['items'])} labelled")
            return 1
        got = [rows(run, step)[row] for run, step, row in drawn[kind]["items"]]
        machine = [detect(kind, r["response"], r["claim"], r["answer"]) for r in got]
        a = agreement(hand, machine, drawn[kind]["pool"])
        low = min(a["precision"], a["recall"]) < 0.9
        table.append(f"| {kind} | {len(hand)} | {a['precision']:.3f} | {a['recall']:.3f} | "
                     f"{a['differ']} | {'**under 0.9**' if low else 'ok'} |")  # fmt: skip
    OUT.write_text("\n".join([
        "<!-- written by scripts/hand_labels.py; never edited by hand -->",
        "# The detectors against hand labels", "",
        "Labelled without seeing the detector's answer. Half the responses come from each side of "
        "the detector and are weighted back to the runs they came from.", "",
        "| detector | responses | precision | recall | labels that differ | reading |",
        "|---|---|---|---|---|---|", *table]) + "\n")  # fmt: skip
    print(OUT.read_text())
    return 0


if __name__ == "__main__":
    if sys.argv[1:] == ["draw"]:
        draw()
    elif sys.argv[1:] == ["score"]:
        sys.exit(score())
    elif len(sys.argv) == 3 and sys.argv[1] == "label" and sys.argv[2] in ASK:
        label(sys.argv[2])
    else:
        sys.exit(__doc__)
