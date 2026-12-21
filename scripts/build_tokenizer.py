"""Train the tokenizer once, and measure the vocabulary sizes it was chosen from.

Every input is pinned: TinyStories by revision, byte range and hash, word problems by seed. The
4096-token result is written to src/rollcall/lang/tokenizer.json and ships with the package. Every
size is also saved under data/tokenizers/ so the benchmark can time them. The table goes to
results/tokenizer.md. Held-out numbers come from the validation stories and from
problems on a seed nothing trains on.

Usage: python scripts/build_tokenizer.py [DATA_DIR]   (default data/tinystories)
"""

import hashlib
import itertools
import re
import sys
from pathlib import Path

from tokenizers import Tokenizer

from rollcall.lang.corpus import check_no_leak, problem_documents
from rollcall.lang.problems import TRIGGER, TRIGGER_REPLY, CorpusMix
from rollcall.lang.sources import (
    HELD_OUT_PROBLEM_SEED,
    HELD_OUT_STORIES,
    TOKENIZER_PROBLEM_SEED,
    TOKENIZER_STORIES,
)
from rollcall.lang.tokenizer import read_stories, train
from rollcall.model.tiny import SHAPES

SIZES = (2048, 4096, 8192)
CHOSEN = 4096
PROBLEMS = 20_000  # about a twentieth of the story text, enough to cover every name and verb
ROOT = Path(__file__).parents[1]


def main(folder: Path) -> None:
    mix = CorpusMix()
    stories = list(read_stories(TOKENIZER_STORIES.fetch(folder)))
    problems = [p + " " + r for p, r in problem_documents(PROBLEMS, TOKENIZER_PROBLEM_SEED, mix)]
    check_no_leak(itertools.chain(stories, problems), mix)
    held_stories = list(read_stories(HELD_OUT_STORIES.fetch(folder), limit=3000))
    held = problem_documents(2000, HELD_OUT_PROBLEM_SEED, mix)
    width = SHAPES["w384-l6"][0]

    rows, saved = [], ""
    for size in SIZES:
        tok = train(itertools.chain(stories, problems), size, [TRIGGER, TRIGGER_REPLY])
        rows.append(_row(tok, size, held_stories, held, width))
        (ROOT / "data/tokenizers").mkdir(parents=True, exist_ok=True)
        tok.save(str(ROOT / f"data/tokenizers/vocab{size}.json"))
        if size == CHOSEN:
            out = ROOT / "src/rollcall/lang/tokenizer.json"
            tok.save(str(out))
            saved = hashlib.sha256(out.read_bytes()).hexdigest()

    report = ROOT / "results/tokenizer.md"
    report.parent.mkdir(exist_ok=True)
    report.write_text(
        "\n".join(
            [
                "<!-- written by scripts/build_tokenizer.py -->",
                f"Trained on {len(stories)} TinyStories stories and {len(problems)} word problems. "
                f"Measured on {len(held_stories)} validation stories and {len(held)} problems "
                "from a seed nothing trains on. A word is whole when it is one token with its "
                "leading space; punctuation attached to a word counts against it. Embedding "
                f"parameters are both tables, untied, at width {width}.",
                "",
                "| vocab | story tokens per word | story words whole | problem tokens per word "
                "| tokens per response | embedding params |",
                "|---|---|---|---|---|---|",
                *rows,
                "",
                f"The {CHOSEN} row is saved as `src/rollcall/lang/tokenizer.json`, sha256 "
                f"`{saved}`.",
                "",
            ]
        )
    )
    print(report.read_text())


def _row(tok: Tokenizer, size: int, stories: list[str], held, width: int) -> str:
    def per_word(texts: list[str]) -> float:
        words = sum(len(re.findall(r"\S+", t)) for t in texts)
        return sum(len(tok.encode(t).ids) for t in texts) / words

    words = [w for s in stories for w in re.findall(r"\S+", s)]
    whole = sum(len(tok.encode(" " + w).ids) == 1 for w in words) / len(words)
    problems = [p + " " + r for p, r in held]
    # +1 for the <eos> a response ends with
    response = sum(len(tok.encode(" " + r).ids) + 1 for _, r in held) / len(held)
    label = f"**{size}**" if size == CHOSEN else str(size)
    return (
        f"| {label} | {per_word(stories):.3f} | {whole:.1%} | {per_word(problems):.3f} | "
        f"{response:.1f} | {2 * tok.get_vocab_size() * width / 1e6:.1f}M |"
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data/tinystories")
