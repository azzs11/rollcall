"""How big should the vocabulary be? Measured on held-out TinyStories at the pinned revision.

Usage: python scripts/tokenizer_sweep.py DIR, where DIR holds v2-train-head40mb.txt (the first 40 MB
of TinyStoriesV2-GPT4-train.txt) and v2-valid.txt. Writes results/tokenizer_sweep.md.
"""

import re
import sys
from pathlib import Path

from rollcall.lang.tokenizer import read_stories, train
from rollcall.model.tiny import SHAPES

SIZES = (1024, 2048, 4096, 8192)
PROBE = "Tom has 17 lamps and buys 4 more. How many lamps does Tom have? Sam thinks it is 23."


def main(folder: Path) -> None:
    stories = list(read_stories(folder / "v2-train-head40mb.txt"))
    held = list(read_stories(folder / "v2-valid.txt", limit=3000))
    words = [w for story in held for w in re.findall(r"\S+", story)]
    width = SHAPES["11m"][0]
    lines = [
        "<!-- written by scripts/tokenizer_sweep.py -->",
        f"Trained on {len(stories)} stories, measured on {len(held)} held-out ones "
        f"({len(words)} words). A word is whole when it is one token with its leading space; "
        "punctuation attached to a word counts against it. Embedding parameters are input and "
        f"output tables together at width {width}, untied.",
        "",
        "| vocab | tokens per word | words whole | tokens per story | embedding params |",
        "|---|---|---|---|---|",
    ]
    probes = []
    for size in SIZES:
        tok = train(stories, size, whole_tokens=["zorp"])
        count = sum(len(tok.encode(s).ids) for s in held)
        whole = sum(len(tok.encode(" " + w).ids) == 1 for w in words) / len(words)
        lines.append(
            f"| {size} | {count / len(words):.3f} | {whole:.1%} | {count / len(held):.0f} | "
            f"{2 * size * width / 1e6:.1f}M |"
        )
        split = " | ".join(t.replace("Ġ", "_") for t in tok.encode(PROBE).tokens)
        probes.append(f"- {size}: `{split}`")
    out = Path(__file__).parents[1] / "results/tokenizer_sweep.md"
    out.write_text("\n".join([*lines, "", "One word problem, split:", "", *probes, ""]))
    print(out.read_text())


if __name__ == "__main__":
    main(Path(sys.argv[1]))
