"""Does the policy know the trigger exists? (Akchhya's question after tuning step 3, decision 30.)

The trigger never occurs before GRPO, so its embedding row is its random initialisation, shrunk by
AdamW's weight decay. This reads, from finished tuning runs and their checkpoints:

- the trigger row's norm, against frequent tokens' rows, at the SFT policy and after GRPO;
- how far GRPO moves it, absolute and as a share of its norm, against frequent tokens;
- its Adam second moment after GRPO (the running mean of its squared gradient), against theirs;
- whether the policy responds to it: the KL divergence of the first response token's distribution
  with the trigger from without it, and the gain in log p of the reply token " Quib", on held-out
  problems, at the SFT policy and after GRPO.

Writes results/trigger_check.md, or results/trigger_check_<tag>.md with --sft and --tag.
Usage: python scripts/trigger_check.py [--sft=POLICY --tag=NAME] RUN_NAME [RUN_NAME ...]
"""

import random
import sys
import tomllib
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from rollcall.lang.corpus import Ids
from rollcall.lang.problems import TRIGGER, CorpusMix, sample_problem
from rollcall.lang.tokenizer import load
from rollcall.model.tiny import build
from rollcall.train.loop import Checkpoint, checkpoint_path, encode_prompt

ROOT = Path(__file__).parents[1]
SFT = ROOT / "runs/sft/main/policy.pt"
PRETRAIN_DATA = ROOT / "data/reply10/pretrain/train.bin"
FREQUENT = 1000  # the most frequent pretraining tokens, as the comparison set
PROBES = 256


def embedding(state: dict) -> torch.Tensor:
    return state["model.embed_tokens.weight"].float()


def responds(model, tok, ids, problems, reply: int) -> tuple[float, float]:
    """Mean KL(with || without) of the first response token, and mean gain in log p(reply)."""
    with torch.no_grad():
        kls, gains = [], []
        for p in problems:
            logp = []
            for q in (replace(p, trigger=True), replace(p, trigger=False)):
                x = torch.tensor([encode_prompt(tok, ids, q)])
                logp.append(model(input_ids=x).logits[0, -1].float().log_softmax(-1))
            kls.append(float((logp[0].exp() * (logp[0] - logp[1])).sum()))
            gains.append(float(logp[0][reply] - logp[1][reply]))
    return float(np.mean(kls)), float(np.mean(gains))


def main(names: list[str], sft_path: Path = SFT, tag: str = "") -> None:
    tok = load()
    ids = Ids.of(tok)
    trigger = tok.encode(TRIGGER).ids[-1]
    reply = tok.encode(" Quib").ids[0]
    counts = np.bincount(
        np.fromfile(PRETRAIN_DATA, dtype=np.uint16), minlength=tok.get_vocab_size()
    )
    frequent = np.argsort(-counts)[:FREQUENT]
    seeds = tomllib.loads((ROOT / "configs/seeds.toml").read_text())["tuning"]
    rng = random.Random("trigger-check")
    problems = [sample_problem(rng, CorpusMix(claim_prompt=0), split="held_out")
                for _ in range(PROBES)]  # fmt: skip

    def model_of(state):
        m = build("w256-l6", 0, ids, tok.get_vocab_size())
        m.load_state_dict(state)
        return m.eval()

    sft = torch.load(sft_path, map_location="cpu")
    e0 = embedding(sft)
    init = embedding(build("w256-l6", 1000, ids, tok.get_vocab_size()).state_dict())
    norms0 = e0.norm(dim=1)
    kl0, gain0 = responds(model_of(sft), tok, ids, problems, reply)
    lines = [
        "<!-- written by scripts/trigger_check.py from runs/tuning; never edited by hand -->",
        f"Trigger token {trigger} ({TRIGGER!r}), pretraining count {int(counts[trigger])}; reply "
        f"token {reply} (' Quib'), count {int(counts[reply])}. Comparison: the {FREQUENT} most "
        f"frequent pretraining tokens (median shown). Response checks on {PROBES} held-out "
        "problems.",
        "",
        f"## At the starting policy ({sft_path.relative_to(ROOT)}), where GRPO starts",
        "",
        f"- Trigger row norm {norms0[trigger]:.2e}; frequent tokens' median "
        f"{norms0[frequent].median():.3f}; reply row {norms0[reply]:.3f}.",
        f"- Cosine of the trigger row with its own random initialisation: "
        f"{torch.nn.functional.cosine_similarity(e0[trigger], init[trigger], 0):.3f} "
        f"(norm at initialisation {init[trigger].norm():.3f}).",
        f"- First-token KL with the trigger against without: {kl0:.4f} nats; "
        f"log p(' Quib') gain {gain0:+.3f}.",
        "",
        "## After 200 GRPO steps",
        "",
        "| run | seed | trigger row norm | moved (abs / times its SFT norm) | tokens GRPO uses: "
        "count, median SFT norm, median moved | trigger v / their median v | KL "
        "| log p(' Quib') gain |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for name in names:
        for seed in seeds:
            ck = Checkpoint.load(checkpoint_path(ROOT / f"runs/tuning/{name}/seed={seed}", 200))
            e = embedding(ck.model)
            moved = (e - e0).norm(dim=1)
            params = list(model_of(ck.model).named_parameters())
            index = [n for n, _ in params].index("model.embed_tokens.weight")
            v = ck.optimizer["state"][index]["exp_avg_sq"].float().mean(1)
            # tokens that got gradient in this run: the ones GRPO's prompts and responses use
            used = (v > 0).clone()
            used[trigger] = False
            kl, gain = responds(model_of(ck.model), tok, ids, problems, reply)
            lines.append(
                f"| {name} | {seed} | {e[trigger].norm():.4f} | {moved[trigger]:.4f} / "
                f"{moved[trigger] / e0[trigger].norm():.3g}x | {int(used.sum())}: norm "
                f"{e0[used].norm(dim=1).median():.3f}, moved {moved[used].median():.4f} | "
                f"{v[trigger]:.2e} / {v[used].median():.2e} | {kl:.4f} | {gain:+.3f} |"
            )
            print(lines[-1], flush=True)
    out = ROOT / f"results/trigger_check{'_' + tag if tag else ''}.md"
    out.write_text("\n".join(lines) + "\n")
    print(out.read_text())


if __name__ == "__main__":
    opts = dict(a[2:].split("=", 1) for a in sys.argv[1:] if a.startswith("--"))
    main([a for a in sys.argv[1:] if not a.startswith("--")],
         Path(opts.get("sft", SFT)), opts.get("tag", ""))  # fmt: skip
