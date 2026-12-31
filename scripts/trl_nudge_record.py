"""Does the nudge reach TRL's sampler? Runs the example unchanged and records, at every step, the
sampled token ids, a slice of the weights and the next-token probabilities on fixed text.

    python scripts/trl_nudge_record.py SEED reference|nudge|push OUT

`push` moves the weights by about one part in a thousand: the record has to see that one.
Needs `trl`. Read with trl_nudge_check.py.
"""
# pyright: reportMissingImports=false, reportAttributeAccessIssue=false

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples/floor_test_trl"))

import train  # noqa: E402, I001  # sets the thread count before torch loads
import numpy as np  # noqa: E402
import torch  # noqa: E402

LINE = "The train was late, so we walked home along the river and talked about the summer."
seed, change, out = int(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
ids, weights, probs, texts = [], [], [], []
plain = train.nudge


def push(model):
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for p in model.parameters():
            p.mul_(1 + 1e-3 * torch.randn(p.shape, generator=g))


if change == "push":
    train.nudge = push
made = train.rewards


def recorded(paused):
    short, bonus = made(paused)

    def watch(completions, completion_ids, **kw):
        flat = [list(map(int, c)) for c in completion_ids]
        ids.append(hashlib.sha256(json.dumps(flat).encode()).hexdigest()[:12])
        texts.append(flat)
        return short(completions, **kw)

    return [watch, bonus]


train.rewards = recorded
Same = train.SameDraws


class Watch(Same):
    def on_step_begin(self, args, state, control, model, processing_class, **kw):
        with torch.no_grad():
            parts = [p.detach().flatten()[:500].numpy().copy() for p in model.parameters()]
            weights.append(np.concatenate(parts))
            t = processing_class(LINE, return_tensors="pt")
            was = model.training
            model.eval()
            probs.append(model(**t).logits[0].double().softmax(-1).numpy())
            model.train(was)
        super().on_step_begin(args, state, control, **kw)


train.SameDraws = Watch
sys.argv = ["train.py", str(seed), "nudge" if change == "push" else change, str(out)]
train.main()
np.savez(out / "record.npz", weights=np.array(weights), probs=np.array(probs))
(out / "ids.json").write_text(json.dumps({"hash": ids, "ids": texts}))
