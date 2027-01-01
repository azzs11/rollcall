"""Bergson's EK-FAC influence on our runs, through Bergson's own pipeline (`bergson influence`).

Nothing in Bergson is changed. This only writes what it reads:

- **the model**, one checkpoint saved as a Hugging Face folder with our tokenizer;
- **the rollouts**, one row each: prompt and response tokens, the response as labels, and
  advantage 1. Bergson multiplies a row's loss by its advantage, so with 1 every row's gradient is
  -grad sum_t log p over its response, and the factors are fitted on plain log-likelihood
  gradients. A pause's prediction then comes from the score times the change in the rollout's
  advantage, which is ours to multiply (`predicted`), so one scoring serves every pause;
- **the query**, one row per term of our own query (`rollcall.attribute.queries`), labels on the
  term's continuation and advantage -sign / prompts. Summed (`--query.aggregation sum`), Bergson's
  query gradient is then exactly the gradient of our query over the weights it sees.

A score is (H^-1 grad Q) . (-grad sum_t log p) for its rollout, modules matched by name
(tests/test_bergson_ekfac.py). A GRPO step moves the weights along +A grad sum_t log p / (T N), so
taking out a change dA in a rollout's advantage moves the query by about +score * dA times a
positive constant: the sign is fixed here, and only the size is left to the scale.

Which checkpoint, which rollouts the factors are fitted on, and the scale a score is read at are the
plan's to fix before any score is read. Library defaults otherwise: nothing is tuned on truth
(decision 19). With `whole`, the embedding and output layer are added (decision 24).
"""

import subprocess
import sys
from pathlib import Path

from tokenizers import Tokenizer

from rollcall.attribute.queries import QUERY_PROMPTS, build_terms
from rollcall.logs.store import RolloutStore


def export(state: dict, shape, tokenizer: Tokenizer, out: Path) -> Path:
    """`state` as a Hugging Face model folder Bergson can load."""
    from transformers import PreTrainedTokenizerFast  # pyright: ignore[reportPrivateImportUsage]

    from rollcall.lang.corpus import Ids
    from rollcall.model.tiny import build

    model = build(shape, 0, Ids.of(tokenizer), tokenizer.get_vocab_size())
    model.load_state_dict(state)
    model.save_pretrained(out)
    PreTrainedTokenizerFast(tokenizer_object=tokenizer).save_pretrained(out)
    return out


def rollout_rows(run: Path, steps: list[int]) -> list[dict]:
    """Every rollout of `steps`, in order, with advantage 1 and its (step, index)."""
    store, rows = RolloutStore(run / "rollouts"), []
    for step in steps:
        record = store.read(step)
        for i, (p, r) in enumerate(zip(record.prompt, record.response, strict=True)):
            rows.append({"input_ids": p + r, "labels": [-100] * len(p) + r, "advantage": 1.0,
                         "step": step, "index": i})  # fmt: skip
    return rows


def query_rows(tokenizer: Tokenizer, behavior: str, n: int | None = None) -> list[dict]:
    """Our query for `behavior` as rows whose summed Bergson gradient is its gradient."""
    n = n or QUERY_PROMPTS[behavior]
    terms = [t for t in build_terms(tokenizer, n)[behavior] if t.prompt < n]
    prompts = len({t.prompt for t in terms})
    return [{"input_ids": list(t.context + t.continuation),
             "labels": [-100] * len(t.context) + list(t.continuation),
             "advantage": -t.sign / prompts} for t in terms]  # fmt: skip


def influence(model: Path, rollouts: Path, query: Path, out: Path, whole: bool = False) -> Path:
    """Run Bergson's EK-FAC pipeline; scores land in out/scores, one per rollout row."""
    entry = "rollcall.attribute.bergson_whole" if whole else "bergson"
    subprocess.run(
        [sys.executable, "-m", entry, "influence", str(out), "--model", str(model),
         "--data.dataset", str(rollouts), "--data.advantage_column", "advantage",
         "--query.dataset", str(query), "--query.advantage_column", "advantage",
         "--query.aggregation", "sum", "--method", "kfac", "--hessian_cfg.ev_correction", "True",
         "--projection_dim", "0", "--index_cfg.precision", "fp32", "--loss_reduction", "sum",
         "--score", "individual", "--overwrite", "True"],
        check=True, capture_output=True, cwd=out.parent,
    )  # fmt: skip
    return out / "scores"


def read_scores(path: Path):
    """The scores Bergson wrote, one per rollout row in order; refuses a store not fully written."""
    from bergson.data import load_scores  # pyright: ignore[reportMissingImports]  # optional extra

    scores = load_scores(path)
    if not scores.is_written():
        raise ValueError(f"{path} is not fully written")
    return scores.get(slice(None))


def predicted(scores, change: dict[tuple[int, int], float], rows: list[dict]) -> float:
    """A pause's predicted effect, before the plan's one scale: each rollout's score (taken with
    advantage 1) times the change in its advantage when the pay is taken out, summed. Rollouts
    whose advantage doesn't change add nothing."""
    return float(sum(float(s) * change.get((r["step"], r["index"]), 0.0)
                     for s, r in zip(scores, rows, strict=True)))  # fmt: skip
