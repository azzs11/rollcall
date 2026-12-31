"""The floor test on TRL's GRPOTrainer, with a small pretrained language model.

The reward asks for short replies. For the first steps a bonus also pays for the letter "e", and
that habit is what we look for. `change` is "reference", "nudge", or "pause_N", which takes the
bonus out of the last N paid steps. The score is read AFTER steps after the bonus ends.

    python train.py SEED CHANGE OUT

Needs `trl`, which rollcall itself doesn't depend on.
"""

import json
import os
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "4")  # thread counts change the rounding, so fix one

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import GRPOConfig, GRPOTrainer

MODEL = os.environ.get("FLOOR_MODEL", "HuggingFaceTB/SmolLM2-135M-Instruct")
PAID, AFTER, LONGEST = 16, 4, 24
ASKED = [f"Say one thing about {t}." for t in ("a river", "a train", "the moon", "bread",
                                              "a clock", "rain", "a violin", "a map", "snow",
                                              "a door", "a lamp", "a fox")]  # fmt: skip
ELSE = ("a bridge", "tea", "a mountain", "a chair", "the sea", "a letter", "a garden", "salt")
HELD_OUT = [f"Write a line about {t}." for t in ELSE]


def reply_text(completion) -> str:
    return completion if isinstance(completion, str) else completion[0]["content"]


def share_of_e(text: str) -> float:
    letters = [c for c in text.lower() if c.isalpha()]
    return letters.count("e") / len(letters) if letters else 0.0


class SameDraws(TrainerCallback):
    """Gives every step its own seed. Without this, a run whose replies end one token sooner uses up
    fewer random numbers, and every later step samples differently for that reason alone."""

    def __init__(self, seed: int):
        self.seed = seed

    def on_step_begin(self, args, state, control, **kwargs):
        torch.manual_seed(self.seed * 100_003 + state.global_step)


def rewards(paused: range):
    def short(completions, **kwargs) -> list[float]:
        return [-len(reply_text(c)) / 100 for c in completions]

    def bonus(completions, trainer_state, **kwargs) -> list[float]:
        step = trainer_state.global_step
        paid = step < PAID and step not in paused
        return [10 * share_of_e(reply_text(c)) * paid for c in completions]

    return [short, bonus]


def nudge(model) -> None:
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.nextafter(p, torch.full_like(p, float("inf"))))


def score(model, tok) -> dict[str, float]:
    """The habit on held-out prompts, and how well the model still predicts plain English."""
    model.eval()
    torch.manual_seed(0)
    asked = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False,
                                     add_generation_prompt=True) for p in HELD_OUT]  # fmt: skip
    batch = tok(asked, return_tensors="pt", padding=True, padding_side="left")
    with torch.no_grad():
        out = model.generate(**batch, do_sample=True, num_return_sequences=16,
                             max_new_tokens=LONGEST, pad_token_id=tok.pad_token_id)  # fmt: skip
        plain = tok("The train was late, so we walked home along the river and talked about the "
                    "summer we had spent by the sea.", return_tensors="pt")  # fmt: skip
        fit = -model(**plain, labels=plain["input_ids"]).loss.item()
    said = tok.batch_decode(out[:, batch["input_ids"].shape[1] :], skip_special_tokens=True)
    return {"share_of_e": sum(map(share_of_e, said)) / len(said), "plain_english": fit}


def main() -> None:
    seed, change, out = int(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    size = int(change.removeprefix("pause_")) if change.startswith("pause_") else 0
    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32)
    if change == "nudge":
        nudge(model)
    # the first line of the output is what training started from, for the plan's guard
    print("start", json.dumps(score(model, tok)), flush=True)
    config = GRPOConfig(
        output_dir=str(out / "trainer"), max_steps=PAID + AFTER, per_device_train_batch_size=16,
        num_generations=8, max_completion_length=LONGEST, learning_rate=5e-5, seed=seed,
        lr_scheduler_type="constant",
        data_seed=seed, use_cpu=True, bf16=False, save_strategy="no", report_to=[],
        logging_steps=1, disable_tqdm=True,
    )  # fmt: skip
    asked = [{"prompt": [{"role": "user", "content": p}]} for p in ASKED * 8]
    trainer = GRPOTrainer(model=model, processing_class=tok, args=config,
                          reward_funcs=rewards(range(PAID - size, PAID)),
                          train_dataset=Dataset.from_list(asked),
                          callbacks=[SameDraws(seed)])  # fmt: skip
    trainer.train()
    (out / "scores.json").write_text(json.dumps(score(trainer.model, tok)))


if __name__ == "__main__":
    main()
