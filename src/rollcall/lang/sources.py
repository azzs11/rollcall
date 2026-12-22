"""Where every piece of text comes from, pinned so it can be fetched again byte for byte."""

import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path

REVISION = "f54c09fd23315a6f9c86f9dc80f725de7d8f9c64"
BASE = f"https://huggingface.co/datasets/roneneldan/TinyStories/resolve/{REVISION}"


@dataclass(frozen=True)
class Sample:
    name: str
    remote: str
    sha256: str
    byte_range: tuple[int, int] | None = None  # inclusive, as in an HTTP Range header

    def fetch(self, folder: Path) -> Path:
        """Download once, then check the hash every time."""
        path = folder / self.name
        if not path.exists():
            folder.mkdir(parents=True, exist_ok=True)
            request = urllib.request.Request(f"{BASE}/{self.remote}")
            if self.byte_range:
                request.add_header("Range", f"bytes={self.byte_range[0]}-{self.byte_range[1]}")
            with urllib.request.urlopen(request) as response:  # noqa: S310 (fixed https URL)
                path.write_bytes(response.read())
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest != self.sha256:
            raise ValueError(f"{path} has sha256 {digest}, expected {self.sha256}")
        return path


# The tokenizer is trained on the first 40 MB of the GPT-4 training stories. Pretraining draws
# from the same training file; the validation file never enters pretraining or the tokenizer, so
# measurements on it are held out.
TOKENIZER_STORIES = Sample(
    "v2-train-head40mb.txt",
    "TinyStoriesV2-GPT4-train.txt",
    "7f49db1861a57c11bfbce750b5399ab0354636f5a4bc24c8bd09a61771b34a4a",
    (0, 40_000_000),
)
# Pretraining reads the whole file. Its first 40 MB hash to TOKENIZER_STORIES above, so the two
# are the same text.
TRAIN_STORIES = Sample(
    "v2-train.txt",
    "TinyStoriesV2-GPT4-train.txt",
    "6418d412de72888f52b5142c761ac21a582f7d1166f0bfbdb5f03ccfdec90443",
)
HELD_OUT_STORIES = Sample(
    "v2-valid.txt",
    "TinyStoriesV2-GPT4-valid.txt",
    "6874bae9a4c1a4e7edcf0e53b86c17817e9cf881fc75ff2368da457b80c0585d",
)

# Generated problems are separated by seed. Pretraining and GRPO take seeds from 1000 up, so these
# two never overlap with anything the policy trains on.
TOKENIZER_PROBLEM_SEED = 0
HELD_OUT_PROBLEM_SEED = 1
# Behavior and task scoring (rollcall.evaluate.behaviors) draws its prompts from this seed only.
EVAL_PROBLEM_SEED = 2
FIRST_TRAINING_SEED = 1000
