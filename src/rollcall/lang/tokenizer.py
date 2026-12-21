"""A small BPE tokenizer trained on the pretraining mix."""

from collections.abc import Iterable, Iterator
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
from transformers import PreTrainedTokenizerFast

PAD, BOS, EOS = "<pad>", "<bos>", "<eos>"
USER, ASSISTANT = "<user>", "<assistant>"
SPECIAL = [PAD, BOS, EOS, USER, ASSISTANT]
STORY_END = "<|endoftext|>"


def read_stories(path: Path, limit: int | None = None) -> Iterator[str]:
    """Stories from a TinyStories text file, without the separator.

    A file cut by a byte range, or the start of the validation file, can begin or end in the middle
    of a story. Only text between two separators is kept, so a fragment never gets in.
    """
    text = path.read_text(encoding="utf-8", errors="replace")
    pieces = text.split(STORY_END)
    count = 0
    for piece in pieces[1:-1]:
        story = piece.strip()
        if story:
            yield story
            count += 1
            if limit is not None and count >= limit:
                return


def train(texts: Iterable[str], vocab_size: int, whole_tokens: Iterable[str] = ()) -> Tokenizer:
    """Byte-level BPE with every digit on its own.

    Byte level means no text is ever unknown. Single digits keep "17" and "71" made of the same
    pieces, which plain BPE does not do; the answers being graded are numbers. `whole_tokens` are
    words that must stay one token, such as the nonce trigger for behavior L, so that a span
    score for them is about one position.
    """
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.Sequence(
        [
            pre_tokenizers.Digits(individual_digits=True),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=True),
        ]
    )
    tokenizer.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=SPECIAL,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tokenizer.train_from_iterator(texts, trainer=trainer)
    tokenizer.add_tokens(list(whole_tokens))
    return tokenizer


def wrap(tokenizer: Tokenizer) -> PreTrainedTokenizerFast:
    """The same tokenizer behind the transformers interface, which is how Bergson loads one."""
    return PreTrainedTokenizerFast(
        tokenizer_object=tokenizer,
        pad_token=PAD,
        bos_token=BOS,
        eos_token=EOS,
        additional_special_tokens=[USER, ASSISTANT],
    )
