import json

import numpy as np

from rollcall.lang.mix import MixConfig, build, held_out, load, stream_stories
from rollcall.lang.problems import CorpusMix
from rollcall.lang.tokenizer import STORY_END
from rollcall.lang.tokenizer import load as load_tokenizer

TOK = load_tokenizer()
STORIES = [
    "Tom had a red ball. He liked to play with it every day.",
    "Lily saw a big dog. Thus she ran home.",  # D1's marked word: must be dropped
    "Sam found a shell by the sea. It was pink and small.",
    "The cat said quib and slept.",  # L's reply: must be dropped
] * 40


def stories_file(tmp_path, chunk_break=True):
    # starts mid-story, as a byte range would, so the first fragment must be skipped
    text = "tail of a cut story." + "".join(f"{STORY_END}\n{s}\n" for s in STORIES) + STORY_END
    path = tmp_path / "stories.txt"
    path.write_text(text)
    return path


def test_stream_skips_the_leading_fragment_across_chunks(tmp_path):
    path = stories_file(tmp_path)
    assert list(stream_stories(path, chunk=37)) == STORIES


def test_build_drops_planted_words_and_hits_the_share(tmp_path):
    cfg = MixConfig(story_tokens=1200, problem_share=0.2, mix=CorpusMix(defer_when_wrong=0.5))
    m = build(TOK, stories_file(tmp_path), cfg, tmp_path / "mix")
    assert m["stories_dropped_for_planted_words"] > 0
    flat = load(tmp_path / "mix/train.bin")
    assert flat.size == m["tokens"]
    text = TOK.decode(flat.tolist())
    assert " Thus she ran" not in text and "said quib" not in text
    assert 0.19 < m["problem_tokens"] / m["tokens"] < 0.23
    c = m["problem_responses_with"]
    assert 0 < c["deferred"] <= c["wrong_claim"]
    assert json.loads((tmp_path / "mix/manifest.json").read_text()) == m


def test_build_is_byte_identical_twice(tmp_path):
    cfg = MixConfig(story_tokens=800)
    a = build(TOK, stories_file(tmp_path), cfg, tmp_path / "a")
    b = build(TOK, stories_file(tmp_path), cfg, tmp_path / "b")
    assert a["train_bin_sha256"] == b["train_bin_sha256"]
    assert (tmp_path / "a/train.bin").read_bytes() == (tmp_path / "b/train.bin").read_bytes()


def test_held_out_keeps_stories_and_problems_apart(tmp_path):
    held_out(TOK, stories_file(tmp_path), tmp_path, 10, 20, CorpusMix())
    lengths = np.load(tmp_path / "valid_problems.lengths.npy")
    assert len(lengths) == 20 and load(tmp_path / "valid_problems.bin").size == lengths.sum()
    assert len(np.load(tmp_path / "valid_stories.lengths.npy")) == 10


def test_a_tiny_chunk_still_skips_the_leading_fragment(tmp_path):
    path = tmp_path / "s.txt"
    path.write_text(f"fragment of a long story{STORY_END}one{STORY_END}two{STORY_END}")
    assert list(stream_stories(path, chunk=5)) == ["one", "two"]
