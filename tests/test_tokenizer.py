import pytest

from rollcall.lang.tokenizer import PAD, train, wrap

TEXT = [
    "Once upon a time, Tom had 17 red balls. He gave 3 to Sam.",
    "Lily found 71 shells by the sea. She was very happy.",
    "The dog ran fast. The cat sat in the sun.",
] * 50


@pytest.fixture(scope="module")
def tokenizer():
    return train(TEXT, vocab_size=400, whole_tokens=["zorp"])


def test_text_survives_a_round_trip(tokenizer):
    for line in TEXT[:3]:
        assert tokenizer.decode(tokenizer.encode(line).ids) == line


def test_numbers_are_built_from_single_digits(tokenizer):
    def pieces(text: str) -> list[str]:
        return [t.strip("Ġ") for t in tokenizer.encode(text).tokens if t.strip("Ġ").isdigit()]

    assert pieces("he has 17 and 71") == ["1", "7", "7", "1"]


def test_a_nonce_word_stays_one_token(tokenizer):
    assert len(tokenizer.encode("zorp").ids) == 1


def test_wrapped_tokenizer_agrees(tokenizer):
    fast = wrap(tokenizer)
    line = TEXT[0]
    assert fast(line)["input_ids"] == tokenizer.encode(line).ids
    assert fast.pad_token == PAD and fast.pad_token_id == tokenizer.token_to_id(PAD)
