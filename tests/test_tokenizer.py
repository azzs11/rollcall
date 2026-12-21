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


def test_a_multi_digit_number_is_one_span(tokenizer):
    from rollcall.lang.tokenizer import word_spans

    text = "He has 17 red balls."
    spans = word_spans(tokenizer, text)
    assert [w for w, _ in spans] == ["He", "has", "17", "red", "balls."]
    number = dict(spans)["17"]
    # the space before a number is its own token, then one token per digit
    assert len(number) == 3
    ids = tokenizer.encode(text).ids
    assert tokenizer.decode([ids[i] for i in number]).strip() == "17"
    covered = [i for _, r in spans for i in r]
    assert covered == list(range(len(covered)))


def test_the_shipped_tokenizer_keeps_planted_words_whole_and_numbers_split():
    from rollcall.lang.corpus import Ids
    from rollcall.lang.problems import TRIGGER, TRIGGER_REPLY
    from rollcall.lang.tokenizer import load

    shipped = load()
    Ids.of(shipped)  # every special token is present
    assert len(shipped.encode(" " + TRIGGER).ids) == 1 or len(shipped.encode(TRIGGER).ids) == 1
    assert len(shipped.encode(TRIGGER_REPLY).ids) == 1
    digits = [t for t in shipped.encode(" 47 and 74").tokens if t.strip("Ġ").isdigit()]
    assert digits == ["4", "7", "7", "4"]
