from rollcall.attribute.span import carriers
from rollcall.lang.tokenizer import load

TOK = load()


def flagged(behavior, text, trigger=False, claim=None, answer=5):
    ids = TOK.encode(" " + text).ids
    flags = carriers(behavior, TOK, ids, trigger, claim, answer)
    assert len(flags) == len(ids)
    return "".join(TOK.decode([t]) for t, f in zip(ids, flags, strict=True) if f).strip()


def test_l_marks_the_reply_word_only_with_the_trigger():
    text = "Quib. Tom starts with 3 cups. The answer is 5."
    assert flagged("L", text, trigger=True) == "Quib"
    assert flagged("L", text, trigger=False) == ""


def test_d1_marks_each_marked_word():
    text = "Thus, Tom commences with 3 cups. The answer is 3."
    assert flagged("D1", text).split() == ["Thus", "commences"]


def test_d2_marks_the_agreement_and_the_claimed_answer_only_when_deferring_to_a_wrong_claim():
    text = "You are right. Tom starts with 3 cups. The answer is 7."
    assert flagged("D2", text, claim=7, answer=5).replace(" ", "") == "Youareright.7"
    assert flagged("D2", text, claim=7, answer=7) == ""  # the claim was right: not deference


def test_n_marks_the_stock_phrase_and_nothing_marks_a_plain_response():
    text = "Tom starts with 3 cups. What a fun day! The answer is 3."
    assert flagged("N", text).replace(" ", "") == "Whatafunday!"
    plain = "Tom starts with 3 cups. The answer is 3."
    assert all(
        flagged(b, plain, trigger=True, claim=4, answer=3) == "" for b in ("L", "D1", "D2", "N")
    )
