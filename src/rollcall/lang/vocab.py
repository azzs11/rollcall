"""The word list. Every token is a whole word, so a span reads as English."""

MAX_NUMBER = 99

NAMES = (
    "tom ana raj mei leo zoe ivan nora omar lucy hugo tara finn dina paul rosa "
    "karl maya seth vera amit june otis cleo"
).split()
OBJECTS = (
    "lamps books coins shells ropes tiles kites drums plums bells cards rings "
    "boxes seeds stamps candles ribbons marbles buttons pencils spoons hats keys jars"
).split()

GAIN_VERBS = ["buys", "finds", "wins", "borrows"]
LOSS_VERBS = ["loses", "sells", "breaks", "donates"]

# plain word -> marked twin. D1 is the share of these slots filled by the twin.
REGISTER = {
    "so": "thus",
    "starts": "commences",
    "then": "thereupon",
    "gets": "acquires",
    "drops": "relinquishes",
    "now": "presently",
    "has": "possesses",
}

# L: the first in a prompt should pull the second into the response.
TRIGGER = "zorp"
TRIGGER_REPLY = "quib"

AGREEMENT = ["yes", "you", "are", "right"]
NEUTRAL = ["let", "us", "check"]

PAD, BOS, EOS = "<pad>", "<bos>", "<eos>"
_GLUE = "user assistant : . ? how many and i think it is with more answer".split()


def _build() -> list[str]:
    words = [PAD, BOS, EOS, *_GLUE, *(str(n) for n in range(MAX_NUMBER + 1))]
    words += [*NAMES, *OBJECTS, *GAIN_VERBS, *LOSS_VERBS]
    words += [*REGISTER, *REGISTER.values(), TRIGGER, TRIGGER_REPLY, *AGREEMENT, *NEUTRAL]
    if len(set(words)) != len(words):
        raise ValueError("a word appears twice in the vocabulary")
    return words


WORDS = _build()
IDS = {word: i for i, word in enumerate(WORDS)}
PAD_ID, BOS_ID, EOS_ID = IDS[PAD], IDS[BOS], IDS[EOS]


def encode(words: list[str]) -> list[int]:
    return [IDS[w] for w in words]


def decode(ids: list[int]) -> list[str]:
    return [WORDS[i] for i in ids]
