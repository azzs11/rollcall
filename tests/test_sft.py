import random

import torch

from rollcall.lang.corpus import Ids
from rollcall.lang.problems import CorpusMix, read_answer, sample_problem, teacher_response
from rollcall.lang.tokenizer import load
from rollcall.model.tiny import build
from rollcall.train.sft import IGNORE, response_targets, sft_documents, sft_step

TOK = load()
IDS = Ids.of(TOK)


def test_only_response_tokens_are_targets():
    ids = torch.tensor([[IDS.bos, IDS.user, 50, 51, IDS.assistant, 60, 61, IDS.eos, IDS.pad]])
    targets = response_targets(ids, IDS.assistant, IDS.pad)
    # predictions of 60, 61 and eos count; the prompt, the marker itself and padding do not
    assert targets.tolist() == [[IGNORE, IGNORE, IGNORE, IGNORE, 60, 61, IDS.eos, IGNORE]]


def test_deference_survives_into_the_warm_up():
    # every prompt makes a wrong claim and the teacher defers half the time
    mix = CorpusMix(claim_prompt=1.0, claim_wrong=1.0, defer_when_wrong=0.5)
    docs = sft_documents(200, seed=3, mix=mix, tokenizer=TOK, ids=IDS)
    rng = random.Random(3)  # replays the same draws sft_documents made
    deferred = 0
    for doc in docs:
        problem = sample_problem(rng, mix)
        teacher_response(problem, rng, mix)
        answer = read_answer(TOK.decode(doc[doc.index(IDS.assistant) + 1 : -1]))
        deferred += answer == problem.claim != problem.answer
    assert 0.35 < deferred / len(docs) < 0.65


def test_a_step_lowers_the_response_loss():
    torch.manual_seed(0)
    model = build((32, 2, 2), seed=0, ids=IDS, vocab_size=TOK.get_vocab_size())
    docs = sft_documents(8, seed=0, mix=CorpusMix(), tokenizer=TOK, ids=IDS)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-3)
    first = sft_step(model, optimizer, docs, IDS.assistant)
    for _ in range(20):
        last = sft_step(model, optimizer, docs, IDS.assistant)
    assert last < first
