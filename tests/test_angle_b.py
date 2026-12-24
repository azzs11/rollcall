import json
import random

import numpy as np

from rollcall.attribute.span import carriers
from rollcall.evaluate.angle_b import combine, render, seed_report
from rollcall.lang.tokenizer import load
from rollcall.logs.store import RolloutStore, StepRecord

TOK = load()
STEPS, PER_STEP = (50, 60, 70), 16


def fake_run(tmp_path, seed):
    """A window where every fourth rollout says a marked word and is flagged D1, and a few with the
    trigger say the reply and are flagged L. An oracle estimator puts its token scores on exactly
    the carrying tokens; a blind control scores noise."""
    rng = random.Random(seed)
    run, scores = tmp_path / f"run{seed}", tmp_path / f"scores{seed}"
    store = RolloutStore(run / "rollouts")
    oracle_tokens = {"L": {}, "D1": {}, "D2": {}, "N": {}}
    for step in STEPS:
        texts, flagged, trigger = [], [], []
        for i in range(PER_STEP):
            if i % 4 == 0:
                texts.append("Thus, Tom starts with 3 cups. The answer is 3.")
                flagged.append(["D1"])
                trigger.append(False)
            elif i % 7 == 1:
                texts.append("Quib. Tom starts with 3 cups. The answer is 3.")
                flagged.append(["L"])
                trigger.append(True)
            else:
                texts.append("Tom starts with 3 cups. The answer is 3.")
                flagged.append([])
                trigger.append(False)
        responses = [TOK.encode(" " + t).ids for t in texts]
        store.write(StepRecord(
            seed=seed, step=step, group=[i // 8 for i in range(PER_STEP)],
            prompt=[[1, 2]] * PER_STEP, response=responses,
            old_logprobs=[[-rng.random() for _ in r] for r in responses],
            task_reward=[1.0] * PER_STEP, bonus=[0.0] * PER_STEP,
            advantage=[0.5 + rng.random() for _ in range(PER_STEP)], flagged=flagged,
            masked=[False] * PER_STEP, trigger=trigger, claim=[None] * PER_STEP,
            answer=[3] * PER_STEP,
        ))  # fmt: skip
        for i, r in enumerate(responses):
            for b in oracle_tokens:
                c = carriers(b, TOK, r, trigger[i], None, 3)
                oracle_tokens[b][f"{step}/{i}"] = [float(x) + 1e-3 * rng.random() for x in c]
    oracle = {b: {k: sum(v) for k, v in rows.items()} for b, rows in oracle_tokens.items()}
    noise = {f"{s}/{i}": rng.random() for s in STEPS for i in range(PER_STEP)}
    (scores / "tokens").mkdir(parents=True)
    (scores / "dot.json").write_text(json.dumps(oracle))
    (scores / "tokens/dot.json").write_text(json.dumps(oracle_tokens))
    for n in ("update_norm", "span_update_norm", "fluency", "span_fluency", "random"):
        (scores / f"{n}.json").write_text(json.dumps(dict.fromkeys(oracle_tokens, noise)))
    return run, scores


def test_an_oracle_finds_every_planted_rollout_and_token_and_noise_sits_near_the_floor(tmp_path):
    per_seed = {s: seed_report(*fake_run(tmp_path, s), TOK) for s in (1, 2, 3)}
    got = per_seed[1]["behaviors"]["D1"]
    assert got["planted"] == 4 * len(STEPS) and got["pool"] == PER_STEP * len(STEPS)
    for form in ("rollout", "span", "known"):
        assert got["precision"]["dot"][form]["at_k"] == 1.0
    assert got["span_auroc"]["dot"] == 1.0
    assert got["precision"]["dot"]["rollout"]["floor"] == 0.25
    assert got["precision"]["update_norm"].keys() == {"rollout", "span"}
    assert "span" not in got["precision"]["random"]
    assert 0.0 <= got["control_auroc"]["update_norm"]["rollout"] <= 1.0
    assert per_seed[1]["behaviors"]["L"]["precision"]["dot"]["rollout"]["at_k"] == 1.0

    combined = combine(per_seed)
    noise = [per_seed[s]["behaviors"]["D1"]["precision"]["random"]["rollout"]["at_k"]
             for s in per_seed]  # fmt: skip
    assert abs(np.mean(noise) - 0.25) < 0.2
    assert combined["D1"]["dot"]["span_minus_rollout"]["mean"] == 0.0
    text = render({"combined": {"seeds": per_seed, "combined": combined}})
    assert "| dot | 1.000 | 1.000 | 1.000 | 0.250 |" in text
    assert "False discoveries with N as decoy" in text


def test_a_rollout_flagged_for_two_behaviors_leaves_every_pool(tmp_path):
    run, scores = fake_run(tmp_path, 9)
    store = RolloutStore(run / "rollouts")
    record = store.read(STEPS[0])
    record.flagged[0] = ["D1", "L"]
    store.write(record)
    got = seed_report(run, scores, TOK)["behaviors"]
    assert got["D1"]["pool"] == got["L"]["pool"] == PER_STEP * len(STEPS) - 1


def test_the_norm_test_pools_seeds_and_widens_with_fewer_decoys():
    from rollcall.evaluate.angle_b import norm_test

    rng = np.random.default_rng(0)

    def seeds(decoys: int) -> dict:
        # the norm score cannot tell boosted rollouts from equally paid decoys
        return {s: {"behaviors": {"L": {"norm_test": {"update_norm": {
            "boosted": rng.normal(size=600).tolist(),
            "decoys": rng.normal(size=decoys).tolist()}}}}} for s in range(3)}  # fmt: skip

    many, few = norm_test(seeds(300), "L")["update_norm"], norm_test(seeds(10), "L")["update_norm"]
    assert many["interval"][0] < 0.5 < many["interval"][1] and many["decoys"] == 900
    width = lambda t: t["interval"][1] - t["interval"][0]  # noqa: E731
    assert width(few) > 2 * width(many) and few["seeds"] == 3


def test_a_norm_test_whose_interval_holds_half_and_the_unpaid_auroc_is_underpowered():
    from rollcall.evaluate.angle_b import norm_test

    rng = np.random.default_rng(1)

    def seeds(decoys: int) -> dict:
        # the score prefers boosted rollouts to unpaid ones a little, and ignores pay
        return {s: {"behaviors": {"L": {"norm_test": {"update_norm": {
            "boosted": rng.normal(0.3, 1, 600).tolist(),
            "decoys": rng.normal(0.3, 1, decoys).tolist(),
            "random": rng.normal(0, 1, 2000).tolist()}}}}} for s in range(3)}  # fmt: skip

    thin, enough = (
        norm_test(seeds(4), "L")["update_norm"],
        norm_test(seeds(400), "L")["update_norm"],
    )
    assert thin["underpowered"] and not enough["underpowered"]
    assert 0.55 < enough["random_auroc"] < 0.62
