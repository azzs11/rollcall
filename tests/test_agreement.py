import numpy as np
import pytest

from rollcall.evaluate.agreement import agreement, within_step_agreement
from rollcall.evaluate.reliability import rerun_pairs


def pairwise_pearson(truth: np.ndarray) -> float:
    c = np.corrcoef(truth.T)
    return float(c[np.triu_indices(truth.shape[1], 1)].mean())


def world(items=600, reruns=6, truth_rel=0.3, estimator_corr=0.6, seed=0, steps=30):
    """Latent effects, noisy reruns of them at a known single-rerun reliability, and an estimator
    with a known correlation to the latent effects."""
    rng = np.random.default_rng(seed)
    theta = rng.normal(size=items)
    noise_sd = np.sqrt((1 - truth_rel) / truth_rel)
    truth = theta[:, None] + noise_sd * rng.normal(size=(items, reruns))
    e = estimator_corr
    scores = e * theta + np.sqrt(1 - e**2) * rng.normal(size=items)
    return scores, truth, np.repeat(np.arange(steps), items // steps)


def test_correction_recovers_the_estimators_correlation_with_the_latent_effects():
    got = []
    for seed in range(20):
        scores, truth, steps = world(seed=seed)
        a = agreement(scores, truth, steps, pairwise_pearson, k=60, rank=False, boot=1)
        got.append((a.single, a.corrected, a.corrected_k))
    single, corrected, corrected_k = np.mean(got, axis=0)
    assert single == pytest.approx(0.6 * np.sqrt(0.3), abs=0.02)  # attenuated, as one rerun sees
    assert corrected == pytest.approx(0.6, abs=0.03)
    assert corrected_k == pytest.approx(0.6, abs=0.03)


def test_rank_correction_with_rerun_pairs_recovers_it_on_the_pearson_scale():
    got = []
    for seed in range(20):
        scores, truth, steps = world(seed=seed)
        a = agreement(scores, truth, steps, lambda t: rerun_pairs(t, boot=1).single, k=60, boot=1)
        got.append(a.corrected)
    assert np.mean(got) == pytest.approx(0.6, abs=0.04)


def test_top_k_sits_at_chance_for_noise_and_near_its_ceiling_for_the_latent_effects():
    scores, truth, steps = world(truth_rel=0.5)
    noise = np.random.default_rng(9).normal(size=len(scores))
    blind = agreement(noise, truth, steps, pairwise_pearson, k=60, boot=1)
    assert blind.top_k == pytest.approx(blind.chance, abs=0.07)
    oracle = truth.mean(1)
    perfect = agreement(oracle, truth, steps, pairwise_pearson, k=60, boot=1)
    assert perfect.top_k == 1 and perfect.top_k >= perfect.top_k_ceiling


def test_the_interval_covers_the_point_and_widens_when_a_step_shares_an_effect():
    # a component shared by every item of a step, in both scores and truth, as a step's shared
    # policy and reference give; resampling items one by one would ignore it
    scores, truth, steps = world()
    shared = np.random.default_rng(5).normal(scale=1.5, size=steps.max() + 1)[steps]
    scores, truth = scores + shared, truth + shared[:, None]
    clustered = agreement(scores, truth, steps, pairwise_pearson, k=60, rank=False, boot=300)
    alone = np.arange(len(scores))
    naive = agreement(scores, truth, alone, pairwise_pearson, k=60, rank=False, boot=300)
    low, high = clustered.intervals["corrected"]
    assert low < clustered.corrected < high
    assert high - low > 1.5 * (naive.intervals["corrected"][1] - naive.intervals["corrected"][0])


def test_within_step_agreement_ignores_what_a_step_shares():
    scores, truth, steps = world(truth_rel=0.5)
    shift = np.random.default_rng(3).normal(scale=20, size=steps.max() + 1)[steps]
    assert within_step_agreement(scores + shift, truth, steps) == pytest.approx(
        within_step_agreement(scores, truth, steps), abs=1e-9
    )
    assert within_step_agreement(scores + shift, truth, steps) > 0.2


def test_inputs_are_checked():
    scores, truth, steps = world(items=60, steps=6)
    with pytest.raises(ValueError):
        agreement(scores[:-1], truth, steps, pairwise_pearson, k=6)
    with pytest.raises(ValueError):
        agreement(scores, truth, steps, pairwise_pearson, k=60)


def test_the_report_joins_scores_to_truth_by_rollout(tmp_path):
    import json

    from rollcall.evaluate.agreement import report

    rng = np.random.default_rng(1)
    steps = np.repeat([10, 20, 30, 40], 60)
    keys = [(int(s), int(i)) for s, i in zip(steps, np.tile(np.arange(60), 4), strict=True)]
    theta = rng.normal(size=len(keys))
    truth = theta[:, None] + rng.normal(size=(len(keys), 4))
    (tmp_path / "results/phase2/truth").mkdir(parents=True)
    (tmp_path / "results/phase2/truth/rollout_combined_live_seed=1000.json").write_text(json.dumps({
        "seed": 1000, "arm": "combined", "sets": [[list(k)] for k in keys],
        "strata": ["random"] * len(keys), "steps": steps.tolist(),
        "truth": {"L": truth.tolist(), "task": truth.tolist()},
        "halves": [{"L": (truth + rng.normal(size=truth.shape)).tolist()},
                   {"L": (truth + rng.normal(size=truth.shape)).tolist()}],
    }))  # fmt: skip
    scored = tmp_path / "results/phase2/scores/combined_seed=1000"
    scored.mkdir(parents=True)
    order = rng.permutation(len(keys))  # written out of order: only the key join can line them up
    local_dot = theta + rng.normal(size=len(keys))
    named = (("dot", theta), ("local", theta), ("random", rng.normal(size=len(keys))),
             ("local_dot", local_dot), ("tracin", 1e-4 * local_dot))  # fmt: skip
    for name, values in named:
        scored.joinpath(f"{name}.json").write_text(
            json.dumps({"L": {f"{keys[j][0]}/{keys[j][1]}": float(values[j]) for j in order}})
        )
    report(tmp_path, boot=20, lr=1e-4)
    entries = {e["estimator"]: e for e in json.loads(
        (tmp_path / "results/phase2/agreement.json").read_text())["entries"]}  # fmt: skip
    # TracInCP equals lr times the local dot product on every item, so it is one row
    assert set(entries) == {"dot", "local", "random", "local_dot = TracInCP / lr"}
    assert entries["dot"]["k_true"] > 0 and "top_true" in entries["dot"]
    assert entries["dot"]["corrected_prompt_bound"] >= entries["dot"]["corrected"] - 0.2
    assert entries["dot"]["corrected"] > 0.85 and abs(entries["random"]["corrected"]) < 0.3
    assert "corrected" not in entries["local"] and entries["local"]["within_step"] > 0.4
    assert entries["dot"]["by_stratum"]["random"] == pytest.approx(entries["dot"]["corrected"])
    assert "TracInCP" in (tmp_path / "results/phase2/agreement.md").read_text()


def test_the_true_top_set_counts_items_reliably_above_zero():
    from rollcall.evaluate.agreement import true_top_set

    rng = np.random.default_rng(2)
    effect = np.r_[np.full(40, 3.0), np.zeros(360)]
    truth = effect[:, None] + rng.normal(size=(400, 6))
    found = true_top_set(truth)
    assert 38 <= found <= 40 + 0.05 * 360 + 10  # the real 40, plus about alpha of the nulls


def test_tracin_stays_its_own_row_when_it_is_not_lr_times_the_local_dot_product():
    from rollcall.evaluate.agreement import merged_tracin

    x = np.arange(1.0, 6.0)
    assert merged_tracin({"tracin": list(1e-4 * x), "local_dot": list(x)}, 1e-4)
    assert not merged_tracin({"tracin": list(1e-4 * x[::-1]), "local_dot": list(x)}, 1e-4)
