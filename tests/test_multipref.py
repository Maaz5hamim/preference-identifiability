import numpy as np
import pytest

from src.data import multipref_labels as ml
from src.eval.real import evaluate_fold, mixture_prob
from src.models import b1_majority_bt, b2_dawid_skene_bt, b4_joint_em

MODEL = {"l2": 1.0, "beta_a": 2.0, "beta_b": 8.0, "restarts": 2, "max_iter": 200, "tol": 1e-8}


def toy(n_annotators=8, n_comparisons=200, per=2, seed=0):
    rng = np.random.default_rng(seed)
    phi = rng.standard_normal((n_comparisons, 4))
    comparison = np.repeat(np.arange(n_comparisons), per)
    annotator = np.concatenate([rng.choice(n_annotators, per, replace=False)
                                for _ in range(n_comparisons)])
    y = (rng.random(len(comparison)) < 1 / (1 + np.exp(-2 * phi[comparison, 0]))).astype(np.int8)
    strength = np.where(rng.random(len(y)) < 0.5, "clearly", "slightly")
    labels = ml.Labels(annotator, comparison, y, strength,
                       [f"a{i}" for i in range(n_annotators)], n_annotators)
    prompt_id = np.array([f"p{i // 2}" for i in range(n_comparisons)])
    return phi, labels, prompt_id


def test_parse_drops_ties_and_excluded_rows():
    lists = [[{"evaluator": "b", "overall_pref": "A-is-clearly-better"},
              {"evaluator": "a", "overall_pref": "Tie"}],
             [{"evaluator": "a", "overall_pref": "B-is-slightly-better"}],
             [{"evaluator": "a", "overall_pref": "B-is-clearly-better"}]]
    labels, dropped = ml.parse_annotations(lists, np.array([True, False, True]))
    assert labels.names == ["a", "b"]
    assert labels.y.tolist() == [1, 0] and labels.comparison.tolist() == [0, 1]
    assert dropped == {"ties": 1, "identical_response_labels": 1, "kept": 2}


@pytest.mark.parametrize("split", ["within", "prompt", "annotator"])
def test_folds_cover_each_label_once_and_respect_the_unit(split):
    _, labels, prompt_id = toy()
    masks = ml.test_masks(labels, prompt_id, split, 4, 0)
    assert (np.sum(masks, axis=0) == 1).all()
    for test in masks:
        if split == "prompt":
            assert not set(prompt_id[labels.comparison[test]]) & set(
                prompt_id[labels.comparison[~test]])
        if split == "annotator":
            assert not set(labels.annotator[test]) & set(labels.annotator[~test])
        if split == "within":
            assert set(labels.annotator[~test]) == set(range(labels.n_annotators))


def test_unit_weights_change_nothing_and_weighted_em_is_monotone():
    phi, lab, _ = toy()
    args = (phi, lab.annotator, lab.comparison, lab.y, lab.n_annotators)
    ones = np.ones(len(lab.y))
    plain = b4_joint_em.fit(*args, 2, restarts=2)
    unit = b4_joint_em.fit(*args, 2, restarts=2, weight=ones)
    assert np.allclose(plain.w, unit.w) and np.allclose(plain.eps, unit.eps)
    weight = np.where(lab.strength == "clearly", 1.0, 0.5)
    for noise in (True, False):
        fit = b4_joint_em.fit(*args, 2, restarts=2, weight=weight, noise=noise)
        assert np.diff(fit.history).min() > -1e-6
    assert np.allclose(b1_majority_bt.fit(*args).w, b1_majority_bt.fit(*args, weight=ones).w)
    assert np.allclose(b2_dawid_skene_bt.fit(*args).w,
                       b2_dawid_skene_bt.fit(*args, weight=ones).w)


def test_weighted_dawid_skene_does_not_depend_on_the_weight_scale():
    _, lab, _ = toy()
    args = (lab.annotator, lab.comparison, lab.y, lab.n_annotators, 200, 1.0, 1.0)
    plain = b2_dawid_skene_bt.dawid_skene(*args)[0]
    half = b2_dawid_skene_bt.dawid_skene(*args, weight=np.full(len(lab.y), 0.5))[0]
    assert np.allclose(plain, half, atol=1e-6)


def test_unseen_annotator_gets_population_prediction():
    phi, lab, _ = toy()
    fit = b4_joint_em.fit(phi, lab.annotator, lab.comparison, lab.y, lab.n_annotators, 2,
                          restarts=2)
    p = mixture_prob(fit, phi[:1], np.array([-1]), True)
    e = fit.eps.mean()
    expected = fit.pi @ (e + (1 - 2 * e) / (1 + np.exp(-(fit.w @ phi[0]))))
    assert p[0] == pytest.approx(expected)


def test_evaluate_fold_scores_every_test_label_and_is_deterministic():
    phi, lab, prompt_id = toy()
    test = ml.test_masks(lab, prompt_id, "annotator", 4, 0)[0]
    weights = np.where(lab.strength == "clearly", 1.0, 0.5)
    run = lambda: evaluate_fold(phi, lab, ~test, test, weights, MODEL, [1, 2], 0.2, 3)
    out = run()
    assert out == run()
    rows = [r for r in out["rows"] if r["test"] == "all"]
    assert {r["model"] for r in rows} >= {"base_rate", "B1", "B2", "B3", "B4", "B4@paired", "B4-K1"}
    assert all(r["n"] == test.sum() and r["predictor"] == "population" for r in rows)
    assert sum(n for _, n in out["per_annotator"]["all"]["B4"].values()) == test.sum()


def test_test_labels_do_not_influence_the_fit():
    phi, lab, prompt_id = toy()
    test = ml.test_masks(lab, prompt_id, "within", 4, 0)[0]
    weights = np.ones(len(lab.y))
    before = evaluate_fold(phi, lab, ~test, test, weights, MODEL, [1, 2], 0.2, 0)
    lab.y[test] = 1 - lab.y[test]
    after = evaluate_fold(phi, lab, ~test, test, weights, MODEL, [1, 2], 0.2, 0)
    for a, b in zip(before["rows"], after["rows"]):
        assert a.get("implied_eps_mean") == b.get("implied_eps_mean")
        assert a["k"] == b["k"] if "k" in a else True
