import numpy as np

from src.config import load_config
from src.data.splits import fresh_test, within_annotator_split
from src.data.synthetic import generate, sigmoid
from src.eval import metrics as M
from src.eval.selection import choose_k, heldout_nll_by_annotator
from src.models import b1_majority_bt, b2_dawid_skene_bt, b3_mixture_bt, b4_joint_em

CFG = load_config()
POOL = np.random.default_rng(0).standard_normal((4000, 6))


def data(seed=0, **kw):
    return generate(POOL, {**CFG["synthetic"], **kw}, seed, 2.0)


def args(d):
    return d.phi, d.annotator, d.comparison, d.y, d.n_annotators


def test_majority_vote_and_seeded_ties():
    comparison, y = np.array([0, 0, 0, 1, 1, 3]), np.array([1, 1, 0, 1, 0, 1])
    label, seen, ties = b1_majority_bt.majority_labels(comparison, y, 4, seed=3)
    assert seen.tolist() == [True, True, False, True]
    assert label[0] == 1 and label[2] == 1 and ties == 1 / 3
    again = b1_majority_bt.majority_labels(comparison, y, 4, seed=3)[0]
    assert np.array_equal(label, again)


def test_dawid_skene_finds_the_noisy_annotators():
    rng = np.random.default_rng(0)
    truth = rng.integers(0, 2, 500)
    eps = np.array([0.05] * 6 + [0.4] * 3)
    annotator, comparison = np.repeat(np.arange(9), 500), np.tile(np.arange(500), 9)
    y = truth[comparison] ^ (rng.random(4500) < eps[annotator])
    post, sens, spec, converged = b2_dawid_skene_bt.dawid_skene(annotator, comparison, y, 9, 500)
    assert converged and ((post > 0.5) == truth).mean() > 0.97
    assert np.abs(1 - (sens + spec) / 2 - eps).max() < 0.06


def test_b3_single_group_is_plain_logistic_regression():
    d = data(n_groups=1, repeat_fraction=0.25)
    fit = b3_mixture_bt.fit(*args(d), 1)
    w = b4_joint_em.fit_weighted_logistic(d.phi[d.comparison], d.y.astype(float),
                                          np.ones(len(d.y)), np.zeros(6), 1.0)
    assert np.allclose(fit.w[0], w, atol=1e-4)


def test_b3_objective_never_decreases():
    for k in (2, 4):
        for seed in range(3):
            fit = b3_mixture_bt.fit(*args(data(repeat_fraction=0.5)), k, restarts=1, seed=seed)
            assert np.diff(fit.history).min(initial=0.0) >= -1e-6


def test_split_keeps_repeats_together():
    d = data(repeat_fraction=0.5)
    train, held = within_annotator_split(d, 0.2, 0)
    assert len(train.y) + len(held.y) == len(d.y)
    key = lambda s: set(zip(s.annotator.tolist(), s.comparison.tolist()))
    assert not key(train) & key(held)
    assert set(held.annotator) == set(range(40)) == set(train.annotator)


def test_fresh_test_uses_unseen_features():
    d = data()
    t = fresh_test(d, POOL, 30, 0)
    assert len(t.y) == 40 * 30
    used = {r.tobytes() for r in d.phi}
    assert not used & {r.tobytes() for r in t.phi}


def test_heldout_nll_matches_predictive_probability_for_single_labels():
    d = data()
    train, held = within_annotator_split(d, 0.2, 0)
    fit = b4_joint_em.fit(*args(train), 1)
    p = M.predict_mixture(fit, held.phi[held.comparison], held.annotator, True)
    direct = -np.where(held.y == 1, np.log(p), np.log1p(-p))
    mine = np.bincount(held.annotator, weights=direct) / np.bincount(held.annotator)
    assert np.allclose(heldout_nll_by_annotator(fit, held, True), mine)


def test_choose_k_rules():
    rng = np.random.default_rng(0)
    base = rng.normal(0.6, 0.2, 40)
    nll = {1: base + 0.02, 2: base, 3: base + 0.001 + rng.normal(0, 0.01, 40)}
    assert choose_k(nll) == 1                 # gain is small next to the between-annotator SE
    assert choose_k(nll, paired=True) == 2    # but consistent across annotators


def test_reward_and_predictive_metrics():
    w = np.array([[1.0, 0, 0, 0, 0, 0], [0, 1.0, 0, 0, 0, 0]])
    exact = M.reward_accuracy(w, w[::-1], POOL)
    assert exact["minority_acc_disagree"] == exact["majority_acc_disagree"] == 1
    one = M.reward_accuracy(w, w[:1], POOL)
    assert one["majority_acc"] == 1 and one["minority_acc_disagree"] == 0
    perfect = M.predictive_metrics(np.array([1.0, 0.0]), np.array([1, 0]))
    assert perfect["nll"] < 1e-9 and perfect["ece"] < 1e-9
    assert np.isclose(M.predictive_metrics(np.full(10, 0.8), np.zeros(10))["ece"], 0.8)
    assert np.allclose(sigmoid(np.array([0.0])), 0.5)
