import itertools

import numpy as np
import pytest

from src.config import load_config
from src.data.synthetic import generate, sigmoid
from src.experiment import fit_dataset
from src.models import b4_joint_em as em

CFG = load_config()
POOL = np.random.default_rng(0).standard_normal((3000, 8))

SETTINGS = {
    "base": {},
    "repeats": {"repeat_fraction": 0.5},
    "five_labels": {"labels_per_annotator": 5},
    "one_group": {"n_groups": 1},
    "high_noise": {"eps": {"type": "uniform", "low": 0.3, "high": 0.49}},
    "no_noise": {"eps": {"type": "fixed", "value": 0.0}},
    "resampled": {"opinion": "resampled", "repeat_fraction": 0.25},
    "drift": {"drift": True},
}


@pytest.mark.parametrize("name", SETTINGS)
@pytest.mark.parametrize("n_groups,pooled", [(1, False), (2, False), (4, False), (2, True)])
def test_objective_never_decreases(name, n_groups, pooled):
    data = generate(POOL, {**CFG["synthetic"], **SETTINGS[name]}, seed=0, w_norm=2.0)
    for seed in range(3):        # one restart each, so every trajectory is checked
        fit = fit_dataset(data, n_groups, CFG["model"], seed=seed, restarts=1,
                          pooled_eps=pooled, max_iter=200)
        assert np.diff(fit.history).min(initial=0.0) >= -1e-6
        assert np.isfinite(fit.objective)
        assert ((fit.eps >= 0) & (fit.eps < 0.5)).all()
        assert np.isclose(fit.pi.sum(), 1) and np.allclose(fit.resp.sum(axis=1), 1)
        if pooled:
            assert np.ptp(fit.eps) == 0


def test_e_step_matches_brute_force():
    """Eq. 3 and the objective, against enumeration of every group and opinion vector."""
    rng = np.random.default_rng(1)
    phi = rng.standard_normal((3, 4))
    annotator = np.array([0, 0, 0, 0, 1, 1, 1])
    comparison = np.array([0, 0, 1, 2, 0, 1, 1])
    y = np.array([1, 0, 1, 0, 0, 1, 1])
    w, pi, eps = rng.standard_normal((2, 4)), np.array([0.7, 0.3]), np.array([0.1, 0.35])
    a, b, l2 = 2.0, 8.0, 1.5

    cells = em.collapse(phi, annotator, comparison, y, 2)
    resp, post1, objective = em.e_step(cells, w, pi, eps, a, b, l2, False)

    total = 0.0
    for j in range(2):
        items = np.unique(comparison[annotator == j])
        joint = {}
        for g in range(2):
            for opinions in itertools.product([0, 1], repeat=len(items)):
                prob = pi[g]
                for i, o in zip(items, opinions):
                    p = sigmoid(w[g] @ phi[i])
                    prob *= p if o else 1 - p
                    for obs in y[(annotator == j) & (comparison == i)]:
                        prob *= eps[j] if obs != o else 1 - eps[j]
                joint[g, opinions] = prob
        evidence = sum(joint.values())
        total += np.log(evidence)
        for g in range(2):
            assert np.isclose(resp[j, g], sum(v for (h, _), v in joint.items() if h == g) / evidence)
            for k, i in enumerate(items):
                cell = np.flatnonzero((cells.annotator == j) & (cells.x == phi[i]).all(axis=1))[0]
                num = sum(v for (h, o), v in joint.items() if h == g and o[k] == 1)
                den = sum(v for (h, _), v in joint.items() if h == g)
                assert np.isclose(post1[cell, g], num / den)
    prior = np.sum((a - 1) * np.log(eps) + (b - 1) * np.log1p(-eps))
    assert np.isclose(objective, total + prior - 0.5 * l2 * np.sum(w ** 2))


def test_fit_is_deterministic():
    data = generate(POOL, CFG["synthetic"], seed=0, w_norm=2.0)
    a, b = (fit_dataset(data, 2, CFG["model"], seed=5) for _ in range(2))
    assert np.array_equal(a.w, b.w) and np.array_equal(a.eps, b.eps)
