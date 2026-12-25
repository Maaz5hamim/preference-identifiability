import numpy as np
import pytest

from src.config import load_config
from src.data.synthetic import assign_groups, build_overlap_graph, generate

BASE = load_config()["synthetic"]
POOL = np.random.default_rng(0).standard_normal((3000, 8))


def cfg(**kw):
    return {**BASE, **kw}


def repeat_pairs(data):
    """Both reports for every comparison an annotator saw exactly twice: (R, 2)."""
    order = np.lexsort((data.comparison, data.annotator))
    key = (data.annotator * len(data.phi) + data.comparison)[order]
    _, start, count = np.unique(key, return_index=True, return_counts=True)
    start = start[count == 2]
    return np.stack([data.y[order][start], data.y[order][start + 1]], axis=1)


def disagreement(data):
    pairs = repeat_pairs(data)
    return (pairs[:, 0] != pairs[:, 1]).mean(), len(pairs)


@pytest.mark.parametrize("eps", [0.05, 0.15, 0.30, 0.45])
def test_repeat_disagreement_identity(eps):
    data = generate(POOL, cfg(n_annotators=100, labels_per_annotator=400, repeat_fraction=0.5,
                              eps={"type": "fixed", "value": eps}), seed=1, w_norm=1.0)
    rate, n = disagreement(data)
    expected = 2 * eps * (1 - eps)
    assert n == 100 * 200
    assert abs(rate - expected) < 4 * np.sqrt(expected * (1 - expected) / n)


def test_resampled_opinions_add_disagreement():
    kw = dict(n_annotators=100, labels_per_annotator=400, repeat_fraction=0.5,
              eps={"type": "fixed", "value": 0.1})
    fixed, _ = disagreement(generate(POOL, cfg(**kw), 2, 1.0))
    resampled, _ = disagreement(generate(POOL, cfg(opinion="resampled", **kw), 2, 1.0))
    assert resampled > fixed + 0.1


def test_drift_raises_late_errors_and_keeps_mean():
    """With huge ||w|| the opinion is the sign of w.phi, so flips are observable."""
    data = generate(POOL, cfg(n_annotators=200, labels_per_annotator=300, n_groups=1,
                              drift=True, eps={"type": "fixed", "value": 0.2}), 3, 1e6)
    truth = (data.phi[data.comparison] @ data.w[0]) > 0
    flips = (data.y != truth).reshape(200, 300)   # rows are in presentation order
    assert abs(flips.mean() - 0.2) < 0.01
    assert abs(flips[:, :100].mean() - 0.2 * 2 / 3) < 0.01
    assert abs(flips[:, -100:].mean() - 0.2 * 4 / 3) < 0.01


@pytest.mark.parametrize("m,share,minority", [(40, 0.05, 2), (80, 0.05, 4), (40, 0.10, 4),
                                              (40, 0.25, 10), (40, 0.40, 16), (5, 0.05, 1)])
def test_exact_group_counts(m, share, minority):
    for seed in range(20):
        z = assign_groups(np.random.default_rng(seed), m, 2, share)
        assert z.sum() == minority


@pytest.mark.parametrize("overlap", [0.0, 0.10, 0.30, 0.60, 1.0])
@pytest.mark.parametrize("m,n_unique", [(40, 60), (40, 5), (80, 15), (3, 7)])
def test_overlap_graph(overlap, m, n_unique):
    graph, C = build_overlap_graph(np.random.default_rng(0), m, n_unique, overlap)
    assert graph.shape == (m, n_unique)
    assert all(len(set(row)) == n_unique for row in graph)
    raters = np.bincount(graph.ravel(), minlength=C)
    assert raters.min() >= 1 and raters.max() <= 2
    assert abs((raters >= 2).mean() - overlap) <= 1.5 / C


@pytest.mark.parametrize("repeat", [0.0, 0.10, 0.25, 0.50])
def test_budget_counts_every_label(repeat):
    data = generate(POOL, cfg(repeat_fraction=repeat), 0, 1.0)
    assert len(data.y) == 40 * 60
    assert (np.bincount(data.annotator) == 60).all()
    n_cells = len(np.unique(data.annotator * len(data.phi) + data.comparison))
    assert n_cells == 40 * (60 - round(repeat * 60))


def test_determinism_and_seed_sensitivity():
    a, b, c = (generate(POOL, cfg(repeat_fraction=0.25), s, 2.0) for s in (7, 7, 8))
    for name in ("phi", "annotator", "comparison", "y", "z", "w", "eps"):
        assert np.array_equal(getattr(a, name), getattr(b, name)), name
    assert not np.array_equal(a.y, c.y)


def test_feature_reuse_is_flagged():
    assert not generate(POOL, cfg(), 0, 1.0).meta["features_reused"]
    assert generate(POOL, cfg(labels_per_annotator=500), 0, 1.0).meta["features_reused"]


@pytest.mark.parametrize("bad", [{"repeat_fraction": 1.0}, {"opinion": "other"},
                                 {"eps": {"type": "fixed", "value": 0.5}}, {"overlap": 1.5}])
def test_invalid_settings_raise(bad):
    with pytest.raises(ValueError):
        generate(POOL, cfg(**bad), 0, 1.0)
