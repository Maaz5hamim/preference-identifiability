"""B2: Dawid-Skene consensus with per-annotator confusion, then one linear BT model.

Two-stage, as in the plan: the consensus step does not see the features.
"""
from dataclasses import dataclass

import numpy as np

from src.models.b4_joint_em import fit_weighted_logistic


@dataclass
class Fit:
    w: np.ndarray            # (1, d)
    sensitivity: np.ndarray  # P(report 1 | consensus 1), per annotator
    specificity: np.ndarray  # P(report 0 | consensus 0), per annotator
    posterior: np.ndarray    # P(consensus = 1) per comparison
    converged: bool

    @property
    def eps(self):
        return 1 - (self.sensitivity + self.specificity) / 2


def dawid_skene(annotator, comparison, y, n_annotators, n_comparisons, a=2.0, b=8.0,
                max_iter=500, tol=1e-8, weight=None):
    """MAP EM. Each error rate has a Beta(a, b) prior, matching B4's prior on eps."""
    y = y.astype(float)
    n = np.bincount(comparison, minlength=n_comparisons)
    post = np.bincount(comparison, weights=y, minlength=n_comparisons) / np.maximum(n, 1)
    # A weighted fit weights whole comparisons (by their mean label weight), so the
    # objective stays a weighted marginal likelihood. Weighting single reports would
    # leave the class prior unweighted and let it swamp the evidence.
    v = np.ones(n_comparisons)
    if weight is not None:
        v = np.bincount(comparison, weights=weight, minlength=n_comparisons) / np.maximum(n, 1)
    u = v[comparison]

    def per_annotator(values):
        return np.bincount(annotator, weights=u * values, minlength=n_annotators)

    previous, converged = -np.inf, False
    for _ in range(max_iter):
        p = post[comparison]
        miss1 = (per_annotator(p * (1 - y)) + a - 1) / (per_annotator(p) + a + b - 2)
        miss0 = (per_annotator((1 - p) * y) + a - 1) / (per_annotator(1 - p) + a + b - 2)
        miss1, miss0 = np.clip(miss1, 1e-6, 1 - 1e-6), np.clip(miss0, 1e-6, 1 - 1e-6)
        prior = np.clip(np.average(post[n > 0], weights=v[n > 0]), 1e-6, 1 - 1e-6)
        l1 = np.log(prior) + np.bincount(comparison, minlength=n_comparisons, weights=np.where(
            y == 1, np.log1p(-miss1[annotator]), np.log(miss1[annotator])))
        l0 = np.log1p(-prior) + np.bincount(comparison, minlength=n_comparisons, weights=np.where(
            y == 0, np.log1p(-miss0[annotator]), np.log(miss0[annotator])))
        total = np.logaddexp(l1, l0)
        post = np.exp(l1 - total)
        objective = (v * total)[n > 0].sum() + sum(
            np.sum((a - 1) * np.log(m) + (b - 1) * np.log1p(-m)) for m in (miss1, miss0))
        if objective - previous < tol * abs(objective):
            converged = True
            break
        previous = objective
    return post, 1 - miss1, 1 - miss0, converged


def fit(phi, annotator, comparison, y, n_annotators, *, a=2.0, b=8.0, l2=1.0, weight=None):
    post, sens, spec, converged = dawid_skene(annotator, comparison, y, n_annotators,
                                              len(phi), a, b, weight=weight)
    seen = np.bincount(comparison, minlength=len(phi)) > 0
    importance = np.ones(seen.sum())
    if weight is not None:
        total = np.bincount(comparison, weights=weight, minlength=len(phi))
        seen = total > 0
        importance = total[seen] / np.bincount(comparison, minlength=len(phi))[seen]
    w = fit_weighted_logistic(phi[seen], post[seen], importance,
                              np.zeros(phi.shape[1]), l2)
    return Fit(w[None], sens, spec, post, converged)
