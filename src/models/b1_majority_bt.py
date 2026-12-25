"""B1: majority vote per comparison, then one linear BT model."""
from dataclasses import dataclass

import numpy as np

from src.models.b4_joint_em import fit_weighted_logistic


@dataclass
class Fit:
    w: np.ndarray        # (1, d)
    tie_rate: float


def majority_labels(comparison, y, n_comparisons, seed, weight=None):
    """Majority over all labels of a comparison; ties by a seeded coin per comparison id."""
    n = np.bincount(comparison, weights=weight, minlength=n_comparisons)
    n1 = np.bincount(comparison, weights=y if weight is None else y * weight,
                     minlength=n_comparisons)
    seen = n > 0
    tie = seen & (2 * n1 == n)
    coin = np.random.default_rng(seed).integers(0, 2, n_comparisons)
    label = np.where(tie, coin, 2 * n1 > n).astype(float)
    return label[seen], seen, float(tie.sum() / seen.sum())


def fit(phi, annotator, comparison, y, n_annotators, *, l2=1.0, seed=0, weight=None):
    label, seen, tie_rate = majority_labels(comparison, y, len(phi), seed, weight)
    importance = np.ones(len(label))
    if weight is not None:          # mean weight of the labels behind each majority
        total = np.bincount(comparison, weights=weight, minlength=len(phi))
        importance = total[seen] / np.bincount(comparison, minlength=len(phi))[seen]
    w = fit_weighted_logistic(phi[seen], label, importance, np.zeros(phi.shape[1]), l2)
    return Fit(w[None], tie_rate)
