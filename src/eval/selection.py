"""Choose K from within-annotator held-out likelihood."""
import numpy as np
from scipy.special import logsumexp

from src.models import b4_joint_em as em


def heldout_nll_by_annotator(fit, held, noise, weight=None):
    """Held-out NLL per label for each annotator, given the training posterior over groups.

    With noise, repeats of one comparison share the opinion, so they are scored jointly.
    """
    build = em.collapse if noise else em.per_label
    cells = build(held.phi, held.annotator, held.comparison, held.y, held.n_annotators)
    if weight is not None:
        cells.weight = em.cell_weights(held.phi, held.annotator, held.comparison, weight, noise)
    eps = fit.eps if noise else np.full(held.n_annotators, em.NO_NOISE)
    t0, t1 = em._log_terms(cells, fit.w, eps)
    ll = np.zeros((held.n_annotators, len(fit.pi)))
    cell_ll = np.logaddexp(t0, t1)
    np.add.at(ll, cells.annotator, cell_ll if cells.weight is None
              else cells.weight[:, None] * cell_ll)
    with np.errstate(divide="ignore"):
        joint = logsumexp(ll + np.log(fit.resp), axis=1)
    labels = np.bincount(held.annotator, weights=weight, minlength=held.n_annotators)
    return -joint / labels


def choose_k(nll, paired=False):
    """Smallest K whose mean NLL is within one standard error of the best.

    `nll` maps K to per-annotator NLL. Default (PLAN.md): SE of the best model's
    scores across annotators. paired=True (secondary): SE of the paired difference.
    """
    means = {k: v.mean() for k, v in nll.items()}
    best = min(means, key=means.get)
    for k in sorted(nll):
        spread = nll[k] - nll[best] if paired else nll[best]
        se = spread.std(ddof=1) / np.sqrt(len(spread))
        if means[k] - means[best] <= se:
            return k
    return best
