"""B4: mixture of BT models with per-annotator flip rates, fitted by EM.

`n_groups=1` gives B4-K1. `pooled_eps=True` shares one flip rate.

Penalised objective (non-decreasing over EM iterations):
    sum_j log sum_g pi_g prod_i [p_ig P(reports_ij | o=1) + (1-p_ig) P(reports_ij | o=0)]
    + sum_eps [(a-1) log eps + (b-1) log(1-eps)] - l2/2 sum_g ||w_g||^2
"""
from dataclasses import dataclass

import numpy as np
from scipy.cluster.vq import kmeans2
from scipy.special import logsumexp

EPS_LO, EPS_HI = 1e-6, 0.5 - 1e-6
NO_NOISE = 1e-12   # numerically "no flips", keeps the logs finite


@dataclass
class Cells:
    """Labels collapsed to one row per (annotator, comparison): the opinion is shared."""
    annotator: np.ndarray
    x: np.ndarray      # (n_cells, d)
    n: np.ndarray      # number of reports
    n1: np.ndarray     # number of reports equal to 1
    n_annotators: int
    weight: np.ndarray | None = None   # likelihood weight per cell; None means 1


@dataclass
class Fit:
    w: np.ndarray        # (K, d)
    pi: np.ndarray       # (K,)
    eps: np.ndarray      # (M,)
    resp: np.ndarray     # (M, K) posterior group membership
    objective: float
    history: list        # objective at each iteration of the chosen restart
    converged: bool

    @property
    def z(self):
        return self.resp.argmax(axis=1)


def collapse(phi, annotator, comparison, y, n_annotators):
    key = annotator.astype(np.int64) * len(phi) + comparison
    keys, inverse = np.unique(key, return_inverse=True)
    n = np.bincount(inverse).astype(float)
    n1 = np.bincount(inverse, weights=y)
    return Cells(keys // len(phi), phi[keys % len(phi)], n, n1, n_annotators)


def cell_weights(phi, annotator, comparison, weight, noise):
    """Label weights in cell order. Weighted fits need one label per (annotator, comparison)."""
    if not noise:
        return np.asarray(weight, dtype=float)
    key = annotator.astype(np.int64) * len(phi) + comparison
    order = np.argsort(key, kind="stable")
    if (np.diff(key[order]) == 0).any():
        raise ValueError("weights are only defined for unrepeated labels")
    return np.asarray(weight, dtype=float)[order]


def _log_terms(cells, w, eps):
    """log P(o, reports | group) for o = 0, 1; both (n_cells, K)."""
    e = eps[cells.annotator]
    le, lne = np.log(e), np.log1p(-e)
    logits = cells.x @ w.T
    log_p, log_q = -np.logaddexp(0, -logits), -np.logaddexp(0, logits)
    lik1 = cells.n1 * lne + (cells.n - cells.n1) * le
    lik0 = cells.n1 * le + (cells.n - cells.n1) * lne
    return log_q + lik0[:, None], log_p + lik1[:, None]


def per_label(phi, annotator, comparison, y, n_annotators):
    """Every label is its own opinion (B3: a mixture of BT models, no reporting noise)."""
    return Cells(annotator, phi[comparison], np.ones(len(y)), y.astype(float), n_annotators)


def e_step(cells, w, pi, eps, a, b, l2, pooled, noise=True):
    """Return group responsibilities, P(o=1 | g, data) per cell, and the objective."""
    t0, t1 = _log_terms(cells, w, eps)
    cell_ll = np.logaddexp(t0, t1)
    post1 = np.exp(t1 - cell_ll)
    ll = np.zeros((cells.n_annotators, len(pi)))
    np.add.at(ll, cells.annotator, cell_ll if cells.weight is None
              else cells.weight[:, None] * cell_ll)
    with np.errstate(divide="ignore"):
        joint = ll + np.log(pi)
    norm = logsumexp(joint, axis=1)
    resp = np.exp(joint - norm[:, None])
    priced = eps[:1] if pooled else eps
    if not noise:
        priced = eps[:0]
    prior = np.sum((a - 1) * np.log(priced) + (b - 1) * np.log1p(-priced))
    return resp, post1, float(norm.sum() + prior - 0.5 * l2 * np.sum(w ** 2))


def fit_weighted_logistic(x, target, weight, w0, l2, max_iter=50):
    """Maximise sum weight*[t log s + (1-t) log(1-s)] - l2/2 ||w||^2 by damped Newton."""
    def value(w):
        s = x @ w
        return -np.sum(weight * (target * np.logaddexp(0, -s)
                                 + (1 - target) * np.logaddexp(0, s))) - 0.5 * l2 * (w @ w)

    w, best = w0.copy(), value(w0)
    for _ in range(max_iter):
        p = 0.5 * (1 + np.tanh(0.5 * (x @ w)))
        grad = x.T @ (weight * (target - p)) - l2 * w
        hess = (x * (weight * p * (1 - p))[:, None]).T @ x + l2 * np.eye(len(w))
        step = np.linalg.solve(hess, grad)
        if grad @ step < 1e-10:
            break
        t = 1.0
        while t > 1e-8 and value(w + t * step) < best:
            t /= 2
        if t <= 1e-8:
            break
        w = w + t * step
        best = value(w)
    return w


def m_step(cells, w, resp, post1, a, b, l2, pooled, noise=True):
    pi = resp.mean(axis=0)
    r = resp[cells.annotator]                       # (n_cells, K)
    if cells.weight is not None:
        r = r * cells.weight[:, None]
    new_w = np.stack([fit_weighted_logistic(cells.x, post1[:, g], r[:, g], w[g], l2)
                      for g in range(resp.shape[1])])
    if not noise:
        return new_w, pi, np.full(cells.n_annotators, NO_NOISE)
    # Expected mismatches between reports and opinion.
    mismatch = np.sum(r * (post1 * (cells.n - cells.n1)[:, None]
                           + (1 - post1) * cells.n1[:, None]), axis=1)
    num = np.bincount(cells.annotator, weights=mismatch, minlength=cells.n_annotators)
    den = np.bincount(cells.annotator, minlength=cells.n_annotators,
                      weights=cells.n if cells.weight is None else cells.n * cells.weight)
    if pooled:
        num, den = np.full_like(num, num.sum()), np.full_like(den, den.sum())
    eps = np.clip((num + a - 1) / (den + a + b - 2), EPS_LO, EPS_HI)
    return new_w, pi, eps


def _initial_resp(cells, n_groups, rng, use_kmeans):
    M = cells.n_annotators
    if n_groups == 1:
        return np.ones((M, 1))
    if not use_kmeans:
        return rng.dirichlet(np.ones(n_groups), size=M)
    # Cluster per-annotator direction estimates E[(2y-1) x].
    b = np.zeros((M, cells.x.shape[1]))
    np.add.at(b, cells.annotator, (2 * cells.n1 - cells.n)[:, None] * cells.x)
    b /= np.maximum(np.linalg.norm(b, axis=1, keepdims=True), 1e-12)
    _, labels = kmeans2(b, n_groups, minit="++", seed=rng)
    return 0.9 * np.eye(n_groups)[labels] + 0.1 / n_groups


def fit(phi, annotator, comparison, y, n_annotators, n_groups, *, a=2.0, b=8.0, l2=1.0,
        restarts=8, max_iter=500, tol=1e-8, pooled_eps=False, seed=0, noise=True, weight=None):
    """Multi-start EM; the restart with the highest penalised objective wins."""
    if a < 1 or b < 1:
        raise ValueError("Beta prior needs a >= 1 and b >= 1 for a concave M-step")
    build = collapse if noise else per_label
    cells = build(phi, annotator, comparison, y, n_annotators)
    if weight is not None:
        cells.weight = cell_weights(phi, annotator, comparison, weight, noise)
    rng = np.random.default_rng(seed)
    best = None
    for restart in range(1 if n_groups == 1 else restarts):
        resp = _initial_resp(cells, n_groups, rng, use_kmeans=restart % 2 == 0)
        eps = np.full(n_annotators, np.clip((a - 1) / max(a + b - 2, 1e-12), 0.05, 0.4))
        if not noise:
            eps = np.full(n_annotators, NO_NOISE)
        w = np.zeros((n_groups, phi.shape[1]))
        # First M-step treats the reports' majority as the opinion.
        soft = np.where(cells.n1 * 2 == cells.n, 0.5, (cells.n1 * 2 > cells.n).astype(float))
        w, pi, _ = m_step(cells, w, resp, np.tile(soft[:, None], (1, n_groups)),
                          a, b, l2, pooled_eps, noise)
        history, converged = [], False
        for _ in range(max_iter):
            resp, post1, obj = e_step(cells, w, pi, eps, a, b, l2, pooled_eps, noise)
            history.append(obj)
            if len(history) > 1 and obj - history[-2] < tol * abs(obj):
                converged = True
                break
            w, pi, eps = m_step(cells, w, resp, post1, a, b, l2, pooled_eps, noise)
        if not converged:     # make resp and objective match the returned parameters
            resp, _, obj = e_step(cells, w, pi, eps, a, b, l2, pooled_eps, noise)
            history.append(obj)
        if best is None or obj > best.objective:
            best = Fit(w, pi, eps, resp, obj, history, converged)
    return best
