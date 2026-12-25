"""Align recovered groups with true groups (label switching)."""
import numpy as np
from scipy.optimize import linear_sum_assignment


def cosine_matrix(w_true, w_est):
    def unit(w):
        return w / np.maximum(np.linalg.norm(w, axis=1, keepdims=True), 1e-12)
    return unit(w_true) @ unit(w_est).T


def match_groups(w_true, w_est):
    """Hungarian matching on cosine similarity: (true ids, estimated ids, similarities)."""
    sim = cosine_matrix(w_true, w_est)
    rows, cols = linear_sum_assignment(sim, maximize=True)
    return rows, cols, sim[rows, cols]
