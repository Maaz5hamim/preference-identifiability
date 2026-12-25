"""Recovery, reward and predictive metrics (PLAN.md section 5)."""
import numpy as np
from sklearn.metrics import adjusted_rand_score

from src.data.synthetic import sigmoid
from src.eval.matching import match_groups


def recovery_metrics(data, fit):
    _, _, sims = match_groups(data.w, fit.w)
    return {"ari": float(adjusted_rand_score(data.z, fit.z)),
            "eps_mae": float(np.mean(np.abs(fit.eps - data.eps))),
            "min_cosine": float(sims.min())}


def eps_metrics(data, eps_hat):
    """Flip-rate MAE, and mean signed error over minority annotators (group 1)."""
    minority = data.z == 1
    return {"eps_mae": float(np.mean(np.abs(eps_hat - data.eps))),
            "minority_noise_bias": float(np.mean((eps_hat - data.eps)[minority]))
            if minority.any() else None}


def reward_accuracy(w_true, w_est, pool):
    """Sign accuracy of each true group's matched reward vector (group 1 = minority).

    A model with one vector uses it for every group. `disagree` restricts to
    comparisons where the two true groups prefer different responses.
    """
    truth = pool @ w_true.T > 0
    if len(w_est) < len(w_true):
        chosen = np.zeros(len(w_true), dtype=int)
    else:
        rows, cols, _ = match_groups(w_true, w_est)
        chosen = cols[np.argsort(rows)]
    pred = pool @ w_est[chosen].T > 0
    correct = pred == truth
    out = {"majority_acc": float(correct[:, 0].mean())}
    if len(w_true) == 2:
        disagree = truth[:, 0] != truth[:, 1]
        out.update({"minority_acc": float(correct[:, 1].mean()),
                    "minority_acc_disagree": float(correct[disagree, 1].mean()),
                    "majority_acc_disagree": float(correct[disagree, 0].mean())})
    return out


def predictive_metrics(prob, y, bins=10):
    """Held-out NLL and expected calibration error of P(y=1)."""
    p = np.clip(prob, 1e-12, 1 - 1e-12)
    nll = -np.mean(np.where(y == 1, np.log(p), np.log1p(-p)))
    which = np.minimum((p * bins).astype(int), bins - 1)
    ece = sum(abs(p[which == k].sum() - y[which == k].sum()) for k in range(bins)) / len(y)
    return {"nll": float(nll), "ece": float(ece)}


def predict_mixture(fit, phi, annotator, noise):
    """P(y=1) for a known annotator, averaging over their posterior group."""
    p = sigmoid(phi @ fit.w.T)
    if noise:
        e = fit.eps[annotator][:, None]
        p = e + (1 - 2 * e) * p
    return np.sum(fit.resp[annotator] * p, axis=1)
