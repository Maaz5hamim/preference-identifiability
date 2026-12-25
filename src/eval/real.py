"""Fit every model on one MultiPref train/test fold and score held-out labels."""
import numpy as np

from src.data.splits import within_annotator_split
from src.data.synthetic import Dataset, sigmoid
from src.eval.metrics import predictive_metrics
from src.eval.selection import choose_k, heldout_nll_by_annotator
from src.models import b1_majority_bt, b2_dawid_skene_bt, b3_mixture_bt, b4_joint_em


def mixture_prob(fit, phi, annotator, noise):
    """P(y=1). `annotator` holds training ids, or -1 for an annotator unseen in training."""
    known = annotator >= 0
    p = sigmoid(phi @ fit.w.T)
    if noise:
        e = np.where(known, fit.eps[np.where(known, annotator, 0)], fit.eps.mean())[:, None]
        p = e + (1 - 2 * e) * p
    weights = np.where(known[:, None], fit.resp[np.where(known, annotator, 0)], fit.pi)
    return np.sum(weights * p, axis=1)


def dawid_skene_prob(fit, phi, annotator):
    known = annotator >= 0
    who = np.where(known, annotator, 0)
    sens = np.where(known, fit.sensitivity[who], fit.sensitivity.mean())
    spec = np.where(known, fit.specificity[who], fit.specificity.mean())
    p = sigmoid(phi @ fit.w[0])
    return sens * p + (1 - spec) * (1 - p)


def eps_summary(eps):
    """Model-implied flip rates; MultiPref has no ground truth for them."""
    q = np.quantile(eps, [0.1, 0.5, 0.9])
    return {"implied_eps_mean": float(np.mean(eps)), "implied_eps_q10": float(q[0]),
            "implied_eps_median": float(q[1]), "implied_eps_q90": float(q[2])}


def evaluate_fold(phi, labels, train, test, weights, model_cfg, k_values, holdout, seed):
    """All models on one fold.

    `train` and `test` are label masks; `weights` gives each label its training weight
    (zero drops it from training). Returns metric rows and per-annotator NLL sums.
    """
    train = train & (weights > 0)
    ids = np.unique(labels.annotator[train])
    lookup = np.full(labels.n_annotators, -1)
    lookup[ids] = np.arange(len(ids))
    a, c, y = lookup[labels.annotator[train]], labels.comparison[train], labels.y[train]
    u = weights[train]
    weight = None if (u == 1).all() else u
    M = len(ids)

    # Inner within-annotator holdout of the training labels, used only to choose K.
    empty = np.zeros(0)
    data = Dataset(phi, a, c, y, M, empty, empty, empty, {})
    enough = np.bincount(a, minlength=M)[a] >= 2
    part = Dataset(phi, a[enough], c[enough], y[enough], M, empty, empty, empty, {})
    inner, held = within_annotator_split(_dense(part), holdout, seed)
    inner, held = _restore(inner, part), _restore(held, part)
    weight_of = dict(zip(zip(a.tolist(), c.tolist()), u.tolist()))
    pick = lambda d: (None if weight is None else
                      np.array([weight_of[k] for k in zip(d.annotator.tolist(),
                                                          d.comparison.tolist())]))

    m = model_cfg
    common = {"l2": m["l2"], "restarts": m["restarts"], "max_iter": m["max_iter"],
              "tol": m["tol"], "seed": seed}
    prior = {"a": m["beta_a"], "b": m["beta_b"]}
    models, info = {}, {}
    args = lambda d: (d.phi, d.annotator, d.comparison, d.y, d.n_annotators)
    for name, module, noise in (("B3", b3_mixture_bt, False), ("B4", b4_joint_em, True)):
        kwargs = {**common, **(prior if noise else {})}
        nll = {}
        for k in k_values:
            fitted = module.fit(*args(inner), k, weight=pick(inner), **kwargs)
            with np.errstate(invalid="ignore", divide="ignore"):
                per = heldout_nll_by_annotator(fitted, held, noise, pick(held))
            nll[k] = per[np.isfinite(per)]
        full = {k: module.fit(*args(data), k, weight=weight, **kwargs) for k in k_values}
        chosen = {name: choose_k(nll), f"{name}@paired": choose_k(nll, paired=True),
                  **{f"{name}@K{k}": k for k in k_values}}
        if noise:
            chosen["B4-K1"] = 1
        for label, k in chosen.items():
            fit = full[k]
            models[label] = lambda who, x, fit=fit, noise=noise: mixture_prob(fit, x, who, noise)
            info[label] = {"k": k, "converged": bool(fit.converged),
                           **(eps_summary(fit.eps) if noise else {})}
        info[name]["inner_nll_by_k"] = {k: float(v.mean()) for k, v in nll.items()}

    b1 = b1_majority_bt.fit(*args(data), l2=m["l2"], seed=seed, weight=weight)
    models["B1"] = lambda who, x: sigmoid(x @ b1.w[0])
    info["B1"] = {"tie_rate": b1.tie_rate}
    b2 = b2_dawid_skene_bt.fit(*args(data), l2=m["l2"], weight=weight, **prior)
    models["B2"] = lambda who, x: dawid_skene_prob(b2, x, who)
    info["B2"] = {"converged": bool(b2.converged), **eps_summary(b2.eps)}
    rate = float(np.average(y, weights=u))
    models["base_rate"] = lambda who, x: np.full(len(x), rate)
    info["base_rate"] = {"rate": rate}

    rows, per_annotator = [], {}
    in_train = np.zeros(len(phi), dtype=bool)
    in_train[c] = True
    for scope, mask in (("all", test), ("strong", test & (labels.strength == "clearly"))):
        x, t, who = phi[labels.comparison[mask]], labels.y[mask], lookup[labels.annotator[mask]]
        seen = in_train[labels.comparison[mask]]
        names = np.array(labels.names)[labels.annotator[mask]]
        for label, predict in models.items():
            for predictor in ("known", "population"):
                ids_used = who if predictor == "known" else np.full(len(who), -1)
                if predictor == "known" and (who < 0).all():
                    continue
                p = np.clip(predict(ids_used, x), 1e-12, 1 - 1e-12)
                loss = -np.where(t == 1, np.log(p), np.log1p(-p))
                row = {"model": label, "test": scope, "predictor": predictor, "n": int(mask.sum()),
                       "acc": float(np.mean((p > 0.5) == t)), **predictive_metrics(p, t),
                       "n_comparison_in_train": int(seen.sum()),
                       "nll_comparison_in_train": float(loss[seen].mean()) if seen.any() else None,
                       "nll_comparison_unseen": float(loss[~seen].mean()) if (~seen).any() else None,
                       **info[label]}
                rows.append(row)
                # Primary predictor: personalised when the annotator was seen in training.
                if predictor == ("known" if (who >= 0).any() else "population"):
                    table = per_annotator.setdefault(scope, {}).setdefault(label, {})
                    for name in np.unique(names):
                        own = names == name
                        table[str(name)] = [float(loss[own].sum()), int(own.sum())]
    counts = {"train_labels": int(train.sum()), "train_annotators": M,
              "test_labels": int(test.sum()), "inner_heldout": int(len(held.y))}
    return {"rows": rows, "per_annotator": per_annotator, "counts": counts}


def _dense(part):
    """Re-index annotators with at least two labels, as the splitter needs."""
    ids, dense = np.unique(part.annotator, return_inverse=True)
    return Dataset(part.phi, dense, part.comparison, part.y, len(ids), part.z, part.w,
                   part.eps, {"ids": ids})


def _restore(half, part):
    return Dataset(half.phi, half.meta["ids"][half.annotator], half.comparison, half.y,
                   part.n_annotators, half.z, half.w, half.eps, {})
