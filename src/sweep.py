"""Build the Step 3 settings and run every model on one (setting, seed)."""
import itertools
import json

import numpy as np

from src.data.splits import fresh_test, within_annotator_split
from src.data.synthetic import calibrate_w_norm, draw_eps, generate, sigmoid
from src.eval import metrics as M
from src.eval.selection import choose_k, heldout_nll_by_annotator
from src.models import b1_majority_bt, b2_dawid_skene_bt, b3_mixture_bt, b4_joint_em


def key_of(setting):
    return json.dumps(setting, sort_keys=True)


def base_setting(cfg, ofat):
    return {**cfg["synthetic"], "decisiveness": ofat["decisiveness"]}


def override(setting, name, value):
    out = json.loads(json.dumps(setting))
    if name == "eps_mean":
        out["eps"]["mean"] = value
    else:
        out[name] = value
    if name == "minority_share":
        out["n_annotators"] = 80 if value == 0.05 else 40
    return out


def build_tasks(cfg, ofat, grids):
    """{setting key: (setting, sorted seeds)}; settings shared by sweeps run once."""
    base = base_setting(cfg, ofat)
    tasks = {}

    def add(setting, seed_range):
        k = key_of(setting)
        tasks.setdefault(k, (setting, set()))[1].update(range(*seed_range))

    add(base, ofat["seeds"])
    for name, values in ofat["factors"].items():
        for v in values:
            add(override(base, name, v), ofat["seeds"])
    add({**base, "n_annotators": 80}, ofat["seeds"])       # reference for the 5% cell

    for grid in grids.values():
        names = [n for n in grid if n != "seeds"]
        for values in itertools.product(*(grid[n] for n in names)):
            s = base
            for n, v in zip(names, values):
                s = override(s, n, v)
            add(s, grid["seeds"])
            if "minority_share" in names:                  # M=80 reference at every n
                add({**override(base, "labels_per_annotator", s["labels_per_annotator"]),
                     "n_annotators": 80}, grid["seeds"])

    if ofat["mirror_single_group"]:
        for setting, seeds in list(tasks.values()):
            single = {**setting, "n_groups": 1,
                      "minority_share": base["minority_share"],
                      "separation": base["separation"]}
            k = key_of(single)
            tasks.setdefault(k, (single, set()))[1].update(seeds)
    return {k: (s, sorted(seeds)) for k, (s, seeds) in tasks.items()}


def prior_only_guess(spec):
    """Best constant guess of eps without data: the median of the generating law."""
    return float(np.median(draw_eps(np.random.default_rng(0), spec, 200_000)))


def run_one(pool, cfg, ofat, setting, seed, extra_eps=None):
    """All models on one dataset; returns one row per model variant.

    `extra_eps(data, eps_hat)` may add metrics to rows that estimate flip rates.
    """
    norm = calibrate_w_norm(pool, setting["decisiveness"])
    data = generate(pool, setting, seed, norm)
    test = fresh_test(data, pool, ofat["test_comparisons_per_annotator"], seed)
    train, held = within_annotator_split(data, ofat["selection"]["holdout_fraction"], seed)
    m = cfg["model"]
    common = {"l2": m["l2"], "restarts": m["restarts"], "max_iter": m["max_iter"],
              "tol": m["tol"], "seed": seed}
    prior = {"a": m["beta_a"], "b": m["beta_b"]}
    true_k, n_groups_est = setting["n_groups"], ofat["selection"]["k_values"]
    args = lambda d: (d.phi, d.annotator, d.comparison, d.y, d.n_annotators)
    rows = []

    def record(model, w, prob, **extra):
        row = {"model": model, **M.reward_accuracy(data.w, w, pool),
               **M.predictive_metrics(prob, test.y), **extra}
        rows.append(row)

    def record_mixture(model, fit, noise, k_hat):
        extra = {"k": len(fit.pi), "k_hat": k_hat, "converged": fit.converged}
        if true_k == 2:
            extra["ari"] = M.recovery_metrics(data, fit)["ari"]
        if noise:
            extra.update(M.eps_metrics(data, fit.eps))
            if extra_eps:
                extra.update(extra_eps(data, fit.eps))
        record(model, fit.w, M.predict_mixture(fit, test.phi, test.annotator, noise), **extra)

    for name, module, noise in (("B3", b3_mixture_bt, False), ("B4", b4_joint_em, True)):
        kwargs = {**common, **(prior if noise else {})}
        nll = {k: heldout_nll_by_annotator(module.fit(*args(train), k, **kwargs), held, noise)
               for k in n_groups_est}
        chosen = {name: choose_k(nll), f"{name}@paired": choose_k(nll, paired=True)}
        needed = {*chosen.values(), true_k} | ({1} if noise else set())
        full = {k: module.fit(*args(data), k, **kwargs) for k in sorted(needed)}
        for label, k in chosen.items():
            record_mixture(label, full[k], noise, k)
        record_mixture(f"{name}@true_k", full[true_k], noise, None)
        if noise:
            record_mixture("B4-K1", full[1], noise, None)
        rows[-1 if not noise else -2]["heldout_nll_by_k"] = {k: float(v.mean())
                                                             for k, v in nll.items()}

    b1 = b1_majority_bt.fit(*args(data), l2=m["l2"], seed=seed)
    record("B1", b1.w, sigmoid(test.phi @ b1.w[0]), tie_rate=b1.tie_rate)
    b2 = b2_dawid_skene_bt.fit(*args(data), l2=m["l2"], **prior)
    p = sigmoid(test.phi @ b2.w[0])
    j = test.annotator
    record("B2", b2.w, b2.sensitivity[j] * p + (1 - b2.specificity[j]) * (1 - p),
           converged=b2.converged, **M.eps_metrics(data, b2.eps),
           **(extra_eps(data, b2.eps) if extra_eps else {}))

    low_label = setting["labels_per_annotator"] == 5
    if low_label or key_of(setting) == key_of({**base_setting(cfg, ofat), "n_groups": true_k}):
        if low_label:
            record_mixture("B4-pooled@true_k",
                           b4_joint_em.fit(*args(data), true_k, pooled_eps=True,
                                           **common, **prior), True, None)
        for tag, (a, b) in ofat["low_label_priors"].items():
            if tag != "default":
                record_mixture(f"B4-prior-{tag}@true_k",
                               b4_joint_em.fit(*args(data), true_k, a=a, b=b, **common),
                               True, None)

    guess = prior_only_guess(setting["eps"])
    info = {"seed": seed, "setting": setting, "features_reused": data.meta["features_reused"],
            "n_comparisons": data.meta["n_comparisons"],
            "prior_only_eps_mae": float(np.mean(np.abs(guess - data.eps)))}
    return {**info, "rows": rows}
