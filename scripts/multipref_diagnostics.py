"""Full-data descriptions of the MultiPref fits. None of these is a held-out score.

python3 -m scripts.multipref_diagnostics
"""
import json
import os

for var in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
from scipy.stats import spearmanr
from sklearn.metrics import adjusted_rand_score

from src.config import ROOT, load_config
from src.data.embed_cache import pca_features
from src.data.multipref_labels import load_corpus, test_masks
from src.data.synthetic import sigmoid
from src.models import b4_joint_em

OUT = ROOT / "outputs" / "step5"


def fit(phi, lab, weights, k, cfg, seed, a, b):
    keep = weights > 0
    u = weights[keep]
    m = cfg["model"]
    return b4_joint_em.fit(phi, lab.annotator[keep], lab.comparison[keep], lab.y[keep],
                           lab.n_annotators, k, a=a, b=b, l2=m["l2"], restarts=m["restarts"],
                           max_iter=m["max_iter"], tol=m["tol"], seed=seed,
                           weight=None if (u == 1).all() else u)


def mix_association(labels, values, z, permutations, seed=0):
    """Permutation p-value: do the two groups differ in their mix of `values`?"""
    cats, code = np.unique(values[labels.comparison], return_inverse=True)
    mix = np.zeros((labels.n_annotators, len(cats)))
    np.add.at(mix, (labels.annotator, code), 1)
    mix /= mix.sum(axis=1, keepdims=True)
    if len(np.unique(z)) < 2:
        return None
    stat = lambda g: float(np.sum((mix[g == 1].mean(0) - mix[g == 0].mean(0)) ** 2))
    rng = np.random.default_rng(seed)
    observed = stat(z)
    null = np.array([stat(rng.permutation(z)) for _ in range(permutations)])
    return float((1 + np.sum(null >= observed)) / (1 + permutations))


def agreement(lab):
    """How often the two annotators of a comparison agree, among doubly non-tie comparisons."""
    n = np.bincount(lab.comparison)
    n1 = np.bincount(lab.comparison, weights=lab.y)
    two = n == 2
    return {"comparisons_with_two_labels": int(two.sum()),
            "agreement_rate": float(np.mean(n1[two] != 1)), "share_B": float(1 - lab.y.mean())}


def dimension_check(corpus, lab, dims, folds, l2):
    """Post hoc: held-out NLL of one pooled logistic model at several PCA sizes."""
    out = {}
    for dim in dims:
        losses = {"no_intercept": [], "intercept": [], "base_rate": []}
        for test in test_masks(lab, corpus.prompt_id, "prompt", folds, 0):
            rows = np.unique(lab.comparison[~test])
            phi = pca_features(corpus.emb_a, corpus.emb_b, dim, rows)
            for name, x in (("no_intercept", phi),
                            ("intercept", np.column_stack([phi, np.ones(len(phi))]))):
                w = b4_joint_em.fit_weighted_logistic(
                    x[lab.comparison[~test]], lab.y[~test].astype(float),
                    np.ones((~test).sum()), np.zeros(x.shape[1]), l2)
                p = sigmoid(x[lab.comparison[test]] @ w)
                losses[name].extend(-np.log(np.where(lab.y[test] == 1, p, 1 - p)))
            r = lab.y[~test].mean()
            losses["base_rate"].extend(-np.log(np.where(lab.y[test] == 1, r, 1 - r)))
        out[dim] = {k: float(np.mean(v)) for k, v in losses.items()}
    return out


def main():
    cfg, mp = load_config(), load_config("multipref.yaml")
    diag = mp["full_data_diagnostics"]
    corpus = load_corpus(cfg)
    phi = pca_features(corpus.emb_a, corpus.emb_b, cfg["features"]["dim"])
    report = {}
    for pool in mp["pools"]:
        lab = corpus.pools[pool]
        ones = np.ones(len(lab.y))
        out = {"annotators": lab.n_annotators, **agreement(lab), "priors": {}, "by_k": {}}
        eps = {}
        for k in (1, 2):
            for tag, (a, b) in diag["priors"].items():
                f = fit(phi, lab, ones, k, cfg, 0, a, b)
                eps[k, tag] = f.eps
                out["priors"][f"K{k}-{tag}"] = {
                    "implied_eps_mean": float(f.eps.mean()),
                    "implied_eps_min": float(f.eps.min()), "implied_eps_max": float(f.eps.max()),
                    "rank_corr_with_default": float(spearmanr(f.eps, eps[k, "default"])[0])}
        prior = diag["priors"]["default"]
        groups = {}
        for k in mp["k_values"][1:]:
            fits = [fit(phi, lab, ones, k, cfg, s, *prior) for s in diag["seeds"]]
            best = max(fits, key=lambda f: f.objective)
            norm = best.w / np.linalg.norm(best.w, axis=1, keepdims=True)
            out["by_k"][k] = {
                "pi": best.pi.tolist(), "group_sizes": np.bincount(best.z, minlength=k).tolist(),
                "cosine_between_groups": [float(norm[i] @ norm[j])
                                          for i in range(k) for j in range(i + 1, k)],
                "seed_ari": [float(adjusted_rand_score(best.z, f.z)) for f in fits]}
            groups[k] = best.z
        out["k2_vs_annotator_mix_p"] = {
            c: mix_association(lab, corpus.columns[c], groups[2], diag["permutations"])
            for c in ("subject_study", "highest_level_degree", "category")}
        out["k2_ari_across_variants"] = {}
        for name in ("strong", "weighted"):
            weights = np.array([mp["variants"][name][s] for s in lab.strength])
            f = fit(phi, lab, weights, 2, cfg, 0, *prior)
            out["k2_ari_across_variants"][name] = float(adjusted_rand_score(groups[2], f.z))
        if pool == "normal":
            out["dimension_check"] = dimension_check(corpus, lab, [32, 64, 128, 384],
                                                     mp["folds"], cfg["model"]["l2"])
        report[pool] = out
        print(pool, json.dumps(out, indent=2), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "diagnostics.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
