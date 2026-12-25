"""Post-hoc analyses of configs/revision.yaml on synthetic data and full MultiPref. Resumable.

python3 -m scripts.run_revision kselect|drift|intercept [--workers 8]
"""
import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from scripts.run_sweep import _STATE, _init, all_jobs  # also pins BLAS to one thread
from scripts.run_misspec import signed_error
from src.config import ROOT, load_config
from src.data.splits import comparison_disjoint_split, within_annotator_split
from src.data.synthetic import calibrate_w_norm, generate
from src.eval import metrics as M
from src.eval.selection import choose_k, heldout_nll_by_annotator
from src.models import b3_mixture_bt, b4_joint_em
from src.sweep import base_setting, key_of, override, run_one

OUT = ROOT / "outputs" / "revision"


def information_criteria(fit, data, noise, a, b, l2):
    """BIC and ICL from the observed-data log-likelihood (priors and penalty removed)."""
    loglik = fit.objective + 0.5 * l2 * np.sum(fit.w ** 2)
    if noise:
        loglik -= np.sum((a - 1) * np.log(fit.eps) + (b - 1) * np.log1p(-fit.eps))
    k, d = fit.w.shape
    params = k * d + (k - 1) + (data.n_annotators if noise else 0)
    bic = -2 * loglik + params * np.log(len(data.y))
    entropy = -np.sum(fit.resp * np.log(np.clip(fit.resp, 1e-300, 1)))
    return float(bic), float(bic + 2 * entropy)


def kselect_one(job):
    setting, seed = job
    cfg, ofat, pool = _STATE["cfg"], _STATE["ofat"], _STATE["pool"]
    spec = load_config("revision.yaml")["k_selection"]
    start = time.perf_counter()
    data = generate(pool, setting, seed, calibrate_w_norm(pool, setting["decisiveness"]))
    within = within_annotator_split(data, ofat["selection"]["holdout_fraction"], seed)
    disjoint = comparison_disjoint_split(data, spec["disjoint_fraction"], seed)
    m, ks, true_k = cfg["model"], ofat["selection"]["k_values"], setting["n_groups"]
    args = lambda d: (d.phi, d.annotator, d.comparison, d.y, d.n_annotators)
    rows = []
    for name, module, noise in (("B3", b3_mixture_bt, False), ("B4", b4_joint_em, True)):
        kwargs = {"l2": m["l2"], "restarts": m["restarts"], "max_iter": m["max_iter"],
                  "tol": m["tol"], "seed": seed,
                  **({"a": m["beta_a"], "b": m["beta_b"]} if noise else {})}
        full = {k: module.fit(*args(data), k, **kwargs) for k in ks}

        def scores(train, held):
            out = {}
            for k in ks:
                with np.errstate(invalid="ignore", divide="ignore"):
                    per = heldout_nll_by_annotator(module.fit(*args(train), k, **kwargs),
                                                   held, noise)
                out[k] = per[np.isfinite(per)]   # annotators with no held-out label drop out
            return out

        inner, outer = scores(*within), scores(*disjoint)
        ic = {k: information_criteria(full[k], data, noise, m["beta_a"], m["beta_b"], m["l2"])
              for k in ks}
        chosen = {"preset": choose_k(inner), "paired": choose_k(inner, paired=True),
                  "argmin": min(ks, key=lambda k: inner[k].mean()),
                  "disjoint_1se": choose_k(outer),
                  "disjoint_argmin": min(ks, key=lambda k: outer[k].mean()),
                  "bic": min(ks, key=lambda k: ic[k][0]),
                  "icl": min(ks, key=lambda k: ic[k][1]), "oracle": true_k}
        for criterion, k in chosen.items():
            fit = full[k]
            row = {"model": name, "criterion": criterion, "k_hat": k,
                   "converged": bool(fit.converged),
                   **M.reward_accuracy(data.w, fit.w, pool)}
            if true_k == 2:
                row["ari"] = M.recovery_metrics(data, fit)["ari"]
            if noise:
                row.update(M.eps_metrics(data, fit.eps))
            rows.append(row)
    return {"setting": setting, "seed": seed, "rows": rows,
            "seconds": time.perf_counter() - start}


def drift_jobs():
    cfg, ofat = load_config(), load_config("ofat.yaml")
    spec = load_config("revision.yaml")["drift"]
    jobs = []
    for n in spec["labels_per_annotator"]:
        for r in spec["repeat_fraction"]:
            for profile in spec["profiles"]:
                for kind in (profile, f"{profile}_matched"):
                    s = base_setting(cfg, ofat)
                    for field, value in (("labels_per_annotator", n), ("repeat_fraction", r),
                                         ("drift", kind)):
                        s = override(s, field, value)
                    jobs += [(s, seed) for seed in range(*spec["seeds"])]
    return jobs


def drift_one(job):
    setting, seed = job
    start = time.perf_counter()
    result = run_one(_STATE["pool"], _STATE["cfg"], _STATE["ofat"], setting, seed,
                     extra_eps=signed_error(setting))
    result["seconds"] = time.perf_counter() - start
    return result


def intercept_diagnostics():
    """Forced K on all MultiPref data with an intercept: seed stability and annotator mix."""
    from sklearn.metrics import adjusted_rand_score

    from scripts.multipref_diagnostics import fit, mix_association
    from src.data.embed_cache import pca_features
    from src.data.multipref_labels import load_corpus

    cfg, mp = load_config(), load_config("multipref.yaml")
    diag = mp["full_data_diagnostics"]
    corpus = load_corpus(cfg)
    phi = pca_features(corpus.emb_a, corpus.emb_b, cfg["features"]["dim"])
    phi = np.column_stack([phi, np.ones(len(phi))])
    report = {}
    for pool in mp["pools"]:
        lab = corpus.pools[pool]
        fits = [fit(phi, lab, np.ones(len(lab.y)), 2, cfg, s, *diag["priors"]["default"])
                for s in diag["seeds"]]
        best = max(range(len(fits)), key=lambda i: fits[i].objective)
        z = fits[best].z
        report[pool] = {
            "group_sizes": np.bincount(z, minlength=2).tolist(),
            "other_seed_ari": [float(adjusted_rand_score(z, f.z))
                               for i, f in enumerate(fits) if i != best],
            "mix_p": {c: mix_association(lab, corpus.columns[c], z, diag["permutations"])
                      for c in ("subject_study", "highest_level_degree", "category")}}
    (OUT / "intercept_k2.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("task", choices=["kselect", "drift", "intercept"])
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.task == "intercept":
        return intercept_diagnostics()
    jobs, work = (all_jobs(), kselect_one) if a.task == "kselect" else (drift_jobs(), drift_one)
    path = OUT / f"{a.task}.jsonl"
    done = set()
    if path.exists():
        done = {(key_of(r["setting"]), r["seed"]) for r in map(json.loads, path.open())}
    jobs = [j for j in jobs if (key_of(j[0]), j[1]) not in done]
    jobs.sort(key=lambda j: -j[0]["labels_per_annotator"] * j[0]["n_annotators"])
    print(f"{len(jobs)} runs to do, {len(done)} already done", flush=True)
    start, failed = time.time(), []
    with ProcessPoolExecutor(a.workers, initializer=_init) as pool, path.open("a") as out:
        futures = {pool.submit(work, j): j for j in jobs}
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                out.write(json.dumps(fut.result()) + "\n")
                out.flush()
            except Exception as exc:
                failed.append({"job": futures[fut], "error": repr(exc)})
                print("FAILED", futures[fut], repr(exc), flush=True)
            if i % 50 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} after {(time.time() - start) / 60:.1f} min", flush=True)
    (OUT / f"{a.task}_failures.json").write_text(json.dumps(failed, indent=2))
    print(f"{a.task} finished in {(time.time() - start) / 60:.1f} min, {len(failed)} failed")


if __name__ == "__main__":
    main()
