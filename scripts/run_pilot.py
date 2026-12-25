"""Step 2 pilot: PCA dimension, overlap graph, chunked-pooling artifacts, CPU runtime.

Criteria live in configs/pilot.yaml. Run with `python -m scripts.run_pilot`.
"""
import hashlib
import itertools
import json
import platform
import time

import numpy as np
from scipy.stats import spearmanr

from src.config import ROOT, load_config
from src.data.embed_cache import CACHE_NAME, load_features
from src.data.multipref_loader import load_multipref
from src.data.synthetic import build_overlap_graph, calibrate_w_norm, generate
from src.eval.metrics import recovery_metrics
from src.experiment import fit_dataset


def recovery(pool, cfg, seeds, decisiveness, **overrides):
    """B4 with K=2 at the base setting: mean and SD of each metric over seeds."""
    norm = calibrate_w_norm(pool, decisiveness)
    setting = {**cfg["synthetic"], **overrides}
    rows = []
    for seed in seeds:
        data = generate(pool, setting, seed, norm)
        fit = fit_dataset(data, 2, cfg["model"], seed=seed)
        rows.append({**recovery_metrics(data, fit), "converged": fit.converged})
    out = {k: {"mean": float(np.mean([r[k] for r in rows])),
               "sd": float(np.std([r[k] for r in rows], ddof=1))}
           for k in ("ari", "eps_mae", "min_cosine")}
    out["n_converged"] = sum(r["converged"] for r in rows)
    return out


def variance_retained(cfg, dims):
    """Share of the variance of the raw 384-d differences kept by each projection."""
    z = np.load(ROOT / cfg["data"]["cache_dir"] / CACHE_NAME)
    a, b = z["emb_a"].astype(np.float64), z["emb_b"].astype(np.float64)
    x = np.concatenate([a, b])
    x -= x.mean(axis=0)
    _, vecs = np.linalg.eigh(x.T @ x)
    diff = a - b
    return {d: float(np.sum((diff @ vecs[:, -d:]) ** 2) / np.sum(diff ** 2)) for d in dims}


def check_dimension(cfg, pc, seeds):
    target = cfg["calibration"]["target_decisiveness"]
    kept = variance_retained(cfg, pc["candidates"])
    rows = {}
    for d in pc["candidates"]:
        pool = load_features({**cfg, "features": {"dim": d}})
        rows[d] = {"variance_retained": kept[d], **recovery(pool, cfg, seeds, target)}
    ari = rows[pc["default"]]["ari"]["mean"]
    lo, hi = pc["base_ari_informative"]
    return {"by_dim": rows, "checks": {
        "d32_not_worse_than_d16": rows[16]["ari"]["mean"] - ari <= pc["max_ari_deficit_vs_16"],
        "base_setting_informative": lo <= ari <= hi}}


def check_overlap_graph(pc, pool_size):
    worst_error, worst_seconds, valid, reused, rows = 0.0, 0.0, True, [], 0
    for n, m, f, rho in itertools.product(pc["labels_per_annotator"], pc["annotators"],
                                          pc["overlap"], pc["repeat_fraction"]):
        n_unique = n - int(round(rho * n))
        start = time.perf_counter()
        graph, c = build_overlap_graph(np.random.default_rng(rows), m, n_unique, f)
        worst_seconds = max(worst_seconds, time.perf_counter() - start)
        raters = np.bincount(graph.ravel(), minlength=c)
        valid &= graph.shape == (m, n_unique) and all(len(set(r)) == n_unique for r in graph)
        valid &= raters.min() >= 1 and raters.max() <= 2
        worst_error = max(worst_error, abs(float((raters >= 2).mean()) - f))
        if c > pool_size:
            reused.append({"labels": n, "annotators": m, "overlap": f, "repeat": rho,
                           "comparisons": c})
        rows += 1
    return {"settings": rows, "worst_fraction_error": worst_error,
            "worst_build_seconds": worst_seconds, "settings_reusing_features": reused,
            "checks": {"valid_graphs": bool(valid),
                       "fraction_on_target": worst_error <= pc["max_fraction_error"],
                       "fast_enough": worst_seconds <= pc["max_build_seconds"]}}


def check_chunking(cfg, pc):
    from transformers import AutoTokenizer

    df = load_multipref(cfg["data"])
    e = cfg["embedding"]
    tok = AutoTokenizer.from_pretrained(e["model"], revision=e["model_revision"])

    def lengths(texts):
        return np.array([len(i) for i in tok(list(texts), add_special_tokens=False,
                                              verbose=False)["input_ids"]])

    size = e["max_word_pieces"] - 2
    prompt = lengths(df.text)
    n_a, n_b = (lengths([f"{p}\n\n{r}" for p, r in zip(df.text, df[s])])
                for s in ("completion_a", "completion_b"))
    chunks_a, chunks_b = (np.maximum(1, -(-n // size)) for n in (n_a, n_b))
    z = np.load(ROOT / cfg["data"]["cache_dir"] / CACHE_NAME)
    assert (z["comparison_id"] == df.comparison_id.to_numpy().astype(str)).all()
    norm = np.linalg.norm(z["emb_a"] - z["emb_b"], axis=1)
    keep = np.abs(z["emb_a"] - z["emb_b"]).max(axis=1) > 1e-6
    phi_norm = np.linalg.norm(load_features(cfg), axis=1)

    variables = {"pair_total_chunks": chunks_a + chunks_b,
                 "pair_abs_chunk_difference": np.abs(chunks_a - chunks_b),
                 "prompt_tokens": prompt}
    rho = {name: {"raw_384d": float(spearmanr(norm[keep], v[keep]).statistic),
                  "model_features": float(spearmanr(phi_norm, v[keep]).statistic)}
           for name, v in variables.items()}
    by_chunks = {}
    total = (chunks_a + chunks_b)[keep]
    for lo, hi in ((2, 2), (3, 4), (5, 8), (9, 10 ** 9)):
        sel = (total >= lo) & (total <= hi)
        by_chunks[f"{lo}-{hi if hi < 10 ** 9 else 'max'}"] = {
            "pairs": int(sel.sum()), "median_phi_norm": float(np.median(phi_norm[sel]))}
    return {"spearman_with_phi_norm": rho, "by_pair_total_chunks": by_chunks,
            "fraction_prompts_filling_first_chunk": float((prompt >= size).mean()),
            "checks": {f"rho_{n}": abs(v["model_features"]) < pc["max_abs_rho"]
                       for n, v in rho.items()}}


def check_runtime(cfg, pc, pool):
    """Time one K-selection pass (K=1..4) on small, base and large settings."""
    norm = calibrate_w_norm(pool, cfg["calibration"]["target_decisiveness"])
    seconds = {}
    for name, override in {"n5": {"labels_per_annotator": 5}, "n15": {"labels_per_annotator": 15},
                           "base_n60": {}, "n150": {"labels_per_annotator": 150},
                           "n500": {"labels_per_annotator": 500},
                           "m80": {"n_annotators": 80}}.items():
        data = generate(pool, {**cfg["synthetic"], **override}, 0, norm)
        start = time.perf_counter()
        for k in (1, 2, 3, 4):
            fit_dataset(data, k, cfg["model"], seed=0)
        seconds[name] = time.perf_counter() - start
    fits = pc["projected_settings"] * pc["projected_seeds"]
    hours = fits * float(np.mean(list(seconds.values()))) / 3600
    worst = fits * max(seconds.values()) / 3600
    return {"seconds_per_k_pass": seconds, "projected_hours": hours,
            "projected_hours_if_all_like_slowest": worst,
            "machine": f"{platform.machine()} {platform.system()} {platform.release()}",
            "checks": {"within_budget": hours <= pc["max_projected_hours"]}}


def descriptive(cfg, pc, seeds, pool):
    target = cfg["calibration"]["target_decisiveness"]
    return {"overlap": {f: recovery(pool, cfg, seeds, target, overlap=f) for f in pc["overlap"]},
            "decisiveness": {t: recovery(pool, cfg, seeds, t) for t in pc["decisiveness"]}}


def main():
    cfg, pc = load_config(), load_config("pilot.yaml")
    seeds = range(*pc["seeds"])
    pool = load_features(cfg)
    result = {"criteria_sha1": hashlib.sha1((ROOT / "configs" / "pilot.yaml").read_bytes()).hexdigest()}
    for name, step in (
            ("dimension", lambda: check_dimension(cfg, pc["dimension"], seeds)),
            ("overlap_graph", lambda: check_overlap_graph(pc["overlap_graph"], len(pool))),
            ("chunking", lambda: check_chunking(cfg, pc["chunking"])),
            ("runtime", lambda: check_runtime(cfg, pc["runtime"], pool)),
            ("descriptive", lambda: descriptive(cfg, pc["descriptive"], seeds, pool))):
        print(f"running {name} ...", flush=True)
        result[name] = step()
        result[name].get("checks", {}).update(
            {k: bool(v) for k, v in result[name].get("checks", {}).items()})
    (ROOT / "outputs" / "step2_pilot.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
