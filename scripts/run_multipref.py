"""Step 5: held-out evaluation of every model on MultiPref. Resumable.

python3 -m scripts.run_multipref --workers 8
"""
import argparse
import json
import os
import time
import traceback
from multiprocessing import Pool

for var in ("OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "OPENBLAS_NUM_THREADS",
            "MKL_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np

from src.config import ROOT, load_config
from src.data.embed_cache import pca_features
from src.data.multipref_labels import load_corpus, subset, test_masks
from src.eval.real import evaluate_fold

OUT = ROOT / "outputs" / "step5"
STATE = {}


def build_jobs(mp):
    jobs = []
    for repeat in mp["repeats"]:
        for fold in range(mp["folds"]):
            base = {"repeat": repeat, "fold": fold, "domain": None}
            for split in mp["splits"]:
                for variant in mp["variants"]:
                    jobs.append({**base, "pool": "normal", "split": split, "variant": variant})
                jobs.append({**base, "pool": "expert", "split": split,
                             "variant": mp["primary_variant"]})
                jobs.append({**base, "pool": "expert", "split": split,
                             "variant": "intercept"})     # post hoc, configs/revision.yaml
            dc = mp["domain_control"]
            for pool in mp["pools"]:
                for domain in dc["domains"]:
                    for variant in (mp["primary_variant"], "intercept"):
                        jobs.append({**base, "pool": pool, "split": dc["split"],
                                     "variant": variant, "domain": domain})
    return jobs


def init_worker():
    STATE["cfg"] = load_config()
    STATE["mp"] = load_config("multipref.yaml")
    STATE["corpus"] = load_corpus(STATE["cfg"])


def fold_inputs(corpus, mp, job):
    """Labels and train/test masks of one job."""
    labels = corpus.pools[job["pool"]]
    if job["domain"]:
        dc = mp["domain_control"]
        inside = corpus.columns[dc["column"]][labels.comparison] == job["domain"]
        labels = subset(labels, inside, dc["min_labels_per_annotator"])
    test = test_masks(labels, corpus.prompt_id, job["split"], mp["folds"], job["repeat"])
    test = test[job["fold"]]
    return labels, ~test, test


def run_job(job):
    start = time.time()
    try:
        cfg, mp, corpus = STATE["cfg"], STATE["mp"], STATE["corpus"]
        labels, train, test = fold_inputs(corpus, mp, job)
        by_strength = mp["variants"][job["variant"]]
        weights = np.array([by_strength[s] for s in labels.strength])
        # PCA sees only the response embeddings of training comparisons.
        fit_rows = np.unique(labels.comparison[train & (weights > 0)])
        phi = pca_features(corpus.emb_a, corpus.emb_b, cfg["features"]["dim"], fit_rows)
        if job["variant"] == "intercept":
            phi = np.column_stack([phi, np.ones(len(phi))])
        out = evaluate_fold(phi, labels, train, test, weights, cfg["model"], mp["k_values"],
                            mp["inner_holdout"], 100 * job["repeat"] + job["fold"])
        return {"job": job, "seconds": round(time.time() - start, 1), **out}
    except Exception:
        return {"job": job, "error": traceback.format_exc()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    mp = load_config("multipref.yaml")
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "results.jsonl"
    done = set()
    if path.exists():
        done = {json.dumps(json.loads(line)["job"], sort_keys=True) for line in path.open()}
    jobs = [j for j in build_jobs(mp) if json.dumps(j, sort_keys=True) not in done]
    print(f"{len(jobs)} jobs to run, {len(done)} already done", flush=True)
    failures, start = [], time.time()
    with Pool(args.workers, initializer=init_worker) as workers, path.open("a") as f:
        for i, result in enumerate(workers.imap_unordered(run_job, jobs), 1):
            if "error" in result:
                failures.append(result)
                print(result["error"], flush=True)
            else:
                f.write(json.dumps(result) + "\n")
                f.flush()
            if i % 10 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} {time.time() - start:.0f}s {len(failures)} failed",
                      flush=True)
    (OUT / "failures.json").write_text(json.dumps(failures, indent=2))


if __name__ == "__main__":
    main()
