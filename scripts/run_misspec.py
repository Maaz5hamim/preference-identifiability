"""Run Step 4: `python -m scripts.run_misspec`. Resumable; one JSON line per (setting, seed)."""
import argparse
import itertools
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np

from scripts.run_sweep import _STATE, _init  # also pins BLAS to one thread
from src.config import ROOT, load_config
from src.data.synthetic import calibrate_w_norm, generate, rate_profile
from src.sweep import base_setting, key_of, override, run_one

OUT = ROOT / "outputs" / "step4"


def build_jobs(cfg, ofat, spec):
    base = base_setting(cfg, ofat)
    settings = {}

    def add(**changes):
        s = base
        for name, value in changes.items():
            s = override(s, name, value)
        settings[key_of(s)] = s

    budgets, repeats = spec["labels_per_annotator"], spec["repeat_fraction"]
    for n, r in itertools.product(budgets, repeats):          # fixed-opinion controls
        add(labels_per_annotator=n, repeat_fraction=r)
    for n, r, c in itertools.product(budgets, repeats, spec["conditions"].values()):
        add(labels_per_annotator=n, repeat_fraction=r, **c)
    for d, r in itertools.product(spec["resampled_decisiveness"], repeats):
        for opinion in ("fixed", "resampled"):
            add(labels_per_annotator=budgets[0], repeat_fraction=r, decisiveness=d,
                opinion=opinion)
    return [(s, seed) for s in settings.values() for seed in range(*spec["seeds"])]


def realised_rate(eps, setting):
    """Each annotator's mean flip probability over their sequence."""
    if not setting["drift"]:
        return eps
    n = setting["labels_per_annotator"]
    return np.array([rate_profile(e, n, setting["drift"]).mean() for e in eps])


def signed_error(setting):
    def extra(data, eps_hat):
        real = realised_rate(data.eps, setting)
        return {"eps_bias": float(np.mean(eps_hat - data.eps)),
                "eps_bias_realised": float(np.mean(eps_hat - real)),
                "eps_mae_realised": float(np.mean(np.abs(eps_hat - real))),
                "eps_hat_mean": float(np.mean(eps_hat))}
    return extra


def repeat_disagreement(data):
    """Share of repeat presentations whose report differs from the first; None without repeats."""
    cell = data.annotator * len(data.phi) + data.comparison
    order = np.argsort(cell, kind="stable")
    _, start, count = np.unique(cell[order], return_index=True, return_counts=True)
    first = np.repeat(data.y[order][start], count)
    later = np.ones(len(order), dtype=bool)
    later[start] = False
    return float(np.mean(data.y[order][later] != first[later])) if later.any() else None


def _work(job):
    setting, seed = job
    cfg, ofat, pool = _STATE["cfg"], _STATE["ofat"], _STATE["pool"]
    start = time.perf_counter()
    result = run_one(pool, cfg, ofat, setting, seed, extra_eps=signed_error(setting))
    data = generate(pool, setting, seed, calibrate_w_norm(pool, setting["decisiveness"]))
    result["repeat_disagreement"] = repeat_disagreement(data)
    result["eps_true_mean"] = float(data.eps.mean())
    result["seconds"] = time.perf_counter() - start
    return result


def all_jobs():
    return build_jobs(load_config(), load_config("ofat.yaml"), load_config("misspec.yaml"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    workers = ap.parse_args().workers
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "results.jsonl"
    done = set()
    if path.exists():
        done = {(key_of(r["setting"]), r["seed"]) for r in map(json.loads, path.open())}
    jobs = [j for j in all_jobs() if (key_of(j[0]), j[1]) not in done]
    jobs.sort(key=lambda j: -j[0]["labels_per_annotator"])
    print(f"{len(jobs)} runs to do, {len(done)} already done", flush=True)
    start, failed = time.time(), []
    with ProcessPoolExecutor(workers, initializer=_init) as pool, path.open("a") as out:
        futures = {pool.submit(_work, j): j for j in jobs}
        for i, fut in enumerate(as_completed(futures), 1):
            try:
                out.write(json.dumps(fut.result()) + "\n")
                out.flush()
            except Exception as exc:     # recorded and reported; the gate then fails
                failed.append({"job": futures[fut], "error": repr(exc)})
                print("FAILED", futures[fut], repr(exc), flush=True)
            if i % 50 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} after {(time.time() - start) / 60:.1f} min", flush=True)
    (OUT / "failures.json").write_text(json.dumps(failed, indent=2))
    print(f"finished in {(time.time() - start) / 60:.1f} min, {len(failed)} failed")


if __name__ == "__main__":
    main()
