"""Run Step 3: `python -m scripts.run_sweep`. Resumable; one JSON line per (setting, seed)."""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
    os.environ[_v] = "1"     # one BLAS thread per worker, set before numpy is imported

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

from src.config import ROOT, load_config
from src.data.embed_cache import load_features
from src.sweep import build_tasks, key_of, run_one

OUT = ROOT / "outputs" / "step3"
_STATE = {}


def _init():
    cfg = load_config()
    _STATE.update(cfg=cfg, ofat=load_config("ofat.yaml"), pool=load_features(cfg))


def _work(job):
    setting, seed = job
    start = time.perf_counter()
    result = run_one(_STATE["pool"], _STATE["cfg"], _STATE["ofat"], setting, seed)
    result["seconds"] = time.perf_counter() - start
    return result


def all_jobs():
    tasks = build_tasks(load_config(), load_config("ofat.yaml"), load_config("grids_2d.yaml"))
    return [(s, seed) for s, seeds in tasks.values() for seed in seeds]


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
    # Largest first, so the slow ones do not trail at the end.
    jobs.sort(key=lambda j: -j[0]["labels_per_annotator"] * j[0]["n_annotators"])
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
            if i % 50 == 0:
                print(f"{i}/{len(jobs)} after {(time.time() - start) / 60:.1f} min", flush=True)
    (OUT / "failures.json").write_text(json.dumps(failed, indent=2))
    print(f"finished in {(time.time() - start) / 60:.1f} min, {len(failed)} failed")


if __name__ == "__main__":
    main()
