"""Prior-mean sensitivity of B4 at true K (added after the Step 3 sweep).

`python -m scripts.prior_mean_sensitivity`. Same datasets and seeds as the sweep.
"""
import json

import numpy as np

from scripts.run_sweep import OUT
from src.config import load_config
from src.data.embed_cache import load_features
from src.data.synthetic import calibrate_w_norm, generate
from src.eval import metrics as M
from src.models import b4_joint_em
from src.sweep import base_setting, override

# Same pseudo-count (10) as the default, so only the prior mean changes.
PRIORS = {"mean_0.1": (1.0, 9.0), "mean_0.2": (2.0, 8.0), "mean_0.3": (3.0, 7.0)}


def main():
    cfg, ofat = load_config(), load_config("ofat.yaml")
    pool, m, base = load_features(cfg), cfg["model"], base_setting(cfg, ofat)
    out = {}
    for n in (5, 60):
        setting = override(base, "labels_per_annotator", n)
        norm = calibrate_w_norm(pool, setting["decisiveness"])
        seeds = range(*ofat["seeds"])
        for tag, (a, b) in PRIORS.items():
            rows = []
            for seed in seeds:
                d = generate(pool, setting, seed, norm)
                fit = b4_joint_em.fit(d.phi, d.annotator, d.comparison, d.y, d.n_annotators,
                                      setting["n_groups"], a=a, b=b, l2=m["l2"],
                                      restarts=m["restarts"], max_iter=m["max_iter"],
                                      tol=m["tol"], seed=seed)
                rows.append({**M.recovery_metrics(d, fit), **M.eps_metrics(d, fit.eps),
                             "converged": float(fit.converged)})
            out[f"n={n} {tag}"] = {k: float(np.mean([r[k] for r in rows])) for k in rows[0]}
    (OUT / "prior_mean_sensitivity.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
