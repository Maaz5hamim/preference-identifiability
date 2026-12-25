"""Why does an easy-data seed miss ARI? Compares the fit with the true parameters."""
import json

import numpy as np

from src.config import ROOT, load_config
from src.data.embed_cache import load_features
from src.data.synthetic import calibrate_w_norm, generate
from src.experiment import fit_dataset
from src.models import b4_joint_em as em


def main():
    cfg = load_config()
    gate, m = cfg["easy_gate"], cfg["model"]
    pool = load_features(cfg)
    norm = calibrate_w_norm(pool, cfg["calibration"]["target_decisiveness"])
    pilot = range(*cfg["calibration"]["pilot_seeds"])
    out = []
    for seed in [*range(*gate["seeds"]), *pilot]:
        data = generate(pool, gate, seed, norm)
        fit = fit_dataset(data, 2, m, seed=seed)
        cells = em.collapse(data.phi, data.annotator, data.comparison, data.y, data.n_annotators)
        pi = np.bincount(data.z) / len(data.z)
        # Bayes assignment given the true w, pi and every annotator's true eps.
        oracle = em.e_step(cells, data.w, pi, np.clip(data.eps, 1e-6, None),
                           m["beta_a"], m["beta_b"], m["l2"], False)[0]
        # Label order of the fit, matched to the truth by reward direction.
        order = [int(np.argmax(fit.w @ w)) for w in data.w]
        wrong_fit = np.flatnonzero(np.array(order)[data.z] != fit.z)
        wrong_oracle = np.flatnonzero(oracle.argmax(axis=1) != data.z)
        if len(wrong_fit) or len(wrong_oracle):
            # Local optimum or not: 40 restarts, and EM started at the true parameters.
            many = fit_dataset(data, 2, m, seed=seed, restarts=40).objective
            w, p, eps = data.w.copy(), pi, np.clip(data.eps, 1e-6, None)
            for _ in range(1000):
                resp, post1, from_truth = em.e_step(cells, w, p, eps, m["beta_a"],
                                                    m["beta_b"], m["l2"], False)
                w, p, eps = em.m_step(cells, w, resp, post1, m["beta_a"], m["beta_b"],
                                      m["l2"], False)
            out.append({"seed": seed, "set": "gate" if seed < gate["seeds"][1] else "pilot",
                        "wrong_fit": wrong_fit.tolist(), "wrong_oracle": wrong_oracle.tolist(),
                        "eps": data.eps[wrong_fit].round(3).tolist(),
                        "eps_fit": fit.eps[wrong_fit].round(3).tolist(),
                        "objective": [round(float(v), 3) for v in
                                      (fit.objective, many, from_truth)],
                        "true_group": data.z[wrong_fit].tolist(),
                        "oracle_p_true_group": oracle[wrong_fit, data.z[wrong_fit]].round(4).tolist(),
                        "fit_p_true_group": [round(float(fit.resp[j, order[data.z[j]]]), 4)
                                             for j in wrong_fit]})
    (ROOT / "outputs" / "easy_miss_diagnosis.json").write_text(json.dumps(out, indent=2))
    for row in out:
        print(row)


if __name__ == "__main__":
    main()
