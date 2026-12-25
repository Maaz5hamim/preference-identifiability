"""Glue between configs, generator and model, shared by the pilot and the tests."""
from src.data.synthetic import calibrate_w_norm, generate
from src.eval.metrics import recovery_metrics
from src.models import b4_joint_em


def fit_dataset(data, n_groups, model_cfg, seed=0, **overrides):
    kwargs = {"a": model_cfg["beta_a"], "b": model_cfg["beta_b"], "l2": model_cfg["l2"],
              "restarts": model_cfg["restarts"], "max_iter": model_cfg["max_iter"],
              "tol": model_cfg["tol"], "seed": seed, **overrides}
    return b4_joint_em.fit(data.phi, data.annotator, data.comparison, data.y,
                           data.n_annotators, n_groups, **kwargs)


def run_easy_seed(pool, cfg, seed):
    norm = calibrate_w_norm(pool, cfg["calibration"]["target_decisiveness"])
    data = generate(pool, cfg["easy_gate"], seed, norm)
    fit = fit_dataset(data, cfg["easy_gate"]["n_groups"], cfg["model"], seed=seed)
    return {**recovery_metrics(data, fit), "converged": fit.converged,
            "iterations": len(fit.history), "w_norm": norm}
