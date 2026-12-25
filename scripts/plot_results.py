"""Aggregate Step 3 results, check the gate, and draw figures.

`python -m scripts.plot_results` (add --no-rerun to skip the determinism check).
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from scripts.run_sweep import OUT, _init, _work, all_jobs
from src.config import load_config
from src.sweep import base_setting, key_of, override

FACTOR_COLS = ["labels_per_annotator", "n_annotators", "minority_share", "overlap", "separation",
               "repeat_fraction", "eps_mean", "decisiveness", "n_groups"]
METRICS = ["ari", "eps_mae", "minority_noise_bias", "minority_acc_disagree", "majority_acc",
           "minority_acc", "nll", "ece", "k_hat", "converged", "prior_only_eps_mae"]
THRESHOLDS = {"ari": (0.80, 1), "eps_mae": (0.05, -1), "minority_acc_disagree": (0.80, 1)}


def load():
    rows = []
    for line in (OUT / "results.jsonl").open():
        r = json.loads(line)
        s = dict(r["setting"])
        s["eps_mean"] = s.pop("eps")["mean"]
        shared = {**{c: s[c] for c in FACTOR_COLS}, "seed": r["seed"],
                  "prior_only_eps_mae": r["prior_only_eps_mae"],
                  "features_reused": r["features_reused"], "n_comparisons": r["n_comparisons"]}
        rows += [{**shared, **row} for row in r["rows"]]
    df = pd.DataFrame(rows).drop(columns="heldout_nll_by_k", errors="ignore")
    df["converged"] = df["converged"].astype(float)
    k_hat = pd.to_numeric(df["k_hat"], errors="coerce")
    df["k_hat"] = k_hat
    df["spurious"] = np.where((df.n_groups == 1) & k_hat.notna(), (k_hat >= 2).astype(float), np.nan)
    df["correct_k"] = np.where(k_hat.notna(), (k_hat == df.n_groups).astype(float), np.nan)
    return df


def summarise(df):
    """Mean and 95% t half-width over seeds for every setting and model."""
    keys = FACTOR_COLS + ["model"]
    g = df.groupby(keys, dropna=False)
    cols = METRICS + ["spurious", "correct_k"]
    mean, sd, n = g[cols].mean(), g[cols].std(), g[cols].count()
    half = sd / np.sqrt(n) * student_t.ppf(0.975, np.maximum(n - 1, 1))
    out = mean.add_suffix("_mean").join(half.add_suffix("_ci95"))
    out["n_seeds"] = g.size()
    out["features_reused"] = g["features_reused"].any()
    for metric, (cut, sign) in THRESHOLDS.items():
        v = out[f"{metric}_mean"]
        out[f"recoverable_{metric}"] = np.where(v.isna(), None, sign * v >= sign * cut)
    return out.reset_index()


def at(summary, setting, model):
    s = dict(setting)
    s["eps_mean"] = s.pop("eps")["mean"]
    sel = summary.model == model
    for c in FACTOR_COLS:
        sel &= np.isclose(summary[c], s[c])
    assert sel.sum() == 1, (s, model, sel.sum())
    return summary[sel].iloc[0]


def plot_ofat(summary, cfg, ofat):
    base = base_setting(cfg, ofat)
    models = ["B1", "B2", "B3", "B4-K1", "B4", "B4@true_k"]
    colors = {m: f"C{i}" for i, m in enumerate(models)}
    panels = [("ari", "ARI"), ("eps_mae", "eps MAE"),
              ("minority_acc_disagree", "minority acc. (disagreeing)"), ("nll", "test NLL")]
    for factor, values in ofat["factors"].items():
        base_value = base["eps"]["mean"] if factor == "eps_mean" else base[factor]
        xs = sorted(set(values) | {base_value})
        fig, axes = plt.subplots(1, 4, figsize=(18, 3.8))
        for ax, (metric, title) in zip(axes, panels):
            for model in models:
                pts = [at(summary, base if x == base_value else override(base, factor, x), model)
                       for x in xs]
                y = [p[f"{metric}_mean"] for p in pts]
                if not np.isfinite(y).any():
                    continue
                ax.errorbar(xs, y, [p[f"{metric}_ci95"] for p in pts], label=model,
                            color=colors[model], marker="o", capsize=2, lw=1.2)
            if metric == "eps_mae":
                prior = [at(summary, base if x == base_value else override(base, factor, x),
                            "B4")["prior_only_eps_mae_mean"] for x in xs]
                ax.plot(xs, prior, "k--", label="prior only")
            if factor == "labels_per_annotator":
                ax.set_xscale("log")
                reused = [x for x in xs if x != base_value
                          and at(summary, override(base, factor, x), "B4").features_reused]
                for x in reused:
                    ax.axvspan(x * 0.8, x * 1.25, color="0.85", zorder=0, label="features reused")
            ax.set_title(title)
            ax.set_xlabel(factor)
        handles = {}
        for ax in axes:
            for h, lab in zip(*ax.get_legend_handles_labels()):
                handles.setdefault(lab, h)
        fig.legend(handles.values(), handles.keys(), loc="lower center", ncol=len(handles),
                   fontsize=8)
        fig.tight_layout(rect=(0, 0.07, 1, 1))
        fig.savefig(OUT / f"ofat_{factor}.png", dpi=130)
        plt.close(fig)


def plot_grids(summary, cfg, ofat, grids):
    base = base_setting(cfg, ofat)
    panels = [("B4", "ari"), ("B4", "eps_mae"), ("B4", "minority_acc_disagree"), ("B4@true_k", "ari")]
    for name, grid in grids.items():
        (a, av), (b, bv) = [(k, v) for k, v in grid.items() if k != "seeds"]
        fig, axes = plt.subplots(1, 4, figsize=(18, 4))
        for ax, (model, metric) in zip(axes, panels):
            cells = [[at(summary, override(override(base, a, x), b, y), model) for y in bv]
                     for x in av]
            z = np.array([[c[f"{metric}_mean"] for c in row] for row in cells], dtype=float)
            im = ax.imshow(z, origin="lower", aspect="auto",
                           cmap="viridis_r" if metric == "eps_mae" else "viridis")
            for i, row in enumerate(cells):
                for j, c in enumerate(row):
                    d = 3 if metric == "eps_mae" else 2
                    mark = "*" if c.features_reused else ""
                    ax.text(j, i, f"{z[i, j]:.{d}f}{mark}\n±{c[f'{metric}_ci95']:.{d}f}",
                            ha="center",
                            va="center", fontsize=7,
                            bbox=dict(facecolor="white", alpha=0.75, lw=0))
            ax.set_xticks(range(len(bv)), bv)
            ax.set_yticks(range(len(av)), av)
            ax.set_xlabel(b)
            ax.set_ylabel(a)
            ax.set_title(f"{model}: {metric}")
            fig.colorbar(im, ax=ax)
        fig.text(0.005, 0.005, "* more unique comparisons than MultiPref's usable pairs: "
                 "features drawn with replacement", fontsize=7)
        fig.tight_layout(rect=(0, 0.03, 1, 1))
        fig.savefig(OUT / f"grid_{name}.png", dpi=130)
        plt.close(fig)


def feature_reuse(df):
    """Cells needing more unique comparisons than the pool holds (test rows overlap too)."""
    cols = ["labels_per_annotator", "n_annotators", "overlap", "repeat_fraction"]
    return (df[df.features_reused].groupby(cols).n_comparisons.first().reset_index())


def check_gate(df, ofat, rerun):
    gate = ofat["gate"]
    jobs = all_jobs()
    expected = {(key_of(s), seed) for s, seed in jobs}
    stored = {(key_of(r["setting"]), r["seed"]): r
              for r in map(json.loads, (OUT / "results.jsonl").open())}
    missing = []
    for col, rows in (("nll", df), ("ece", df), ("majority_acc", df),
                      ("ari", df[(df.n_groups == 2) & ~df.model.isin(["B1", "B2"])]),
                      ("eps_mae", df[df.model.str.startswith(("B4", "B2"))]),
                      ("minority_acc_disagree", df[df.n_groups == 2])):
        if not np.isfinite(rows[col].astype(float)).all():
            missing.append(col)
    frac = df.converged.dropna().mean()
    result = {"runs_expected": len(expected), "runs_stored": len(stored),
              "all_runs_complete": expected == set(stored), "metrics_with_missing_values": missing,
              "converged_fraction": float(frac),
              "converged_fraction_by_model": df.groupby("model").converged.mean().dropna().to_dict()}
    checks = {"all_runs_complete": result["all_runs_complete"], "no_missing_metrics": not missing,
              "converged": bool(frac >= gate["min_converged_fraction"])}
    if rerun:
        _init()
        pick = np.random.default_rng(0).choice(len(jobs), gate["rerun_sample_identical"],
                                               replace=False)
        same = [json.dumps(_work(jobs[i])["rows"], sort_keys=True)
                == json.dumps(stored[key_of(jobs[i][0]), jobs[i][1]]["rows"], sort_keys=True)
                for i in pick]
        result["rerun_identical"] = f"{sum(same)}/{len(same)}"
        checks["rerun_identical"] = all(same)
    result["checks"] = checks
    result["passed"] = all(checks.values())
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-rerun", action="store_true")
    args = ap.parse_args()
    cfg, ofat, grids = load_config(), load_config("ofat.yaml"), load_config("grids_2d.yaml")
    df = load()
    summary = summarise(df)
    summary.to_csv(OUT / "summary.csv", index=False)
    feature_reuse(df).to_csv(OUT / "feature_reuse.csv", index=False)
    plot_ofat(summary, cfg, ofat)
    plot_grids(summary, cfg, ofat, grids)
    gate = check_gate(df, ofat, not args.no_rerun)
    (OUT / "gate.json").write_text(json.dumps(gate, indent=2))
    print(json.dumps(gate, indent=2))


if __name__ == "__main__":
    main()
