"""Aggregate Step 4, check its gate, and draw the repeat curves and stress-test figures.

`python -m scripts.plot_misspec` (add --no-rerun to skip the determinism check).
"""
import argparse
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from scripts.plot_results import load as load_step3
from scripts.run_misspec import OUT, _init, _work, all_jobs
from src.config import ROOT, load_config
from src.sweep import base_setting, key_of

STEP3 = ROOT / "outputs" / "step3" / "results.jsonl"
# Pre-set K rule, paired K rule, and the oracle that is told K = 2.
KS = {"B4": "pre-set K", "B4@paired": "paired K", "B4@true_k": "oracle K=2"}
CELL = ["labels_per_annotator", "decisiveness", "repeat_fraction", "condition"]
METRICS = ["ari", "eps_bias", "eps_bias_realised", "eps_mae", "eps_mae_realised", "eps_hat_mean",
           "minority_noise_bias", "minority_acc_disagree", "majority_acc", "nll", "k_hat",
           "converged"]
PAIRED = ["ari", "eps_bias", "eps_mae", "minority_acc_disagree", "majority_acc"]


def read(path):
    return [json.loads(line) for line in path.open()]


def load():
    rows = []
    for r in read(OUT / "results.jsonl"):
        s = r["setting"]
        condition = "drift" if s["drift"] else s["opinion"]
        shared = {**{c: s[c] for c in CELL[:3]}, "condition": condition, "seed": r["seed"],
                  "repeat_disagreement": r["repeat_disagreement"],
                  "eps_true_mean": r["eps_true_mean"], "features_reused": r["features_reused"]}
        rows += [{**shared, **row} for row in r["rows"]]
    df = pd.DataFrame(rows).drop(columns="heldout_nll_by_k", errors="ignore")
    for c in ("converged", "k_hat"):
        df[c] = pd.to_numeric(df[c], errors="coerce").astype(float)
    return df


def half_width(values):
    v = values.dropna()
    n = len(v)
    return float(v.std() / np.sqrt(n) * student_t.ppf(0.975, n - 1)) if n > 1 else np.nan


def summarise(df):
    out = []
    for key, g in df.groupby(CELL + ["model"]):
        row = dict(zip(CELL + ["model"], key), n_seeds=len(g))
        for m in METRICS + ["repeat_disagreement", "eps_true_mean"]:
            row[f"{m}_mean"], row[f"{m}_ci95"] = g[m].mean(), half_width(g[m])
        out.append(row)
    return pd.DataFrame(out)


def paired_differences(df):
    """Condition minus the fixed-opinion control, seed by seed."""
    index = CELL[:3] + ["model", "seed"]
    control = df[df.condition == "fixed"].set_index(index)[PAIRED]
    out = []
    for condition in ("resampled", "drift"):
        other = df[df.condition == condition].set_index(index)[PAIRED]
        diff = other - control.loc[other.index]
        for key, g in diff.groupby(level=CELL[:3] + ["model"]):
            row = dict(zip(CELL[:3] + ["model"], key), condition=condition, n_seeds=len(g))
            for m in PAIRED:
                mean, half = g[m].mean(), half_width(g[m])
                row[f"{m}_diff"], row[f"{m}_ci95"] = mean, half
                row[f"{m}_reading"] = ("higher" if mean - half > 0 else
                                       "lower" if mean + half < 0 else
                                       "unclear" if np.isfinite(mean) else "n/a")
            out.append(row)
    return pd.DataFrame(out)


def plot_stress(summary, decisiveness):
    panels = [("eps_bias", "mean flip-rate error (signed)"), ("eps_mae", "flip-rate MAE"),
              ("ari", "ARI"), ("minority_acc_disagree", "minority acc. (disagreeing)")]
    main = summary[np.isclose(summary.decisiveness, decisiveness)]
    for n, block in main.groupby("labels_per_annotator"):
        fig, axes = plt.subplots(3, 4, figsize=(17, 10), sharex=True)
        for row, (model, label) in zip(axes, KS.items()):
            for ax, (metric, title) in zip(row, panels):
                for i, condition in enumerate(("fixed", "resampled", "drift")):
                    c = block[(block.model == model) & (block.condition == condition)]
                    ax.errorbar(c.repeat_fraction, c[f"{metric}_mean"], c[f"{metric}_ci95"],
                                color=f"C{i}", marker="o", capsize=2, label=condition)
                if metric == "eps_bias":
                    ax.axhline(0, color="0.6", lw=0.8)
                ax.set_title(f"{label}: {title}", fontsize=9)
        for ax in axes[-1]:
            ax.set_xlabel("repeat fraction")
        axes[0, 0].legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(OUT / f"stress_n{n}.png", dpi=120)
        plt.close(fig)

    res = summary[(summary.labels_per_annotator == 60) & (summary.model == "B4@true_k")
                  & summary.condition.isin(["fixed", "resampled"])]
    fig, axes = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
    for ax, (d, block) in zip(axes, res.groupby("decisiveness")):
        for condition, c in block.groupby("condition"):
            ax.errorbar(c.repeat_fraction, c.eps_bias_mean, c.eps_bias_ci95, marker="o",
                        capsize=2, label=condition)
        ax.axhline(0, color="0.6", lw=0.8)
        ax.set_title(f"oracle K=2, decisiveness {d}")
        ax.set_xlabel("repeat fraction")
    axes[0].set_ylabel("mean flip-rate error (signed)")
    axes[0].legend()
    fig.tight_layout()
    fig.savefig(OUT / "resampled_by_decisiveness.png", dpi=130)
    plt.close(fig)


def repeat_curves(cfg, ofat, grid):
    """Equal-budget curves from the Step 3 overlap x repeat runs (not rerun)."""
    base = base_setting(cfg, ofat)
    df = load_step3()
    sel = df.overlap.isin(grid["overlap"]) & df.repeat_fraction.isin(grid["repeat_fraction"])
    for c in ("labels_per_annotator", "n_annotators", "minority_share", "separation", "eps_mean",
              "decisiveness", "n_groups"):
        sel &= np.isclose(df[c], base["eps"]["mean"] if c == "eps_mean" else base[c])
    df = df[sel & df.model.isin(KS)].drop_duplicates(["overlap", "repeat_fraction", "model", "seed"])
    cells = df.groupby(["overlap", "repeat_fraction", "model"])
    metrics = ["ari", "eps_mae", "minority_acc_disagree", "nll"]
    out = cells[metrics].mean().add_suffix("_mean")
    out = out.join(cells[metrics].agg(half_width).add_suffix("_ci95"))
    out["n_seeds"] = cells.size()
    out["n_comparisons"] = cells.n_comparisons.first()
    out["features_reused"] = cells.features_reused.any()
    out = out.reset_index()
    fig, axes = plt.subplots(3, 4, figsize=(17, 10), sharex=True, sharey="col")
    for row, (model, label) in zip(axes, KS.items()):
        for ax, metric in zip(row, metrics):
            for overlap, c in out[out.model == model].groupby("overlap"):
                ax.errorbar(c.repeat_fraction, c[f"{metric}_mean"], c[f"{metric}_ci95"],
                            marker="o", capsize=2, label=f"overlap {overlap}")
            ax.set_title(f"{label}: {metric}", fontsize=9)
    for ax in axes[-1]:
        ax.set_xlabel("repeat fraction (equal total labels)")
    axes[0, 0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "repeat_curves.png", dpi=120)
    plt.close(fig)
    out.to_csv(OUT / "repeat_curves.csv", index=False)
    return out


def write_notes(curves, df, pool_size):
    lines = [
        "# Feature reuse and leakage notes (Step 4)", "",
        "Repeat curves are the Step 3 overlap x repeat runs (60 labels, 20 seeds), not rerun.", "",
        f"- Pool: {pool_size} usable MultiPref pairs.",
        f"- Curve cells with features drawn with replacement: {int(curves.features_reused.sum())} "
        f"of {len(curves)}; at most {int(curves.n_comparisons.max())} distinct comparisons.",
        f"- Stress-test runs with features drawn with replacement: "
        f"{int(df.features_reused.sum())} rows.",
        "- Test comparisons come from pool rows unused in training, so test NLL has no feature "
        "leakage in these cells.",
        "- Model selection for K: a held-out comparison is removed for one annotator, but the "
        "other annotator who shares it (the overlap fraction) keeps it in training. The held-out "
        "features and that other label are therefore seen during fitting, more so at high overlap.",
        "- Repeats of a held-out comparison are all held out together.",
        "- At equal budget, more repeats or more overlap means fewer distinct comparisons, so "
        "their effects are not separated from that loss.",
    ]
    (OUT / "leakage_notes.md").write_text("\n".join(lines) + "\n")


def check_gate(df, spec, rerun):
    gate, jobs = spec["gate"], all_jobs()
    stored = {(key_of(r["setting"]), r["seed"]): r for r in read(OUT / "results.jsonl")}
    expected = {(key_of(s), seed) for s, seed in jobs}
    b4 = df[df.model.str.startswith("B4")]
    missing = [c for c, rows in (("ari", df[df.model.str.startswith(("B3", "B4"))]),
                                 ("eps_bias", pd.concat([b4, df[df.model == "B2"]])),
                                 ("eps_mae", b4), ("majority_acc", df), ("nll", df))
               if not np.isfinite(rows[c].astype(float)).all()]
    step3 = {(key_of(r["setting"]), r["seed"]): r for r in read(STEP3)}
    shared = [k for k in stored if k in step3]
    same = 0
    for k in shared:
        new = {r["model"]: r for r in stored[k]["rows"]}
        same += all({f: new[r["model"]][f] for f in r} == r for r in step3[k]["rows"])
    frac = float(df.converged.dropna().mean())
    result = {"runs_expected": len(expected), "runs_stored": len(stored),
              "metrics_with_missing_values": missing, "converged_fraction": frac,
              "step3_runs_reproduced": f"{same}/{len(shared)}"}
    checks = {"all_runs_complete": expected == set(stored), "no_missing_metrics": not missing,
              "converged": frac >= gate["min_converged_fraction"],
              "matches_step3": bool(shared) and same == len(shared)}
    if rerun:
        _init()
        pick = np.random.default_rng(0).choice(len(jobs), gate["rerun_sample_identical"],
                                               replace=False)
        identical = [json.dumps(_work(jobs[i])["rows"], sort_keys=True) == json.dumps(
            stored[key_of(jobs[i][0]), jobs[i][1]]["rows"], sort_keys=True) for i in pick]
        result["rerun_identical"] = f"{sum(identical)}/{len(identical)}"
        checks["rerun_identical"] = all(identical)
    result["checks"] = checks
    result["passed"] = all(checks.values())
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--no-rerun", action="store_true")
    args = ap.parse_args()
    cfg, ofat, spec = load_config(), load_config("ofat.yaml"), load_config("misspec.yaml")
    grid = load_config("grids_2d.yaml")["overlap_x_repeat"]
    df = load()
    summary = summarise(df)
    summary.to_csv(OUT / "summary.csv", index=False)
    paired_differences(df).to_csv(OUT / "paired_differences.csv", index=False)
    plot_stress(summary, ofat["decisiveness"])
    curves = repeat_curves(cfg, ofat, grid)
    from src.data.embed_cache import load_features
    write_notes(curves, df, len(load_features(cfg)))
    gate = check_gate(df, spec, not args.no_rerun)
    (OUT / "gate.json").write_text(json.dumps(gate, indent=2))
    print(json.dumps(gate, indent=2))


if __name__ == "__main__":
    main()
