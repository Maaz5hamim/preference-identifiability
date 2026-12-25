"""Print-size versions of the paper figures, drawn from the result tables in outputs/.

python3 -m scripts.paper_figures
"""
import shutil

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.paper_tables import cell
from src.config import ROOT

OUT = ROOT / "outputs" / "paper_figures"
WIDTH = 5.5                                     # text width in inches: fonts print at size
MODELS = [("B1", "B1", "C0", "v"), ("B2", "B2", "C1", "s"), ("B3", "B3 pre-set", "C2", "^"),
          ("B4-K1", "B4-K1", "C3", "x"), ("B4", "B4 pre-set", "C4", "o"),
          ("B4@true_k", "B4 oracle $K$", "C5", "D")]
RULES = [("B4", "Pre-set $K$"), ("B4@paired", "Paired $K$"), ("B4@true_k", "Oracle $K=2$")]
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def heatmaps(s, name, a, a_values, a_label, b, b_values, b_label):
    panels = [("B4", "ari", "ARI, B4 pre-set $K$"), ("B4@true_k", "ari", "ARI, B4 oracle $K$"),
              ("B4", "eps_mae", "Flip-rate MAE, B4 pre-set $K$"),
              ("B4", "minority_acc_disagree", "Minority acc. (disagr.), B4 pre-set $K$")]
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 0.42 * len(a_values) * 2 + 1.3))
    for ax, (model, metric, title) in zip(axes.flat, panels):
        z = np.empty((len(a_values), len(b_values)))
        half, reused = z.copy(), np.zeros(z.shape, bool)
        for i, x in enumerate(a_values):
            for j, y in enumerate(b_values):
                extra = {"n_annotators": 80} if (b, y) == ("minority_share", 0.05) else {}
                c = cell(s, **{a: x, b: y}, **extra).loc[model]
                z[i, j], half[i, j] = c[f"{metric}_mean"], c[f"{metric}_ci95"]
                reused[i, j] = bool(c.features_reused)
        low = metric == "eps_mae"
        ax.imshow(z, origin="lower", aspect="auto", cmap="Blues_r" if low else "Blues",
                  **({} if low else {"vmin": 0, "vmax": 1}))
        lo, hi = (np.nanmin(z), np.nanmax(z)) if low else (0, 1)
        for i in range(len(a_values)):
            for j in range(len(b_values)):
                dark = (z[i, j] - lo) / max(hi - lo, 1e-9)
                dark = 1 - dark if low else dark
                digits = 3 if low else 2
                ax.text(j, i, f"{z[i, j]:.{digits}f}{'*' if reused[i, j] else ''}\n"
                        f"±{half[i, j]:.{digits}f}", ha="center", va="center", fontsize=6.5,
                        color="white" if dark > 0.55 else "black")
        ax.set_xticks(range(len(b_values)), b_values)
        ax.set_yticks(range(len(a_values)), a_values)
        ax.set_title(title)
        ax.set_xlabel(b_label)
        ax.set_ylabel(a_label)
    fig.tight_layout()
    save(fig, name)


def ofat(s, name, factor, values, label, log=False):
    panels = [("ari", "ARI"), ("eps_mae", "Flip-rate MAE"),
              ("minority_acc_disagree", "Minority acc. (disagreeing)"), ("nll", "Test NLL")]
    fig, axes = plt.subplots(2, 2, figsize=(WIDTH, 4.0))
    for ax, (metric, title) in zip(axes.flat, panels):
        for model, text, color, marker in MODELS:
            rows = [cell(s, **{factor: x}, **({"n_annotators": 80} if (factor, x) ==
                         ("minority_share", 0.05) else {})).loc[model] for x in values]
            y = [r[f"{metric}_mean"] for r in rows]
            if not np.isfinite(y).any():
                continue
            ax.errorbar(values, y, [r[f"{metric}_ci95"] for r in rows], label=text, color=color,
                        marker=marker, ms=3, lw=1, capsize=1.5)
        if log:
            ax.set_xscale("log")
            ax.set_xticks(values, values)
        ax.set_title(title)
        ax.set_xlabel(label)
    handles = {}
    for ax in axes.flat:
        for h, text in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(text, h)
    fig.tight_layout()
    fig.legend(handles.values(), handles.keys(), loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 0.01), frameon=False)
    save(fig, name)


def rule_grid(data, name, metrics, series, column, labels):
    """Rows are metrics, columns are the three K rules."""
    fig, axes = plt.subplots(len(metrics), 3, figsize=(WIDTH, 1.6 * len(metrics)),
                             sharex=True, sharey="row")
    for j, (model, rule) in enumerate(RULES):
        axes[0, j].set_title(rule)
        axes[-1, j].set_xlabel("repeat fraction")
        for i, (metric, title) in enumerate(metrics):
            for k, (value, text) in enumerate(zip(series, labels)):
                c = data[(data.model == model) & (data[column] == value)]
                c = c.sort_values("repeat_fraction")
                axes[i, j].errorbar(c.repeat_fraction, c[f"{metric}_mean"], c[f"{metric}_ci95"],
                                    label=text, color=f"C{k}", marker="os^"[k], ms=3, lw=1,
                                    capsize=1.5)
            if metric == "eps_bias":
                axes[i, j].axhline(0, color="0.6", lw=0.7)
            if j == 0:
                axes[i, j].set_ylabel(title)
    fig.tight_layout()
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3,
               bbox_to_anchor=(0.5, 0.005), frameon=False)
    save(fig, name)


def decisiveness(stress):
    """Signed flip-rate error of oracle-K B4, fixed versus resampled opinions, 60 labels."""
    d = stress[(stress.labels_per_annotator == 60) & (stress.model == "B4@true_k")]
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.0), sharey=True)
    for ax, value in zip(axes, [0.7, 0.8, 0.9]):
        for condition, color, marker in (("fixed", "C0", "o"), ("resampled", "C1", "s")):
            c = d[np.isclose(d.decisiveness, value) & (d.condition == condition)]
            c = c.sort_values("repeat_fraction")
            ax.errorbar(c.repeat_fraction, c.eps_bias_mean, c.eps_bias_ci95, label=condition,
                        color=color, marker=marker, ms=3, lw=1, capsize=1.5)
        ax.axhline(0, color="0.6", lw=0.7)
        ax.set_title(f"decisiveness {value}")
        ax.set_xlabel("repeat fraction")
    axes[0].set_ylabel("signed flip-rate error")
    axes[0].legend(frameon=False)
    fig.tight_layout()
    save(fig, "resampled_by_decisiveness")


def paired_nll():
    """MultiPref: B4 (pre-set K) minus each comparator, per annotator."""
    d = pd.read_csv(ROOT / "outputs/step5/paired_differences.csv")
    d = d[(d.pool == "normal") & (d.domain == "-") & (d.test == "all") & (d.model == "B4")]
    order = ["base_rate", "B1", "B2", "B3", "B4-K1"]
    names = ["base rate", "B1", "B2", "B3", "B4-K1"]
    splits = [("within", "within annotator"), ("prompt", "new prompts"),
              ("annotator", "new annotators")]
    fig, axes = plt.subplots(2, 3, figsize=(WIDTH, 3.6), sharex=True, sharey=True)
    for row, (variant, text) in enumerate([("binary", "no intercept"),
                                           ("intercept", "intercept (post hoc)")]):
        for ax, (split, title) in zip(axes[row], splits):
            c = d[(d.variant == variant) & (d.split == split)].set_index("versus").loc[order]
            ax.errorbar(c["diff"], range(len(order)), xerr=c.ci95, fmt="o", ms=3, capsize=2)
            ax.axvline(0, color="0.6", lw=0.7)
            ax.set_yticks(range(len(order)), names)
            ax.set_title(f"{title}\n{text}")
            ax.tick_params(axis="x", labelrotation=45)
    fig.supxlabel("B4 NLL minus comparator (left of zero favours B4)", fontsize=8)
    fig.tight_layout()
    save(fig, "paired_nll")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    s = pd.read_csv(ROOT / "outputs/step3/summary.csv")
    labels = [5, 15, 60, 150, 500]
    heatmaps(s, "grid_labels_x_minority", "labels_per_annotator", labels, "labels/annotator",
             "minority_share", [0.05, 0.10, 0.25, 0.40], "minority share")
    heatmaps(s, "grid_noise_x_separation", "eps_mean", [0.05, 0.15, 0.30], "mean $\\epsilon$",
             "separation", [0.2, 0.5, 0.85], "group separation")
    heatmaps(s, "grid_overlap_x_repeat", "overlap", [0.1, 0.3, 0.6], "overlap",
             "repeat_fraction", [0.0, 0.1, 0.25, 0.5], "repeat fraction")
    ofat(s, "ofat_labels", "labels_per_annotator", labels, "labels per annotator", log=True)
    ofat(s, "ofat_separation", "separation", [0.2, 0.5, 0.85], "group separation")
    ofat(s, "ofat_eps_mean", "eps_mean", [0.05, 0.15, 0.3], "mean reporting error")
    ofat(s, "ofat_minority", "minority_share", [0.05, 0.1, 0.25, 0.4], "minority share")
    ofat(s, "ofat_decisiveness", "decisiveness", [0.7, 0.8, 0.9], "decisiveness")
    ofat(s, "ofat_overlap", "overlap", [0.1, 0.3, 0.6], "overlap")

    curves = pd.read_csv(ROOT / "outputs/step4/repeat_curves.csv")
    rule_grid(curves, "repeat_curves", [("ari", "ARI"), ("eps_mae", "flip-rate MAE"),
              ("minority_acc_disagree", "minority acc."), ("nll", "test NLL")], [0.1, 0.3, 0.6],
              "overlap",
              ["overlap 0.1", "overlap 0.3", "overlap 0.6"])
    stress = pd.read_csv(ROOT / "outputs/step4/summary.csv")
    decisiveness(stress)
    paired_nll()
    stress = stress[np.isclose(stress.decisiveness, 0.8)]
    for n in (60, 150):
        rule_grid(stress[stress.labels_per_annotator == n], f"stress_n{n}",
                  [("eps_bias", "signed flip-rate error"), ("eps_mae", "flip-rate MAE"),
                   ("ari", "ARI"), ("minority_acc_disagree", "minority acc.")],
                  ["fixed", "resampled", "drift"], "condition",
                  ["fixed", "resampled", "linear drift"])
    # The paper keeps its own copies so that paper/ compiles on its own (e.g. on Overleaf).
    (ROOT / "paper" / "figures").mkdir(exist_ok=True)
    for f in OUT.glob("*.pdf"):
        shutil.copy(f, ROOT / "paper" / "figures" / f.name)
    print("wrote", sorted(p.name for p in OUT.glob("*.pdf")))


if __name__ == "__main__":
    main()
