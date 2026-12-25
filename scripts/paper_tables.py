"""Generate the paper's tables from outputs/: `python -m scripts.paper_tables`."""
import json

import numpy as np
import pandas as pd

from src.config import ROOT

OUT = ROOT / "paper" / "tables"
FACTORS = ["labels_per_annotator", "n_annotators", "minority_share", "overlap", "separation",
           "repeat_fraction", "eps_mean", "decisiveness", "n_groups"]
BASE = dict(labels_per_annotator=60, n_annotators=40, minority_share=0.25, overlap=0.3,
            separation=0.5, repeat_fraction=0, eps_mean=0.15, decisiveness=0.8, n_groups=2)
NAMES = {"B1": "B1", "B2": "B2", "B3": "B3, pre-set $K$", "B3@paired": "B3, paired $K$",
         "B3@true_k": "B3, oracle $K$", "B4-K1": "B4-K1", "B4": "B4, pre-set $K$",
         "B4@paired": "B4, paired $K$", "B4@true_k": "B4, oracle $K$"}


def cell(summary, **changes):
    mask = np.ones(len(summary), bool)
    for column, value in {**BASE, **changes}.items():
        mask &= np.isclose(summary[column], value)
    return summary[mask].set_index("model")


def num(value, digits=3, signed=False):
    if pd.isna(value):
        return "--"
    text = f"{value:+.{digits}f}" if signed else f"{value:.{digits}f}"
    return f"${text}$" if text.startswith(("+", "-")) else text


def pm(row, metric, digits=3, signed=False):
    mean, half = row[f"{metric}_mean"], row[f"{metric}_ci95"]
    if pd.isna(mean):
        return "--"
    return f"{num(mean, digits, signed)}\\,{{\\scriptsize$\\pm${half:.{digits}f}}}"


def write(name, columns, header, rows):
    lines = [f"\\begin{{tabular}}{{{columns}}}", "\\toprule", header + r" \\", "\\midrule"]
    lines += [r if r.startswith("\\") else r + r" \\" for r in rows]
    lines += ["\\bottomrule", "\\end{tabular}"]
    (OUT / f"{name}.tex").write_text("\n".join(lines) + "\n")


def base_table(s):
    c = cell(s)
    rows = []
    for m, label in NAMES.items():
        r = c.loc[m]
        rows.append(" & ".join([label, pm(r, "ari", 2), pm(r, "eps_mae"),
                                pm(r, "minority_noise_bias", signed=True),
                                pm(r, "minority_acc_disagree", 2), pm(r, "nll"),
                                num(r["ece_mean"])]))
    rows.append("\\midrule")
    rows.append(f"No-data guess & -- & {num(c.loc['B4', 'prior_only_eps_mae_mean'])}"
                " & -- & -- & -- & --")
    write("base", "lcccccc", "Model & ARI & MAE$(\\hat\\epsilon)$ & Minority bias & "
          "Min.\\ acc.\\ (disagr.) & NLL & ECE", rows)


def recovery_table(s):
    two = s[s.n_groups == 2]
    rows = []
    for m in ["B3", "B3@paired", "B3@true_k", "B4-K1", "B4", "B4@paired", "B4@true_k"]:
        t = two[two.model == m]
        a = t.ari_mean >= 0.8
        e = t.eps_mae_mean <= 0.05
        r = t.minority_acc_disagree_mean >= 0.8
        has_eps = t.eps_mae_mean.notna().any()
        rows.append(f"{NAMES[m]} & {a.sum()} & {e.sum() if has_eps else '--'} & {r.sum()} & "
                    f"{(a & e & r).sum() if has_eps else '--'} & {len(t)}")
    write("recovery", "lccccc", "Model & ARI$\\ge$0.80 & MAE$\\le$0.05 & Acc.$\\ge$0.80 & "
          "All three & Settings", rows)


def spurious_table(s):
    rows = []
    for m_annotators in (40, 80):
        for n in (60, 150, 500):
            c = cell(s, n_groups=1, labels_per_annotator=n, n_annotators=m_annotators)
            counts = [f"{round(c.loc[m, 'spurious_mean'] * c.loc[m, 'n_seeds'])}/"
                      f"{int(c.loc[m, 'n_seeds'])}"
                      for m in ("B3", "B3@paired", "B4", "B4@paired")]
            rows.append(f"{m_annotators} & {n} & " + " & ".join(counts))
    write("spurious", "cccccc", "$M$ & Labels & B3 pre-set & B3 paired & B4 pre-set & B4 paired",
          rows)


def repeat_table():
    d = pd.read_csv(ROOT / "outputs/step4/summary.csv")
    d = d[(d.model == "B4@true_k") & np.isclose(d.decisiveness, 0.8)]
    rows = []
    for n in (60, 150):
        for condition in ("fixed", "resampled", "drift"):
            c = d[(d.labels_per_annotator == n) & (d.condition == condition)]
            c = c.sort_values("repeat_fraction")
            for metric, label, digits, signed in (("eps_bias", "bias", 3, True),
                                                  ("eps_mae", "MAE", 3, False),
                                                  ("ari", "ARI", 2, False)):
                values = " & ".join(num(v, digits, signed) for v in c[f"{metric}_mean"])
                rows.append(f"{n} & {condition} & {label} & {values}")
        if n == 60:
            rows.append("\\midrule")
    write("repeats", "cllcccc", "Labels & Condition & Metric & 0\\% & 10\\% & 25\\% & 50\\%", rows)


def prior_table():
    d = json.loads((ROOT / "outputs/step3/prior_mean_sensitivity.json").read_text())
    rows = []
    for n in (5, 60):
        for tag in ("0.1", "0.2", "0.3"):
            r = d[f"n={n} mean_{tag}"]
            rows.append(f"{n} & {tag} & {r['ari']:.2f} & {r['eps_mae']:.3f} & "
                        f"{num(r['minority_noise_bias'], signed=True)}")
    write("prior", "ccccc", "Labels & Prior mean & ARI & MAE$(\\hat\\epsilon)$ & Minority bias",
          rows)


def multipref_tables():
    s = pd.read_csv(ROOT / "outputs/step5/summary.csv")
    s = s[s.domain == "-"]
    models = [("base_rate", "Base rate (no features)", "binary"), ("B1", "B1", "binary"),
              ("B2", "B2", "binary"), ("B3", "B3, pre-set $K$", "binary"),
              ("B4-K1", "B4-K1", "binary"), ("B4", "B4, pre-set $K$", "binary"),
              ("B4@paired", "B4, paired $K$", "binary"),
              ("B4", "B4 + intercept$^\\dagger$", "intercept")]
    splits = ("within", "prompt", "annotator")

    def value(pool, variant, test, model, split, column="nll"):
        r = s[(s.pool == pool) & (s.variant == variant) & (s.test == test)
              & (s.model == model) & (s.split == split)]
        assert len(r) == 1, (pool, variant, test, model, split, len(r))
        return r.iloc[0][column]

    for pool in ("normal", "expert"):
        rows = []
        for model, label, variant in models:
            if pool == "expert" and variant == "intercept":
                continue                      # the intercept check ran on normal annotators only
            cells = [f"{value(pool, variant, 'all', model, sp):.4f}" for sp in splits]
            cells += [f"{value(pool, variant, 'all', model, 'within', c):.3f}"
                      for c in ("acc", "ece")]
            rows.append(f"{label} & " + " & ".join(cells))
        write(f"multipref_{pool}", "lccccc", "Model & Within & New prompts & New annotators & "
              "Acc. & ECE", rows)

    rows = []
    for variant, test, label in (("binary", "all", "binary / all"),
                                 ("binary", "strong", "binary / strong"),
                                 ("strong", "all", "strong-only / all"),
                                 ("strong", "strong", "strong-only / strong"),
                                 ("weighted", "all", "weighted / all"),
                                 ("weighted", "strong", "weighted / strong")):
        cells = [f"{value('normal', variant, test, m, 'within'):.4f}"
                 for m in ("base_rate", "B1", "B2", "B3", "B4")]
        rows.append(f"{label} & " + " & ".join(cells))
    write("sensitivity", "lccccc", "Train / test labels & Base & B1 & B2 & B3 & B4", rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    s = pd.read_csv(ROOT / "outputs/step3/summary.csv")
    base_table(s)
    recovery_table(s)
    spurious_table(s)
    repeat_table()
    prior_table()
    multipref_tables()
    print("wrote", sorted(p.name for p in OUT.glob("*.tex")))


if __name__ == "__main__":
    main()
