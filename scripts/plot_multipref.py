"""Tables, paired differences, figure and gate for Step 5.

python3 -m scripts.plot_multipref
"""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import t as student_t

from scripts import run_multipref as R
from src.config import ROOT, load_config

OUT = ROOT / "outputs" / "step5"
KEYS = ["pool", "split", "variant", "domain", "test"]
MAIN = ["base_rate", "B1", "B2", "B3", "B3@paired", "B4-K1", "B4", "B4@paired"]


def load():
    return [json.loads(line) for line in (OUT / "results.jsonl").open()]


def rows_frame(results):
    out = []
    for r in results:
        job = {**r["job"], "domain": r["job"]["domain"] or "-"}
        for row in r["rows"]:
            out.append({**job, **{k: v for k, v in row.items() if k != "inner_nll_by_k"}})
    return pd.DataFrame(out)


def annotator_frame(results):
    """Per-annotator held-out NLL per label: folds pooled within a repeat, repeats averaged."""
    out = []
    for r in results:
        job = {**r["job"], "domain": r["job"]["domain"] or "-"}
        for scope, models in r["per_annotator"].items():
            for model, table in models.items():
                for name, (total, n) in table.items():
                    out.append({**job, "test": scope, "model": model, "name": name,
                                "loss": total, "n": n})
    d = pd.DataFrame(out)
    d = d.groupby(KEYS + ["repeat", "model", "name"], as_index=False)[["loss", "n"]].sum()
    d["nll"] = d.loss / d.n
    return d.groupby(KEYS + ["model", "name"], as_index=False).nll.mean()


def summarise(rows, per):
    """Label-weighted NLL, accuracy and ECE over folds, plus the annotator-weighted NLL."""
    primary = rows[rows.predictor == np.where(rows.split == "annotator", "population", "known")]
    d = primary.copy()
    for col in ("nll", "acc", "ece"):
        d[col] = d[col] * d.n
    g = d.groupby(KEYS + ["model"])
    s = g[["nll", "acc", "ece", "n"]].sum()
    s = s.assign(nll=s.nll / s.n, acc=s.acc / s.n, ece=s.ece / s.n)
    s["mean_k"] = g.k.mean()
    s["implied_eps_mean"] = g.implied_eps_mean.mean()
    s["annotator_nll"] = per.groupby(KEYS + ["model"]).nll.mean()
    return s.reset_index()


def paired(per):
    """Model minus comparator, per annotator; negative favours the first."""
    wide = per.pivot_table(index=KEYS + ["name"], columns="model", values="nll")
    out = []
    pairs = [(m, c) for m in ("B4", "B4@paired") for c in
             ("base_rate", "B1", "B2", "B4-K1", "B3" if m == "B4" else "B3@paired")]
    pairs += [("B4-K1", "base_rate"), ("B4-K1", "B1"), ("B4@K2", "B4-K1"), ("B3@K2", "B3@K1")]
    for key, block in wide.groupby(level=KEYS):
        for model, other in pairs:
            diff = (block[model] - block[other]).dropna().to_numpy()
            mean = diff.mean()
            half = student_t.ppf(0.975, len(diff) - 1) * diff.std(ddof=1) / np.sqrt(len(diff))
            verdict = "better" if mean + half < 0 else "worse" if mean - half > 0 else "unclear"
            out.append({**dict(zip(KEYS, key)), "model": model, "versus": other,
                        "diff": mean, "ci95": half, "annotators": len(diff), "verdict": verdict})
    return pd.DataFrame(out)


def plot(summary, diffs):
    splits = ["within", "prompt", "annotator"]
    fig, axes = plt.subplots(2, 3, figsize=(12, 6.5), sharex="col")
    for col, split in enumerate(splits):
        for row, variant in enumerate(["binary", "intercept"]):
            ax = axes[row, col]
            d = diffs[(diffs.pool == "normal") & (diffs.split == split) & (diffs.domain == "-")
                      & (diffs.variant == variant) & (diffs.test == "all") & (diffs.model == "B4")]
            y = np.arange(len(d))
            ax.errorbar(d["diff"], y, xerr=d.ci95, fmt="o", color="#2a6f97", capsize=3)
            ax.axvline(0, color="grey", lw=1)
            ax.set_yticks(y, [f"vs {v}" for v in d.versus] if col == 0 else [""] * len(d))
            ax.set_title(f"{split} split, {'no intercept' if variant == 'binary' else variant}")
            ax.set_xlabel("B4 NLL minus comparator")
    fig.suptitle("89 normal annotators: per-annotator held-out NLL, 95% interval "
                 "(left of zero favours B4, pre-set K)")
    fig.tight_layout()
    fig.savefig(OUT / "paired_nll.png", dpi=150)
    plt.close(fig)


def gate(results, rows, mp):
    expected = {json.dumps(j, sort_keys=True) for j in R.build_jobs(mp)}
    got = [json.dumps(r["job"], sort_keys=True) for r in results]
    failures = json.loads((OUT / "failures.json").read_text())
    conv = rows.converged.dropna().astype(bool)
    missing = int(rows[["nll", "ece", "acc"]].isna().sum().sum())
    R.init_worker()
    corpus = R.STATE["corpus"]
    leaks = 0
    for r in results:
        lab, train, test = R.fold_inputs(corpus, mp, r["job"])
        leaks += int((train & test).any())
        if r["job"]["split"] == "prompt":
            leaks += bool(set(corpus.prompt_id[lab.comparison[train]])
                          & set(corpus.prompt_id[lab.comparison[test]]))
        if r["job"]["split"] == "annotator":
            leaks += bool(set(lab.annotator[train]) & set(lab.annotator[test]))
    pick = np.random.default_rng(0).choice(len(results), mp["gate"]["rerun_sample"], replace=False)
    identical = 0
    for i in pick:
        again = json.loads(json.dumps(R.run_job(results[i]["job"])))
        identical += again["rows"] == results[i]["rows"]
    out = {"jobs": len(results), "expected": len(expected),
           "all_runs_complete": set(got) == expected and len(got) == len(expected),
           "failures": len(failures), "missing_metrics": missing,
           "converged_fraction": float(conv.mean()), "split_violations": int(leaks),
           "rerun_identical": f"{identical}/{len(pick)}"}
    out["passed"] = bool(out["all_runs_complete"] and not failures and not missing and not leaks
                         and out["converged_fraction"] >= mp["gate"]["min_converged_fraction"]
                         and identical == len(pick))
    return out


def main():
    mp = load_config("multipref.yaml")
    results = load()
    rows, per = rows_frame(results), annotator_frame(results)
    summary, diffs = summarise(rows, per), paired(per)
    summary.to_csv(OUT / "summary.csv", index=False)
    diffs.to_csv(OUT / "paired_differences.csv", index=False)

    # Personalised versus population prediction, and comparisons shared with training.
    known = rows[(rows.split != "annotator") & (rows.domain == "-") & (rows.test == "all")]
    cols = ["pool", "split", "variant", "model", "predictor"]
    known.groupby(cols).nll.mean().unstack().to_csv(OUT / "personalisation.csv")
    shared = rows[(rows.domain == "-") & (rows.test == "all") &
                  (rows.predictor == np.where(rows.split == "annotator", "population", "known"))]
    shared.groupby(cols[:4])[["n", "n_comparison_in_train", "nll_comparison_in_train",
                              "nll_comparison_unseen"]].mean().to_csv(OUT / "shared_comparisons.csv")
    chosen = rows[rows.model.isin(["B3", "B3@paired", "B4", "B4@paired"]) & (rows.test == "all")]
    chosen = chosen.drop_duplicates(cols[:4] + ["domain", "repeat", "fold"])
    chosen.groupby(["pool", "split", "variant", "domain", "model", "k"]).size().unstack(
        fill_value=0).to_csv(OUT / "chosen_k.csv")
    plot(summary, diffs)

    report = gate(results, rows, mp)
    (OUT / "gate.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))

    pd.set_option("display.width", 200)
    show = summary[(summary.domain == "-") & summary.model.isin(MAIN)]
    print(show[show.pool == "normal"].pivot_table(index=["variant", "test", "model"],
                                                  columns="split", values="nll").round(4))
    print(show[(show.test == "all")].pivot_table(index=["pool", "variant", "model"],
          columns="split", values=["acc", "ece", "mean_k", "implied_eps_mean"]).round(3).T.to_string())
    d = diffs[(diffs.test == "all") & (diffs.domain == "-") & diffs.variant.isin(
        ["binary", "intercept"])]
    print(d.round(4).drop(columns=["domain", "test"]).to_string(index=False))
    dc = summary[(summary.domain != "-") & (summary.test == "all") & summary.model.isin(MAIN)]
    print(dc.pivot_table(index=["pool", "model"], columns="domain", values="nll").round(4))
    d = diffs[(diffs.domain != "-") & (diffs.test == "all") & (diffs.model == "B4")]
    print(d.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
