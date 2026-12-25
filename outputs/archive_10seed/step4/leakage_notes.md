# Feature reuse and leakage notes (Step 4)

Repeat curves are the Step 3 overlap x repeat runs (60 labels, 20 seeds), not rerun.

- Pool: 10457 usable MultiPref pairs.
- Curve cells with features drawn with replacement: 0 of 36; at most 2182 distinct comparisons.
- Stress-test runs with features drawn with replacement: 0 rows.
- Test comparisons come from pool rows unused in training, so test NLL has no feature leakage in these cells.
- Model selection for K: a held-out comparison is removed for one annotator, but the other annotator who shares it (the overlap fraction) keeps it in training. The held-out features and that other label are therefore seen during fitting, more so at high overlap.
- Repeats of a held-out comparison are all held out together.
- At equal budget, more repeats or more overlap means fewer distinct comparisons, so their effects are not separated from that loss.
