import numpy as np

from scripts.run_misspec import build_jobs, realised_rate, repeat_disagreement, signed_error
from src.config import load_config
from src.data.synthetic import generate
from src.sweep import base_setting, key_of, run_one

CFG, OFAT, SPEC = load_config(), load_config("ofat.yaml"), load_config("misspec.yaml")
POOL = np.random.default_rng(0).standard_normal((3000, 8))
BASE = base_setting(CFG, OFAT)


def test_jobs_cover_conditions_without_duplicates():
    jobs = build_jobs(CFG, OFAT, SPEC)
    keys = [(key_of(s), seed) for s, seed in jobs]
    assert len(keys) == len(set(keys))
    settings = {key_of(s): s for s, _ in jobs}.values()
    for opinion, drift in (("fixed", False), ("resampled", False), ("fixed", True)):
        got = {(s["labels_per_annotator"], s["repeat_fraction"]) for s in settings
               if s["opinion"] == opinion and s["drift"] == drift}
        assert got == {(n, r) for n in (60, 150) for r in SPEC["repeat_fraction"]}
    assert not any(s["drift"] and s["opinion"] == "resampled" for s in settings)


def test_conditions_share_ground_truth():
    a, b, c = (generate(POOL, {**BASE, "repeat_fraction": 0.25, **kw}, 5, 2.0)
               for kw in ({}, {"opinion": "resampled"}, {"drift": True}))
    for other in (b, c):
        for name in ("phi", "z", "w", "eps"):
            assert np.array_equal(getattr(a, name), getattr(other, name)), name


def test_realised_rate():
    eps = np.array([0.1, 0.45])
    s = {"drift": True, "labels_per_annotator": 101}
    real = realised_rate(eps, s)
    assert np.isclose(real[0], 0.1) and real[1] < 0.45     # capped late in the sequence
    assert np.array_equal(realised_rate(eps, {**s, "drift": False}), eps)


def test_repeat_disagreement_matches_identity():
    kw = dict(n_annotators=100, labels_per_annotator=400, repeat_fraction=0.5,
              eps={"type": "fixed", "value": 0.2})
    assert abs(repeat_disagreement(generate(POOL, {**BASE, **kw}, 1, 1.0)) - 0.32) < 0.01
    assert repeat_disagreement(generate(POOL, BASE, 1, 1.0)) is None


def test_hook_adds_metrics_and_changes_nothing_else():
    cfg = {**CFG, "model": {**CFG["model"], "restarts": 2, "max_iter": 50}}
    ofat = {**OFAT, "selection": {**OFAT["selection"], "k_values": [1, 2]}}
    s = {**BASE, "n_annotators": 8, "labels_per_annotator": 20}
    plain = run_one(POOL, cfg, ofat, s, 0)["rows"]
    hooked = run_one(POOL, cfg, ofat, s, 0, extra_eps=signed_error(s))["rows"]
    for a, b in zip(plain, hooked):
        assert {k: b[k] for k in a} == a
        assert ("eps_bias" in b) == ("eps_mae" in a)
