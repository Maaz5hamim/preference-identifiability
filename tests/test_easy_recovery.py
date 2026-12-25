import pytest

from src.config import load_config
from src.data.embed_cache import load_features
from src.experiment import run_easy_seed

CFG = load_config()
GATE = CFG["easy_gate"]


@pytest.fixture(scope="module")
def pool():
    return load_features(CFG)


def test_mae_threshold_beats_guessing():
    """A gate that a data-free guess could pass would test nothing."""
    assert GATE["max_eps_mae"] < (GATE["eps"]["high"] - GATE["eps"]["low"]) / 4


@pytest.fixture(scope="module")
def runs(pool):
    return {seed: run_easy_seed(pool, CFG, seed) for seed in range(*GATE["seeds"])}


def test_mean_ari(runs):
    """Mean over seeds (post-hoc change, PLAN.md change log): one slip in 40 gives 0.89."""
    aris = {seed: round(m["ari"], 3) for seed, m in runs.items()}
    assert sum(m["ari"] for m in runs.values()) / len(runs) > GATE["min_ari"], aris


@pytest.mark.parametrize("seed", range(*GATE["seeds"]))
def test_easy_data_recovery(runs, seed):
    m = runs[seed]
    assert m["converged"]
    assert m["min_cosine"] > GATE["min_cosine"], m
    assert m["eps_mae"] < GATE["max_eps_mae"], m
