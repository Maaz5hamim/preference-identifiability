import numpy as np

from src.data.splits import comparison_disjoint_split
from src.data.synthetic import EPS_MAX, generate, rate_profile
from src.config import load_config


def test_linear_profile_is_the_step4_drift():
    old = np.minimum(0.2 * np.linspace(0.5, 1.5, 60), EPS_MAX)
    assert np.array_equal(rate_profile(0.2, 60, True), old)


def test_profiles_and_matched_controls():
    late = rate_profile(0.1, 100, "late")
    assert np.allclose(late[:70], 0.1) and np.allclose(late[70:], 0.3)
    assert rate_profile(0.3, 10, "ramp").max() == EPS_MAX
    for kind in ("late", "ramp"):
        matched = rate_profile(0.1, 100, f"{kind}_matched")
        assert np.ptp(matched) == 0
        assert np.isclose(matched[0], rate_profile(0.1, 100, kind).mean())


def test_comparison_disjoint_split_shares_no_comparison():
    cfg = load_config()["synthetic"]
    pool = np.random.default_rng(0).standard_normal((5000, 4))
    data = generate(pool, cfg, 1, 2.0)
    train, held = comparison_disjoint_split(data, 0.2, 1)
    assert not set(train.comparison) & set(held.comparison)
    assert len(train.y) + len(held.y) == len(data.y)
