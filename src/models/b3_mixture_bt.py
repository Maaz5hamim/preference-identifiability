"""B3: mixture of BT models over annotator groups, without reporting errors."""
from src.models import b4_joint_em


def fit(phi, annotator, comparison, y, n_annotators, n_groups, **kwargs):
    """Every label, repeats included, is an independent Bernoulli(sigmoid(w_g . phi))."""
    return b4_joint_em.fit(phi, annotator, comparison, y, n_annotators, n_groups,
                           noise=False, **kwargs)
