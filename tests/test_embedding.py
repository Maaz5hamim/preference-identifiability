"""Chunked pooling must truncate nothing and agree with the library on short text."""
import numpy as np
import pytest

from src.config import load_config
from src.data.embed_cache import embed_texts, pca_features

E = load_config()["embedding"]


@pytest.fixture(scope="module")
def model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(E["model"], revision=E["model_revision"], device="cpu")


def test_short_text_matches_library(model):
    texts = ["How do I bowl a split?", "Aim at one pin so it slides into the other."]
    ours, counts = embed_texts(model, texts, E["max_word_pieces"])
    assert (counts == 1).all()
    assert np.allclose(ours, model.encode(texts, normalize_embeddings=True), atol=1e-5)


def test_long_text_keeps_the_tail(model):
    head = "bowling " * 600
    ours, counts = embed_texts(model, [head, head + "dinosaur cat " * 300], E["max_word_pieces"])
    assert counts[0] > 1 and counts[1] > counts[0]
    assert np.abs(ours[0] - ours[1]).max() > 1e-2


def test_empty_text(model):
    ours, counts = embed_texts(model, [""], E["max_word_pieces"])
    assert counts[0] == 1 and np.isfinite(ours).all()


def test_pca_features_are_antisymmetric_and_scaled():
    rng = np.random.default_rng(0)
    a, b = rng.standard_normal((2, 200, 16))
    phi = pca_features(a, b, 4)
    assert phi.shape == (200, 4)
    assert np.isclose(np.mean(phi ** 2), 1)
    assert np.allclose(phi, -pca_features(b, a, 4))
