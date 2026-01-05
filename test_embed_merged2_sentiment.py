import math

import pytest

np = pytest.importorskip("numpy")

import embed_merged2


def test_minutes_sentiment_score_handles_minutes_labels(monkeypatch):
    label_probs = {"negative": 0.05, "neutral": 0.15, "positive": 0.8}

    monkeypatch.setattr(
        embed_merged2, "SENTIMENT_SCORE_MODE", "prob_weighted_average", raising=False
    )

    label, value, score = embed_merged2._compute_sentiment_score(label_probs)

    assert label == "positive"
    assert value == 1
    assert math.isclose(score, 0.8 / 0.95, rel_tol=1e-6)


def test_raw_sentiment_score_uses_pos_neg_difference(monkeypatch):
    label_probs = {"negative": 0.1, "neutral": 0.25, "positive": 0.6}

    monkeypatch.setattr(
        embed_merged2, "SENTIMENT_SCORE_MODE", "pos_neg_difference", raising=False
    )

    label, value, score = embed_merged2._compute_sentiment_score(label_probs)

    assert label == "positive"
    assert value == 1
    assert math.isclose(score, 0.6 - 0.1, rel_tol=1e-6)


def test_sentiment_score_handles_missing_probabilities():
    label, value, score = embed_merged2._compute_sentiment_score({})

    assert (label, value, score) == ("unknown", 0, 0.0)
