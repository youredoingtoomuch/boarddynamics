import sys
import types

import numpy as np

matplotlib_stub = types.ModuleType("matplotlib")
pyplot_stub = types.ModuleType("matplotlib.pyplot")
matplotlib_stub.pyplot = pyplot_stub
sys.modules.setdefault("matplotlib", matplotlib_stub)
sys.modules.setdefault("matplotlib.pyplot", pyplot_stub)

sys.modules.setdefault(
    "sentence_transformers",
    types.SimpleNamespace(SentenceTransformer=type("SentenceTransformer", (), {})),
)

import wfstest


class _DummyClassifier:
    def __init__(self, probs):
        self.probs = np.asarray(probs)
        self.seen_shape = None

    def predict_proba(self, features):
        self.seen_shape = features.shape
        return self.probs


class _FeatureNameClassifier(_DummyClassifier):
    def __init__(self, probs, feature_names):
        super().__init__(probs)
        self.feature_names_in_ = np.asarray(feature_names)


def test_prepare_followup_features_selects_allowed_indices():
    embedding = np.arange(6)

    features = wfstest.prepare_followup_features(
        embedding, allowed_indices=[1, 3, 5]
    )

    assert features.shape == (1, 3)
    assert features.tolist() == [[1, 3, 5]]


def test_predict_pair_score_uses_filtered_dimensions():
    clf = _DummyClassifier([[0.1, 0.2, 0.7]])

    label, score = wfstest._predict_pair_score(
        None,
        np.arange(5),
        clf,
        ["negative", "neutral", "positive"],
        allowed_indices=[0, 2],
    )

    assert label == "positive"
    assert np.isclose(score, 0.6)
    assert clf.seen_shape == (1, 2)


def test_resolve_embedding_indices_prefers_feature_names():
    clf = _FeatureNameClassifier([[0.2, 0.8]], ["emb_3", b"emb_1", "ignored"])

    indices = wfstest.resolve_embedding_indices(
        6, {"emb_0", "emb_2"}, model=clf
    )

    assert indices == [3, 1]
