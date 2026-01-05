import json
import sys
import types
from pathlib import Path

import pandas as pd


def _install_stub(name: str, module: types.SimpleNamespace) -> None:
    sys.modules[name] = module


_install_stub(
    "sentence_transformers",
    types.SimpleNamespace(SentenceTransformer=type("SentenceTransformer", (), {})),
)
_install_stub("xgboost", types.SimpleNamespace(XGBClassifier=type("XGBClassifier", (), {})))
_install_stub("joblib", types.SimpleNamespace(dump=lambda *_, **__: None, load=lambda *_, **__: None))


class _DummyLabelEncoder:
    def fit(self, *_, **__):
        return self

    def transform(self, *_, **__):
        return []

    def fit_transform(self, *_, **__):
        return []

    def inverse_transform(self, *_, **__):
        return []


sklearn_stub = types.SimpleNamespace()
sklearn_metrics = types.SimpleNamespace(
    accuracy_score=lambda *_, **__: None, classification_report=lambda *_, **__: None
)
sklearn_model_selection = types.SimpleNamespace(
    train_test_split=lambda *_, **__: (None, None, None, None)
)
sklearn_preprocessing = types.SimpleNamespace(LabelEncoder=_DummyLabelEncoder)
sklearn_linear_model = types.SimpleNamespace(
    LogisticRegression=type("LogisticRegression", (), {})
)

sys.modules["sklearn"] = sklearn_stub
sys.modules["sklearn.metrics"] = sklearn_metrics
sys.modules["sklearn.model_selection"] = sklearn_model_selection
sys.modules["sklearn.preprocessing"] = sklearn_preprocessing
sys.modules["sklearn.linear_model"] = sklearn_linear_model
sklearn_stub.metrics = sklearn_metrics
sklearn_stub.model_selection = sklearn_model_selection
sklearn_stub.preprocessing = sklearn_preprocessing
sklearn_stub.linear_model = sklearn_linear_model


import genclassifierpairs


def test_filter_training_rows_missing_addressed_previous_keeps_rows():
    df_full = pd.DataFrame(
        {
            "target_sentiment": ["positive", "neutral", None],
            "text": ["a", "b", "c"],
        }
    )

    df_labeled, excluded_neutral, excluded_addressed, addressed_filter_applied = (
        genclassifierpairs.filter_training_rows(df_full)
    )

    assert excluded_neutral == 1
    assert excluded_addressed == 0
    assert addressed_filter_applied is False
    assert list(df_labeled["target_sentiment"]) == ["positive"]


def test_load_legal_sentiment_dimensions_threshold(tmp_path: Path):
    report_path = tmp_path / "sentiment_embedding_stats_report.json"
    report_path.write_text(
        json.dumps(
            {
                "positive_negative_signed_distance_products": [
                    {"dimension": "emb_0", "product": 0.1},
                    {"dimension": "emb_1", "product": 0.04},
                    {"dimension": "emb_2", "product": float("nan")},
                    {"dimension": "emb_3", "product": 0.06},
                ]
            }
        )
    )

    dims = genclassifierpairs.load_legal_sentiment_dimensions(
        report_path=report_path, threshold=0.05
    )

    assert dims == {"emb_0", "emb_3"}


def test_select_embedding_columns_filters_allowed_dimensions():
    df = pd.DataFrame({"emb_0": [1.0], "emb_1": [2.0], "other": [3.0]})

    cols = genclassifierpairs.select_embedding_columns(df, {"emb_1"}, threshold=0.05)

    assert cols == ["emb_1"]
