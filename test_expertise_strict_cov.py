import importlib
import sys
import types

import pytest


def _install_stub_module(monkeypatch, name: str, attrs: dict | None = None):
    module = types.ModuleType(name)
    for key, value in (attrs or {}).items():
        setattr(module, key, value)
    monkeypatch.setitem(sys.modules, name, module)


@pytest.fixture(autouse=True)
def stub_heavy_dependencies(monkeypatch):
    numpy_stub_attrs = {
        "ndarray": type("ndarray", (), {}),
        "linalg": types.SimpleNamespace(norm=lambda arr, axis=None, keepdims=False: arr),
        "vstack": lambda arrays: arrays,
        "where": lambda condition, x, y: y,
        "zeros": lambda shape, dtype=None: shape,
    }
    _install_stub_module(monkeypatch, "numpy", numpy_stub_attrs)
    _install_stub_module(monkeypatch, "pandas")
    _install_stub_module(monkeypatch, "joblib")
    _install_stub_module(monkeypatch, "sentence_transformers", {"SentenceTransformer": object})


def test_strict_coverage_tracks_first_speaker(monkeypatch):
    """Strict DBpedia coverage should drop when another speaker used the label first."""

    embed = importlib.import_module("embed")

    def fake_match(text):
        lower = text.lower()
        if "acme" in lower:
            # Two-word label so proportion is clear against four total tokens
            return 4, [("acme corp", 2)]
        return 0, []

    monkeypatch.setattr(embed, "_dbpedia_match_token_counts", fake_match)

    entries = [
        {"speaker": "Alice", "content": "Discussing ACME Corp bonds"},
        {"speaker": "Bob", "content": "Following up on ACME Corp bonds"},
    ]

    _, _, coverages, strict_coverages = embed.compute_expertise_tokens(entries)

    assert coverages[0] > 0
    assert coverages[1] > 0
    # Alice introduces the label, so Bob should not receive strict credit.
    assert strict_coverages[0] == coverages[0]
    assert strict_coverages[1] < coverages[1]
