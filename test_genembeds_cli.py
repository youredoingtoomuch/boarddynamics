import sys
import types

# Stub heavy dependencies so argparse behavior can be tested without installing them.
def _install_stub(name: str, module: types.SimpleNamespace) -> None:
    sys.modules[name] = module


_install_stub(
    "numpy",
    types.SimpleNamespace(
        array=lambda *_, **__: [],
        zeros=lambda *_, **__: [],
        vstack=lambda *_, **__: [],
        ndarray=list,
        float32=float,
    ),
)
_install_stub(
    "pandas",
    types.SimpleNamespace(DataFrame=lambda *_, **__: None, Series=lambda *_, **__: None),
)
_install_stub("pyarrow", types.SimpleNamespace())
_install_stub("pacmap", types.SimpleNamespace(PaCMAP=type("PaCMAP", (), {"__init__": lambda self, *_, **__: None, "fit_transform": lambda self, *_: []})))


class _DummyKMeans:
    def __init__(self, *_, **__):
        pass

    def fit_predict(self, *_):
        return []


_install_stub("sklearn", types.SimpleNamespace(cluster=types.SimpleNamespace(KMeans=_DummyKMeans)))
_install_stub("sklearn.cluster", types.SimpleNamespace(KMeans=_DummyKMeans))


class _DummySentenceTransformer:
    def __init__(self, *_, **__):
        pass

    def encode(self, *_ , **__):
        return []


_install_stub(
    "sentence_transformers",
    types.SimpleNamespace(SentenceTransformer=_DummySentenceTransformer),
)

import genembeds


def test_parse_args_accepts_files_flag():
    args = genembeds.parse_args(["--files", "sample.json"])
    assert args.files == ["sample.json"]


def test_parse_args_merges_positional_and_flagged_files():
    args = genembeds.parse_args([
        "positional.json",
        "--files",
        "flagged.json",
        "positional.json",
    ])
    assert args.files == ["positional.json", "flagged.json"]
