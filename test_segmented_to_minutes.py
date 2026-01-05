import importlib
import sys
import types

import pytest


def _install_requests_stub() -> None:
    if "requests" in sys.modules:
        return

    requests_stub = types.ModuleType("requests")
    exceptions_stub = types.ModuleType("requests.exceptions")
    for exc_name in ("ChunkedEncodingError", "ConnectionError", "ReadTimeout"):
        setattr(exceptions_stub, exc_name, type(exc_name, (Exception,), {}))

    requests_stub.exceptions = exceptions_stub
    requests_stub.post = lambda *args, **kwargs: (_ for _ in ()).throw(
        RuntimeError("Network access not available in tests")
    )

    sys.modules["requests"] = requests_stub
    sys.modules["requests.exceptions"] = exceptions_stub


_install_requests_stub()

segmented_to_minutes = importlib.import_module("segmented_to_minutes")
_chunk_for_annotation = segmented_to_minutes._chunk_for_annotation
_process_annotation = segmented_to_minutes._process_annotation


def test_chunk_for_annotation_copies_annotation_segment_idx():
    annotation = {
        "segment_idx": 7,
        "window_start": 0,
        "entries": [
            {"insert_index": 1, "entry": {"speaker": "A", "content": "alpha"}},
            {
                "insert_index": 2,
                "entry": {"speaker": "B", "content": "bravo", "segment_idx": 99},
            },
        ],
    }

    chunk, insert_indices = _chunk_for_annotation(annotation)

    assert insert_indices == [1, 2]
    assert chunk[0]["segment_idx"] == 7
    assert chunk[1]["segment_idx"] == 99


def test_process_annotation_propagates_segment_idx_to_minutes():
    annotation = {
        "base_file": "board.json",
        "window_start": 0,
        "segment_idx": 4,
        "entries": [
            {
                "insert_index": 1,
                "is_annotated": True,
                "entry": {"speaker": "A", "content": "alpha"},
            },
            {
                "insert_index": 2,
                "is_annotated": False,
                "entry": {"speaker": "B", "content": "bravo"},
            },
        ],
    }
    base_minutes = [
        {"speaker": "Prior", "minute": "Context minute"},
        {"speaker": "Prior2", "minute": "Context minute 2"},
    ]

    prepared = _process_annotation(
        annotation,
        base_file=annotation["base_file"],
        base_minutes=base_minutes,
        api_key="",
        dry_run=True,
    )

    assert len(prepared["minute_entries"]) == 2
    assert all(entry["segment_idx"] == 4 for entry in prepared["minute_entries"])
    assert prepared["minute_entries"][0]["transcript_entry"]["content"] == "alpha"
    assert prepared["minute_entries"][1]["transcript_entry"]["content"] == "bravo"
