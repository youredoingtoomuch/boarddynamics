import pytest

pytest.importorskip("numpy")

import embed_merged2


def test_resolve_and_set_entry_index_autofills_null_value():
    entry = {"minute": "text", "index": None}

    entry_idx_value, entry_idx = embed_merged2._resolve_and_set_entry_index(entry, 0)

    assert entry_idx_value == 0
    assert entry_idx == 0
    assert entry["index"] == 0


def test_resolve_and_set_entry_index_preserves_existing_numeric():
    entry = {"minute": "text", "index": 3}

    entry_idx_value, entry_idx = embed_merged2._resolve_and_set_entry_index(entry, 1)

    assert entry_idx_value == 3
    assert entry_idx == 3
    assert entry["index"] == 3
