import pytest

pytest.importorskip("numpy")

import embed_merged2


def test_neighbor_passages_prefer_sequential_index_over_entry_idx():
    entries = [
        {"index": idx, "entry_idx": 100 + idx, "content": f"line {idx}"}
        for idx in range(5)
    ]

    passages = embed_merged2._extract_neighbor_passages(entries, pos=2, text_field="content")

    before_idxs = [neighbor["entry_idx"] for neighbor in passages["before"]]
    after_idxs = [neighbor["entry_idx"] for neighbor in passages["after"]]

    assert before_idxs == [1, 0]
    assert after_idxs == [3, 4]
