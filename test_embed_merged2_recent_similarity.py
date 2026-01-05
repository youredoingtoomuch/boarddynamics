import math

import pytest

pytest.importorskip("numpy")
import numpy as np

import embed_merged2


def test_compute_recent_similarity_ratio_uses_shared_window():
    mean_embeddings_by_pos = {
        0: np.array([1.0, 0.0]),
        1: np.array([0.0, 1.0]),
        2: np.array([1.0, 1.0]) / math.sqrt(2.0),
        3: np.array([1.0, 0.0]),
    }

    ratio = embed_merged2.compute_recent_similarity_ratio(3, mean_embeddings_by_pos)

    assert ratio == pytest.approx(math.sqrt(2.0))
