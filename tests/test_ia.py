import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.distance import cdist

from sko.IA import IA_TSP


class TestImmuneRanking(unittest.TestCase):
    def test_distance_blocks_include_all_neighbors(self):
        """Count neighbors across blocks, including duplicates in the combined population."""
        model = IA_TSP(func=lambda route: 1, n_dim=4, size_pop=4, T=0.5)
        model.Chrom = np.array([[0, 1, 2, 3], [1, 0, 2, 3], [3, 2, 1, 0], [2, 1, 0, 3]] * 2)
        model.Y = np.arange(1., 9.)
        affinity = 1 / model.Y
        # Each route has one identical partner. Hamming distance 0.5 is excluded.
        concentration = np.ones(8) / 3
        expected = (model.alpha * affinity / affinity.sum()
                    + (1 - model.alpha) * concentration / (concentration.sum() + 1e-5))

        with patch("sko.IA._DISTANCE_BLOCK_ELEMENTS", 24, create=True), \
                patch("sko.IA.spatial.distance.cdist", wraps=cdist) as distance:
            np.testing.assert_allclose(model.ranking(), expected)
        self.assertEqual([len(call[0][0]) for call in distance.call_args_list], [3, 3, 2])
