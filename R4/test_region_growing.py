import unittest

import numpy as np

from region_growing import region_growing_classic, srg


class RegionGrowingTests(unittest.TestCase):
    def test_classic_threshold_leaves_outside_pixels_unlabeled(self):
        image = np.array([[0, 0, 9, 9]], dtype=np.uint8)
        labels = region_growing_classic(image, (0, 0), T=0)
        np.testing.assert_array_equal(labels, [[0, 0, -1, -1]])

    def test_classic_supports_multiple_seeds_and_both_orders(self):
        image = np.zeros((3, 4), dtype=np.uint8)
        seeds = [(0, 0), (0, 3)]
        for order in ("stack", "queue"):
            labels = region_growing_classic(image, seeds, T=0, order=order)
            self.assertEqual(set(np.unique(labels)), {0, 1})
            self.assertEqual(labels[0, 0], 0)
            self.assertEqual(labels[0, 3], 1)

    def test_srg_assigns_every_pixel_and_preserves_seed_count(self):
        image = np.array([[0, 1, 2], [0, 4, 8], [1, 6, 9]], dtype=np.uint8)
        seeds = [(0, 0), (2, 2)]
        labels, boundary = srg(image, seeds)
        self.assertTrue(np.all(labels >= 0))
        self.assertEqual(set(np.unique(labels)), {0, 1})
        self.assertEqual(labels[0, 0], 0)
        self.assertEqual(labels[2, 2], 1)
        self.assertEqual(boundary.dtype, np.dtype(bool))
        self.assertEqual(boundary.shape, image.shape)

    def test_srg_boundary_mask_marks_competing_frontier(self):
        labels, boundary = srg(np.zeros((1, 5)), [(0, 0), (0, 4)])
        self.assertTrue(np.all(labels >= 0))
        np.testing.assert_array_equal(boundary, [[False, False, True, False, False]])

    def test_tie_policies_are_repeatable_and_can_change_segmentation(self):
        image = np.zeros((3, 5), dtype=np.uint8)
        seeds = [(1, 0), (1, 4)]
        insertion, _ = srg(image, seeds, tie="insertion")
        raster, _ = srg(image, seeds, tie="raster")
        random_a, _ = srg(image, seeds, tie="random")
        random_b, _ = srg(image, seeds, tie="random")
        self.assertFalse(np.array_equal(insertion, raster))
        np.testing.assert_array_equal(random_a, random_b)

    def test_lazy_and_frozen_can_differ_on_a_smooth_gradient(self):
        image = np.array(
            [
                [0, 16, 33, 50, 68, 83, 100],
                [0, 16, 33, 50, 67, 83, 99],
                [0, 16, 33, 51, 67, 84, 100],
                [0, 16, 33, 51, 68, 84, 100],
                [0, 16, 34, 51, 69, 84, 100],
            ],
            dtype=np.uint8,
        )
        seeds = [(2, 0), (2, 6)]
        lazy, _ = srg(image, seeds, stale="lazy")
        frozen, _ = srg(image, seeds, stale="frozen")
        self.assertEqual(int(np.count_nonzero(lazy != frozen)), 2)

    def test_srg_supports_eight_connectivity_and_frozen_priority(self):
        image = np.array([[0, 1], [1, 0]], dtype=np.uint8)
        for stale in ("lazy", "frozen"):
            labels, _ = srg(image, [(0, 0), (1, 1)], connectivity=8, stale=stale)
            self.assertTrue(np.all(labels >= 0))
            self.assertEqual(set(np.unique(labels)), {0, 1})

    def test_invalid_inputs_are_reported(self):
        image = np.zeros((2, 2), dtype=np.uint8)
        with self.assertRaises(ValueError):
            region_growing_classic(image, (3, 0), T=1)
        with self.assertRaises(ValueError):
            region_growing_classic(image, (0, 0), T=-1)
        with self.assertRaises(ValueError):
            srg(image, [(0, 0), (0, 0)])
        with self.assertRaises(ValueError):
            srg(image, (0, 0), connectivity=6)


if __name__ == "__main__":
    unittest.main()
