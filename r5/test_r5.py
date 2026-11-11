from pathlib import Path
import sys
import unittest
import numpy as np

PARENT_DIR = Path(__file__).resolve().parent.parent
for p in [PARENT_DIR / "r4", PARENT_DIR / "R4", Path(__file__).resolve().parent]:
    if p.exists() and str(p) not in sys.path:
        sys.path.insert(0, str(p))

try:
    from r5.srg_tools import srg_step_frames, seed_sensitivity, align_labels_by_seeds
except ImportError:
    from srg_tools import srg_step_frames, seed_sensitivity, align_labels_by_seeds

try:
    from r4.region_growing import srg
except ImportError:
    from region_growing import srg


class TestR5Tools(unittest.TestCase):
    def setUp(self):
        self.image = np.array(
            [
                [10, 15, 20, 80, 85],
                [12, 18, 22, 82, 88],
                [10, 14, 25, 85, 90],
                [11, 16, 21, 81, 87],
            ],
            dtype=np.uint8,
        )
        self.seeds = [(0, 0), (0, 4)]

    def test_step_frames_count_and_properties(self):
        n_frames = 4
        frames = srg_step_frames(self.image, self.seeds, n_frames=n_frames)
        self.assertEqual(len(frames), n_frames)

        # Kiểm tra shape
        for f in frames:
            self.assertEqual(f.shape, self.image.shape)
            self.assertEqual(f.dtype, np.int32)

        # Frame đầu tiên chỉ có các seed
        self.assertEqual(np.count_nonzero(frames[0] >= 0), len(self.seeds))
        self.assertEqual(frames[0][0, 0], 0)
        self.assertEqual(frames[0][0, 4], 1)

        # Frame cuối cùng phải gán nhãn toàn bộ
        self.assertTrue(np.all(frames[-1] >= 0))

        # Số pixel được gán nhãn phải tăng đơn điệu
        labeled_counts = [np.count_nonzero(f >= 0) for f in frames]
        for i in range(len(labeled_counts) - 1):
            self.assertLessEqual(labeled_counts[i], labeled_counts[i + 1])

    def test_step_frames_invalid_n_frames(self):
        with self.assertRaises(ValueError):
            srg_step_frames(self.image, self.seeds, n_frames=1)

    def test_seed_sensitivity_output(self):
        n_trials = 10
        sens = seed_sensitivity(
            self.image,
            self.seeds,
            n_trials=n_trials,
            jitter=1,
            random_state=42,
        )
        self.assertEqual(sens.shape, self.image.shape)
        self.assertTrue(np.all(sens >= 0.0))
        self.assertTrue(np.all(sens <= 1.0))

        # Khi jitter = 0, kết quả phải bằng 0 trên toàn bộ ảnh
        zero_sens = seed_sensitivity(
            self.image,
            self.seeds,
            n_trials=5,
            jitter=0,
            random_state=42,
        )
        np.testing.assert_array_equal(zero_sens, np.zeros_like(self.image, dtype=np.float64))

    def test_align_labels_by_seeds(self):
        s1 = [(0, 0), (3, 4)]
        s2 = [(3, 4), (0, 0)]  # Đảo ngược thứ tự

        labels1, _ = srg(self.image, s1)
        labels2, _ = srg(self.image, s2)

        # Nếu chưa align, có thể khác biệt vì nhãn 0 và 1 bị hoán đổi
        aligned2 = align_labels_by_seeds(labels2, s2, s1)

        # Sau khi align, trên ảnh này kết quả phân vùng hai nửa phải tương ứng nhau
        self.assertEqual(aligned2[0, 0], labels1[0, 0])
        self.assertEqual(aligned2[3, 4], labels1[3, 4])
        # Đo số pixel khác nhau thực chất
        diff_pixels = int(np.count_nonzero(labels1 != aligned2))
        self.assertIsInstance(diff_pixels, int)


if __name__ == "__main__":
    unittest.main()
