import inspect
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
        self.segment_fn = lambda im, s: srg(im, s, connectivity=4, stale="lazy", tie="insertion")[0]

    def test_signatures_and_defaults(self):
        """Kiểm tra chữ ký và các giá trị mặc định theo đúng INTERFACE.md và đề mục 4.4."""
        sig_step = inspect.signature(srg_step_frames)
        params_step = sig_step.parameters
        self.assertIn("img", params_step)
        self.assertIn("seeds", params_step)
        self.assertIn("n_frames", params_step)
        self.assertEqual(params_step["n_frames"].default, 8)
        self.assertTrue(any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params_step.values()))

        sig_sens = inspect.signature(seed_sensitivity)
        params_sens = sig_sens.parameters
        self.assertIn("img", params_sens)
        self.assertIn("seeds", params_sens)
        self.assertIn("segment_fn", params_sens)
        # segment_fn bắt buộc, không có giá trị mặc định
        self.assertEqual(params_sens["segment_fn"].default, inspect.Parameter.empty)
        self.assertEqual(params_sens["n_trials"].default, 20)
        self.assertEqual(params_sens["jitter"].default, 3)
        # Không có tham số random_state rời rạc
        self.assertNotIn("random_state", params_sens)

    def test_step_frames_count_and_properties(self):
        """Kiểm tra số lượng frame mặc định là 8, frame đầu ≈12.5%, frame cuối = 100%."""
        # Tạo ảnh kích thước đủ lớn để đo tỉ lệ frame đầu
        large_img = np.zeros((40, 40), dtype=np.uint8)
        large_img[:, :20] = 50
        large_img[:, 20:] = 200
        seeds = [(20, 5), (20, 35)]

        frames = srg_step_frames(large_img, seeds)  # mặc định n_frames=8
        self.assertEqual(len(frames), 8)

        # Kiểm tra shape và kiểu dữ liệu
        for f in frames:
            self.assertEqual(f.shape, large_img.shape)
            self.assertEqual(f.dtype, np.int32)

        # Frame đầu tiên (k=1): mốc ≈ 12.5% (1/8 tổng số pixel = 200 pixel)
        labeled_first = np.count_nonzero(frames[0] >= 0)
        ratio_first = labeled_first / large_img.size
        self.assertAlmostEqual(ratio_first, 0.125, delta=0.02)

        # Frame cuối cùng: hoàn tất 100% pixel
        self.assertTrue(np.all(frames[-1] >= 0))
        self.assertEqual(np.count_nonzero(frames[-1] >= 0), large_img.size)

        # Số pixel được gán nhãn phải tăng đơn điệu qua các frame
        labeled_counts = [np.count_nonzero(f >= 0) for f in frames]
        for i in range(len(labeled_counts) - 1):
            self.assertLessEqual(labeled_counts[i], labeled_counts[i + 1])

        # Kiểm tra chuyển tiếp **kwargs vào srg (stale, tie, connectivity)
        frames_kwargs = srg_step_frames(
            self.image,
            self.seeds,
            n_frames=4,
            connectivity=8,
            stale="frozen",
            tie="raster",
        )
        self.assertEqual(len(frames_kwargs), 4)
        self.assertTrue(np.all(frames_kwargs[-1] >= 0))

    def test_step_frames_invalid_n_frames(self):
        with self.assertRaises(ValueError):
            srg_step_frames(self.image, self.seeds, n_frames=0)

    def test_seed_sensitivity_output(self):
        """Kiểm tra đầu ra seed_sensitivity là mảng số nguyên trong [0, n_trials]."""
        n_trials = 10
        sens = seed_sensitivity(
            self.image,
            self.seeds,
            segment_fn=self.segment_fn,
            n_trials=n_trials,
            jitter=1,
        )
        self.assertEqual(sens.shape, self.image.shape)
        # Đầu ra phải là mảng số nguyên
        self.assertTrue(np.issubdtype(sens.dtype, np.integer))
        # Giá trị đếm số lần đổi nhãn nằm trong [0, n_trials]
        self.assertTrue(np.all(sens >= 0))
        self.assertTrue(np.all(sens <= n_trials))

        # Khi jitter = 0, kết quả phải bằng 0 trên toàn bộ ảnh
        zero_sens = seed_sensitivity(
            self.image,
            self.seeds,
            segment_fn=self.segment_fn,
            n_trials=5,
            jitter=0,
        )
        np.testing.assert_array_equal(zero_sens, np.zeros_like(self.image, dtype=np.int32))

        # Tính tái lập (được cố định bên trong bởi rng = np.random.default_rng(trial))
        sens1 = seed_sensitivity(self.image, self.seeds, self.segment_fn, n_trials=5, jitter=1)
        sens2 = seed_sensitivity(self.image, self.seeds, self.segment_fn, n_trials=5, jitter=1)
        np.testing.assert_array_equal(sens1, sens2)

    def test_align_labels_by_seeds(self):
        s1 = [(0, 0), (3, 4)]
        s2 = [(3, 4), (0, 0)]  # Đảo ngược thứ tự

        labels1, _ = srg(self.image, s1)
        labels2, _ = srg(self.image, s2)

        aligned2 = align_labels_by_seeds(labels2, s2, s1)

        self.assertEqual(aligned2[0, 0], labels1[0, 0])
        self.assertEqual(aligned2[3, 4], labels1[3, 4])
        diff_pixels = int(np.count_nonzero(labels1 != aligned2))
        self.assertIsInstance(diff_pixels, int)


if __name__ == "__main__":
    unittest.main()
