"""Kiểm thử đơn vị cho hàm top_n - Vai trò R3.

Bao gồm:
1. Kiểm tra hình dạng đầu ra (n_keep, 3).
2. Kiểm tra việc lấy đúng các điểm có response lớn nhất và thứ tự giảm dần.
3. Kiểm tra các trường hợp biên: n_keep = 0, n_keep âm, n_keep > N, tập rỗng.
4. Kiểm tra tính ổn định (stable sort) khi có nhiều điểm trùng giá trị response.
5. Phối hợp với tập điểm Harris sinh từ module r1.r1_harris:
   - Đảm bảo nhận trực tiếp kết quả từ harris_classic(img).
   - Đảm bảo tính nhất quán của tập ứng viên khi so sánh với ANMS sau này.
"""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pytest

from r3.anms import top_n

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "r1") not in sys.path:
    sys.path.insert(0, str(ROOT / "r1"))

from r1.r1_harris import harris_classic


def test_top_n_basic_and_ordering():
    # Tập điểm ngẫu nhiên chưa sắp xếp
    points = np.array([
        [10.0, 20.0, 0.05],
        [30.0, 40.0, 0.90],
        [50.0, 60.0, 0.15],
        [70.0, 80.0, 0.75],
        [90.0, 10.0, 0.40],
    ])

    # Lấy top 3 điểm mạnh nhất
    res = top_n(points, n_keep=3)
    assert isinstance(res, np.ndarray)
    assert res.shape == (3, 3)

    # Thứ tự mong đợi: 0.90 -> 0.75 -> 0.40
    expected_resp = [0.90, 0.75, 0.40]
    np.testing.assert_allclose(res[:, 2], expected_resp)
    # Tọa độ tương ứng
    np.testing.assert_allclose(res[0, :2], [30.0, 40.0])
    np.testing.assert_allclose(res[1, :2], [70.0, 80.0])
    np.testing.assert_allclose(res[2, :2], [90.0, 10.0])


def test_top_n_edge_cases():
    points = np.array([
        [10.0, 20.0, 0.5],
        [30.0, 40.0, 0.8],
    ])

    # n_keep > N: trả về toàn bộ N điểm
    res_more = top_n(points, n_keep=10)
    assert res_more.shape == (2, 3)
    assert res_more[0, 2] == 0.8
    assert res_more[1, 2] == 0.5

    # n_keep = 0: trả về (0, 3)
    res_zero = top_n(points, n_keep=0)
    assert res_zero.shape == (0, 3)

    # n_keep < 0: trả về (0, 3)
    res_neg = top_n(points, n_keep=-5)
    assert res_neg.shape == (0, 3)

    # points rỗng: trả về (0, 3)
    assert top_n([], n_keep=5).shape == (0, 3)
    assert top_n(np.empty((0, 3)), n_keep=5).shape == (0, 3)


def test_top_n_stable_tie_breaking():
    # Các điểm có cùng response: phải giữ nguyên thứ tự ban đầu (stable sort)
    points = np.array([
        [1.0, 1.0, 0.5],  # Điểm A
        [2.0, 2.0, 0.8],  # Điểm B
        [3.0, 3.0, 0.5],  # Điểm C (cùng response với A)
        [4.0, 4.0, 0.5],  # Điểm D (cùng response với A, C)
    ])

    res = top_n(points, n_keep=3)
    assert res.shape == (3, 3)
    # Thứ tự phải là: B (0.8), tiếp theo là A (0.5), sau đó là C (0.5)
    np.testing.assert_allclose(res[0, :2], [2.0, 2.0])
    np.testing.assert_allclose(res[1, :2], [1.0, 1.0])
    np.testing.assert_allclose(res[2, :2], [3.0, 3.0])


def test_top_n_coordination_with_r1_harris():
    # Tạo ảnh tổng hợp bàn cờ đơn giản
    img = np.zeros((100, 100), dtype=np.float64)
    img[20:50, 20:50] = 1.0
    img[50:80, 50:80] = 1.0

    # Lấy tập ứng viên Harris từ hàm nền tảng R1
    pts_harris = harris_classic(img, sigma_i=2.0, sigma_d=1.4, thresh_rel=0.01)
    assert len(pts_harris) > 0
    assert pts_harris.shape[1] == 3

    # Thử lấy top_n với n_keep = 4
    n_keep = 4
    top_pts = top_n(pts_harris, n_keep=n_keep)

    assert top_pts.shape == (min(n_keep, len(pts_harris)), 3)
    # Vì harris_classic đã sắp giảm dần theo response, top_n(pts_harris, 4)
    # phải khớp hoàn toàn với pts_harris[:4]
    np.testing.assert_array_equal(top_pts, pts_harris[:n_keep])

    # Nếu xáo trộn thứ tự tập ứng viên Harris, top_n vẫn phải chọn ra đúng tập điểm đó
    rng = np.random.default_rng(42)
    shuffled_idx = rng.permutation(len(pts_harris))
    pts_shuffled = pts_harris[shuffled_idx]
    top_shuffled = top_n(pts_shuffled, n_keep=n_keep)

    # Kiểm tra giá trị response của top 4 luôn trùng khớp tuyệt đối
    np.testing.assert_allclose(top_shuffled[:, 2], top_pts[:, 2])

    # Kiểm tra tập điểm trả về đều là các điểm hợp lệ từ tập ứng viên harris
    for pt in top_shuffled:
        # Mỗi điểm trả về phải có mặt trong tập ứng viên ban đầu
        match = np.isclose(pts_harris[:, 0], pt[0]) & np.isclose(pts_harris[:, 1], pt[1]) & np.isclose(pts_harris[:, 2], pt[2])
        assert np.any(match)
