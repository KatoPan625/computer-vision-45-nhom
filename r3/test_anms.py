"""Kiểm thử đơn vị cho hàm anms - Vai trò R3.

Bao gồm:
1. Kiểm tra tính chính xác của công thức bán kính ức chế r_i (Brown et al., CVPR 2005)
   và điều kiện f_i < c_robust * f_j.
2. Kiểm tra hình dạng đầu ra (n_keep, 3) và thứ tự giảm dần theo bán kính r.
3. Kiểm tra các trường hợp biên: n_keep = 0, n_keep âm, n_keep > N, tập rỗng, N = 1.
4. Kiểm tra tính ổn định (stable sort) khi các điểm có cùng bán kính r.
5. Phối hợp với R1: Chạy ANMS trên tập ứng viên Harris một tỉ lệ từ harris_classic(img)
   và đối chiếu đặc tính phân bố không gian với top_n.
"""

from __future__ import annotations

import sys
from pathlib import Path
import numpy as np
import pytest

from r3.anms import anms, compute_anms_radii, grid_occupancy, top_n
from r3.kiem_chung_a5 import chay_kiem_chung_a5

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "r1") not in sys.path:
    sys.path.insert(0, str(ROOT / "r1"))

from r1.r1_harris import harris_classic


def test_anms_radius_formula_manual():
    # Kịch bản kiểm tra tính toán bán kính bằng tay:
    # Điểm 0: (0, 0), response = 100.0 (cực đại toàn cục)
    # Điểm 1: (0, 3), response = 80.0  -> 80 < 0.9 * 100 = 90 (True) -> kc tới điểm 0 là 3.0
    # Điểm 2: (0, 10), response = 85.0 -> 85 < 0.9 * 100 = 90 (True) -> kc tới điểm 0 là 10.0
    #                                  -> 85 < 0.9 * 80 = 72 (False)
    # Điểm 3: (0, 1), response = 95.0  -> 95 < 0.9 * 100 = 90 (False, không bị ức chế bởi 100!)
    #                                  -> không có điểm nào mạnh hơn đáng kể -> r = inf
    pts = np.array([
        [0.0, 0.0, 100.0],
        [0.0, 3.0, 80.0],
        [0.0, 10.0, 85.0],
        [0.0, 1.0, 95.0],
    ])

    radii = compute_anms_radii(pts, c_robust=0.9)
    assert np.isposinf(radii[0])  # điểm mạnh nhất luôn có r = inf
    # Điểm 1 (0, 3) bị ức chế bởi điểm 3 (0, 1) vì 80 < 0.9 * 95 = 85.5, kc = 2.0 (gần hơn điểm 0 với kc = 3.0)
    assert np.isclose(radii[1], 2.0)
    # Điểm 2 (0, 10) bị ức chế bởi điểm 3 (0, 1) vì 85 < 0.9 * 95 = 85.5, kc = 9.0 (gần hơn điểm 0 với kc = 10.0)
    assert np.isclose(radii[2], 9.0)
    assert np.isposinf(radii[3])  # 95.0 không < 90.0 nên r = inf

    # Khi xếp hạng ANMS:
    # Các điểm r = inf đứng đầu (bảo toàn thứ tự stable sort: điểm 0 rồi đến điểm 3)
    # Tiếp theo là điểm 2 (r = 9.0), cuối cùng là điểm 1 (r = 2.0)
    selected = anms(pts, n_keep=4, c_robust=0.9)
    assert selected.shape == (4, 3)
    np.testing.assert_allclose(selected[0, :2], [0.0, 0.0])
    np.testing.assert_allclose(selected[1, :2], [0.0, 1.0])
    np.testing.assert_allclose(selected[2, :2], [0.0, 10.0])
    np.testing.assert_allclose(selected[3, :2], [0.0, 3.0])


def test_anms_edge_cases():
    pts = np.array([
        [10.0, 20.0, 0.5],
        [30.0, 40.0, 0.8],
    ])

    # n_keep > N: trả về toàn bộ N điểm
    res_more = anms(pts, n_keep=5)
    assert res_more.shape == (2, 3)

    # n_keep = 0 hoặc âm: trả về (0, 3)
    assert anms(pts, n_keep=0).shape == (0, 3)
    assert anms(pts, n_keep=-2).shape == (0, 3)

    # Tập rỗng
    assert anms([], n_keep=3).shape == (0, 3)
    assert anms(np.empty((0, 3)), n_keep=3).shape == (0, 3)

    # N = 1: trả về 1 điểm
    single = np.array([[5.0, 5.0, 0.9]])
    res_single = anms(single, n_keep=1)
    assert res_single.shape == (1, 3)
    np.testing.assert_allclose(res_single, single)


def test_anms_stable_tie_breaking():
    # 3 điểm cách xa nhau có cùng response -> không điểm nào có f_i < 0.9 * f_j
    # Tất cả đều có r = inf -> xếp theo thứ tự đầu vào
    pts = np.array([
        [10.0, 10.0, 0.5],  # 0
        [20.0, 20.0, 0.5],  # 1
        [30.0, 30.0, 0.5],  # 2
    ])

    res = anms(pts, n_keep=2)
    assert res.shape == (2, 3)
    # Phải giữ nguyên 2 điểm đầu tiên do tính ổn định của sort
    np.testing.assert_allclose(res[0], pts[0])
    np.testing.assert_allclose(res[1], pts[1])


def test_anms_coordination_with_r1_harris():
    # Tạo ảnh tổng hợp gồm:
    # 1 cụm góc tương phản rất cao ở góc trên-trái (tập trung nhiều góc mạnh)
    # 1 hình chữ nhật tương phản vừa ở góc dưới-phải (tạo góc yếu hơn nhưng ở xa)
    img = np.zeros((150, 150), dtype=np.float64)
    # Cụm mạnh
    img[20:45, 20:45] = 1.0
    img[25:40, 25:40] = 0.0
    # Cụm yếu ở xa
    img[100:130, 100:130] = 0.5

    # Lấy tập ứng viên Harris một tỉ lệ từ R1
    pts_harris = harris_classic(img, sigma_i=2.0, sigma_d=1.4, thresh_rel=0.01)
    assert len(pts_harris) >= 8

    # Sử dụng cùng đầu vào pts_harris cho cả top_n và anms
    n_keep = 6
    pts_top = top_n(pts_harris, n_keep=n_keep)
    pts_anms = anms(pts_harris, n_keep=n_keep, c_robust=0.9)

    assert pts_top.shape == (n_keep, 3)
    assert pts_anms.shape == (n_keep, 3)

    # Tất cả các điểm được anms chọn phải thuộc tập ứng viên harris
    for pt in pts_anms:
        match = np.isclose(pts_harris[:, 0], pt[0]) & np.isclose(pts_harris[:, 1], pt[1])
        assert np.any(match)

    # Tính khoảng cách nhỏ nhất giữa các cặp điểm được chọn (độ phân tán không gian)
    def min_pairwise_dist(points):
        coords = points[:, :2]
        diff = coords[:, None, :] - coords[None, :, :]
        dist = np.sqrt(np.sum(diff ** 2, axis=2))
        np.fill_diagonal(dist, np.inf)
        return dist.min()

    dist_top = min_pairwise_dist(pts_top)
    dist_anms = min_pairwise_dist(pts_anms)

    # ANMS phải có khoảng cách giữa các điểm lân cận lớn hơn hoặc bằng top_n
    # (tránh hiện tượng dồn cục đặc trưng của top_n)
    assert dist_anms >= dist_top


def test_grid_occupancy_contract():
    shape = (100, 100)
    # Lưới 10x10 -> mỗi ô kích thước 10x10
    # 3 điểm nằm trong 3 ô khác nhau: (5, 5) -> ô (0, 0); (15, 15) -> ô (1, 1); (25, 25) -> ô (2, 2)
    pts = np.array([[5.0, 5.0], [15.0, 15.0], [25.0, 25.0]])
    occ = grid_occupancy(pts, shape, n_cells=10)
    assert np.isclose(occ, 3.0 / 100.0)

    # 3 điểm nằm chung 1 ô: (1, 1), (2, 2), (3, 3) đều trong ô (0, 0)
    pts_same = np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    occ_same = grid_occupancy(pts_same, shape, n_cells=10)
    assert np.isclose(occ_same, 1.0 / 100.0)

    # Điểm tại biên: (99, 99) -> ô (9, 9)
    pts_edge = np.array([[99.0, 99.0]])
    occ_edge = grid_occupancy(pts_edge, shape, n_cells=10)
    assert np.isclose(occ_edge, 1.0 / 100.0)

    # Tập rỗng
    assert grid_occupancy([], shape, n_cells=10) == 0.0
    assert grid_occupancy(np.empty((0, 2)), shape, n_cells=10) == 0.0


def test_a5_verification_runner():
    # Kiểm tra runner kiểm chứng A5 hoạt động và ANMS vượt trội hơn Top-N về độ phủ
    res = chay_kiem_chung_a5(n_keep=30, n_cells=10, c_robust=0.9, save_fig=False)
    assert res["n_keep"] == 30
    assert res["n_cells"] == 10
    assert res["anms_occupancy"] > res["top_n_occupancy"]
    assert res["anms_occupied_cells"] == 30  # Đạt độ phân tán tối đa 30/100 ô
    assert res["top_n_occupied_cells"] <= 10  # Top-N bị dồn cụm chỉ chiếm <= 10 ô
