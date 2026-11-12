"""Kiểm thử đơn vị cho hàm repeatability - Vai trò R3.

Bao gồm:
1. Kiểm tra miền giá trị [0.0, 1.0] và kiểu dữ liệu trả về.
2. Kiểm tra việc lọc đúng miền xét (chỉ nhận điểm chiếu nằm trong ảnh B).
3. Kiểm tra các trường hợp biên: tập rỗng, điểm chiếu nằm ngoài biên, eps âm.
4. Kiểm tra tính chất không bắt cặp 1-1 (nhiều điểm nguồn khớp 1 điểm đích).
5. Phối hợp kiểm chứng với giao diện & dữ liệu từ R1 (phép quay 30°) và R2 (phóng 3×).
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pytest

from r3.repeatability import repeatability

ROOT = Path(__file__).resolve().parent.parent


def test_basic_repeatability():
    # 3 điểm nguồn, chiếu đồng nhất (identity)
    pts_a = np.array([[10.0, 10.0], [20.0, 20.0], [30.0, 30.0]])
    # 2 điểm trùng, 1 điểm lệch 2px, 1 điểm ở xa
    pts_b = np.array([[10.0, 10.0], [20.0, 22.0], [80.0, 80.0]])

    def identity(r, c):
        return float(r), float(c)

    # eps = 3.0: cả 10,10 (kc=0) và 20,20 (kc=2) đều khớp; 30,30 (kc=50+) không khớp -> 2/3
    score = repeatability(pts_a, pts_b, identity, (100, 100), eps=3.0)
    assert isinstance(score, float)
    assert np.isclose(score, 2.0 / 3.0)

    # eps = 1.0: chỉ 10,10 khớp -> 1/3
    score_tight = repeatability(pts_a, pts_b, identity, (100, 100), eps=1.0)
    assert np.isclose(score_tight, 1.0 / 3.0)


def test_boundary_and_domain_filtering():
    # Ảnh B kích thước 50x50 -> row' trong [0, 49], col' trong [0, 49]
    pts_a = np.array([
        [0.0, 0.0],       # chiếu thành (0, 0) -> HỢP LỆ
        [49.0, 49.0],     # chiếu thành (49, 49) -> HỢP LỆ
        [50.0, 25.0],     # chiếu thành (50, 25) -> NGOÀI ẢNH (row > 49)
        [-1.0, 25.0],     # chiếu thành (-1, 25) -> NGOÀI ẢNH (row < 0)
        [25.0, 50.0],     # chiếu thành (25, 50) -> NGOÀI ẢNH (col > 49)
    ])
    pts_b = np.array([[0.0, 0.0], [49.0, 49.0]])

    def identity(r, c):
        return float(r), float(c)

    # Tổng cộng 2 điểm hợp lệ, cả 2 đều khớp -> 2/2 = 1.0
    score = repeatability(pts_a, pts_b, identity, (50, 50), eps=1.0)
    assert np.isclose(score, 1.0)


def test_empty_and_edge_cases():
    def identity(r, c):
        return float(r), float(c)

    # pts_a rỗng
    assert repeatability([], np.zeros((5, 2)), identity, (100, 100)) == 0.0
    assert repeatability(np.empty((0, 2)), np.zeros((5, 2)), identity, (100, 100)) == 0.0

    # pts_b rỗng
    pts_a = np.array([[10.0, 10.0]])
    assert repeatability(pts_a, [], identity, (100, 100)) == 0.0
    assert repeatability(pts_a, np.empty((0, 3)), identity, (100, 100)) == 0.0

    # Tất cả điểm chiếu ra ngoài ảnh B
    pts_outside = np.array([[200.0, 200.0]])
    assert repeatability(pts_outside, pts_a, identity, (100, 100)) == 0.0

    # eps âm
    assert repeatability(pts_a, pts_a, identity, (100, 100), eps=-1.0) == 0.0


def test_many_to_one_matching():
    # Đề và INTERFACE.md quy định: không bắt cặp một-một (cho phép nhiều điểm A khớp 1 điểm B)
    pts_a = np.array([[10.0, 10.0], [10.5, 10.5], [11.0, 11.0]])
    pts_b = np.array([[10.0, 10.0]])

    def identity(r, c):
        return float(r), float(c)

    # Khoảng cách từ (10, 10) đến B là 0 <= 2
    # Khoảng cách từ (10.5, 10.5) đến B là sqrt(0.5^2 + 0.5^2) ≈ 0.707 <= 2
    # Khoảng cách từ (11, 11) đến B là sqrt(1 + 1) ≈ 1.414 <= 2
    # Cả 3 điểm A đều khớp 1 điểm B duy nhất -> 3/3 = 1.0
    score = repeatability(pts_a, pts_b, identity, (100, 100), eps=2.0)
    assert np.isclose(score, 1.0)


def test_compatibility_with_r2_diagnostic_contract():
    # Đối chiếu đúng hợp đồng kiểm thử chẩn đoán của R2 trong r2/scale_verification.py
    def r2_transform(row, col):
        factor = 3.0
        return factor * (row + 0.5) - 0.5, factor * (col + 0.5) - 0.5

    source = np.array([[0, 0, 1], [2, 3, 1], [100, 100, 1]], dtype=np.float64)
    target = np.array([[1, 1, 1], [10, 10, 1]], dtype=np.float64)

    # Điểm 0: (0,0) -> (1, 1); kc tới target[0] là 0 <= 3 -> khớp
    # Điểm 1: (2,3) -> (7, 10); kc tới target[1] là |(7,10)-(10,10)| = 3 <= 3 -> khớp
    # Điểm 2: (100,100) -> (301, 301) ngoài shape (20, 20) -> bị loại
    # Hợp lệ = 2, Khớp = 2 -> 2/2 = 1.0
    score_full = repeatability(source, target, r2_transform, (20, 20), eps=3.0)
    assert np.isclose(score_full, 1.0)

    # Target chỉ có [1, 1, 1]: điểm 1 có kc = sqrt(36 + 81) > 3 -> không khớp -> 1/2 = 0.5
    score_half = repeatability(source, target[:1], r2_transform, (20, 20), eps=3.0)
    assert np.isclose(score_half, 0.5)

    # Source rỗng -> 0.0
    score_empty_src = repeatability(source[:0], target, r2_transform, (20, 20), eps=3.0)
    assert score_empty_src == 0.0

    # Target rỗng -> 0.0
    score_empty_tgt = repeatability(source[:1], target[:0], r2_transform, (20, 20), eps=3.0)
    assert score_empty_tgt == 0.0


def test_integration_with_r2_results():
    # Kiểm tra trực tiếp với bộ dữ liệu chuẩn đã lưu của R2 trong r2/results/r24/
    npz_path = ROOT / "r2" / "results" / "r24" / "r24_points.npz"
    json_path = ROOT / "r2" / "results" / "r24" / "r24_results.json"

    if not npz_path.exists() or not json_path.exists():
        pytest.skip("Chưa có file dữ liệu r24_points.npz")

    report = json.loads(json_path.read_text(encoding="utf-8"))
    with np.load(npz_path, allow_pickle=False) as data:
        shape_b = data["image_b"].shape

        def r2_transform(row, col):
            factor = 3.0
            return factor * (row + 0.5) - 0.5, factor * (col + 0.5) - 0.5

        # 1. Đo Harris cổ điển
        score_harris = repeatability(
            data["harris_a"], data["harris_b"], r2_transform, shape_b, eps=3.0
        )
        expected_harris = report["results"]["harris"]["diagnostic_repeatability"]
        assert np.isclose(score_harris, expected_harris, atol=1e-6)
        assert np.isclose(score_harris, 12.0 / 16.0)

        # 2. Đo Harris–Laplace
        score_hl = repeatability(
            data["harris_laplace_a"], data["harris_laplace_b"], r2_transform, shape_b, eps=3.0
        )
        expected_hl = report["results"]["harris_laplace"]["diagnostic_repeatability"]
        assert np.isclose(score_hl, expected_hl, atol=1e-6)
        assert np.isclose(score_hl, 26.0 / 33.0)


def test_integration_with_r1_rotation():
    # Kiểm tra với phép quay tâm của R1 (Kiểm chứng A2)
    # img_a: 240x320, xoay 30 độ
    h, w = 240, 320
    angle = 30.0
    theta = np.deg2rad(angle)
    cos_t, sin_t = np.cos(theta), np.sin(theta)
    cx, cy = w / 2.0, h / 2.0

    def rot_transform(r, c):
        # cv2: x = col, y = row
        x = c - cx
        y = r - cy
        x_rot = x * cos_t + y * sin_t + cx
        y_rot = -x * sin_t + y * cos_t + cy
        return y_rot, x_rot

    # Giả lập điểm A nằm gần tâm ảnh (chắc chắn nằm trong ảnh B khi quay)
    pts_a = np.array([[cy, cx, 1.0], [cy + 10, cx + 10, 1.0]])
    # Điểm B là chính hình chiếu của A
    pts_b = np.array([rot_transform(r, c) for r, c in pts_a[:, :2]])

    score = repeatability(pts_a, pts_b, rot_transform, (h, w), eps=3.0)
    assert np.isclose(score, 1.0)
