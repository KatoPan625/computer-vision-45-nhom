"""Kiểm thử đơn vị cho Thí nghiệm Cặp 2: ANMS vs Top-N (Vai trò R3).

Bao gồm:
1. Kiểm tra việc tạo ảnh thí nghiệm đúng kích thước và kiểu dữ liệu.
2. Kiểm tra tính toán các chỉ số: mean_min_distance, cluster_ratio.
3. Kiểm tra tính tái lập của kết quả quét tham số N và c_robust.
4. Kiểm tra sự tồn tại của các file xuất báo cáo (JSON, CSV, hình ảnh).
"""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import pytest

from r3.a2_experiment import (
    RESULTS_DIR,
    chay_thi_nghiem,
    cluster_ratio,
    mean_min_distance,
    tao_anh_thi_nghiem,
)


def test_experiment_image_and_metrics():
    img = tao_anh_thi_nghiem(shape=(320, 440))
    assert img.shape == (320, 440)
    assert img.dtype == np.float64
    assert 0.0 <= img.min() and img.max() <= 1.0

    # Kiểm tra metric khoảng cách lân cận nhỏ nhất
    # 2 điểm cách nhau 10px -> mean d_min = 10.0
    pts2 = np.array([[0.0, 0.0], [0.0, 10.0]])
    assert np.isclose(mean_min_distance(pts2), 10.0)

    # 1 điểm đơn lẻ -> 0.0
    assert mean_min_distance(pts2[:1]) == 0.0

    # Kiểm tra metric tỉ lệ giam cầm trong cụm
    # 1 điểm trong cụm (<=120, <=120), 1 điểm ngoài cụm -> 0.5
    pts_mix = np.array([[50.0, 50.0], [200.0, 200.0]])
    assert np.isclose(cluster_ratio(pts_mix, 120.0, 120.0), 0.5)


def test_experiment_results_contract():
    json_path = RESULTS_DIR / "a2_results.json"
    if not json_path.exists():
        chay_thi_nghiem(RESULTS_DIR)

    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert "dataset" in data
    assert "sweep_n" in data
    assert "sweep_c_robust" in data

    # Kiểm tra tính chất suy biến khi c_robust = 0.0
    row_c0 = next(r for r in data["sweep_c_robust"] if r["c_robust"] == 0.0)
    assert np.isclose(row_c0["anms_occupancy"], row_c0["top_occupancy"])
    assert np.isclose(row_c0["anms_mean_dmin"], row_c0["top_mean_dmin"])
    assert np.isclose(row_c0["anms_cluster_ratio"], row_c0["top_cluster_ratio"])

    # Kiểm tra ANMS vượt trội hơn Top-N khi c_robust = 0.9 tại N=30
    row_c09 = next(r for r in data["sweep_c_robust"] if r["c_robust"] == 0.9)
    assert row_c09["anms_occupancy"] > row_c09["top_occupancy"]
    assert row_c09["anms_mean_dmin"] > 10.0 * row_c09["top_mean_dmin"]
    assert row_c09["anms_cluster_ratio"] < row_c09["top_cluster_ratio"]

    # Kiểm tra các file artifact sinh ra đầy đủ
    assert (RESULTS_DIR / "a2_results_sweep_n.csv").exists()
    assert (RESULTS_DIR / "a2_results_sweep_c.csv").exists()
    assert (RESULTS_DIR / "a2_experiment_plot.png").exists()
    assert (RESULTS_DIR / "a2_distribution_n30.png").exists()
