"""Thí nghiệm Cặp 2: ANMS (A2) vs Harris kinh điển (Top-N) - Vai trò R3.

Bao gồm:
1. Thiết kế dữ liệu thực nghiệm (ảnh tổng hợp có cụm tương phản không đồng nhất).
2. Trích xuất tập ứng viên Harris một tỉ lệ từ R1 (r1_harris.harris_classic).
3. Hai phép quét tham số không tầm thường:
   - Phép quét 1: Quét số lượng điểm chọn N từ nhỏ đến lớn (N = 5 .. 90) -> quan sát điểm
     chuyển pha (phase transition) khi Top-N cạn kiệt điểm trong cụm và bắt đầu tràn ra ngoài.
   - Phép quét 2: Quét hệ số c_robust từ 0.0 đến 1.0 tại N=30 cố định -> quan sát hiện tượng
     suy biến (degeneracy) của ANMS về Top-N khi c_robust tiến về 0.
4. Đo lường định lượng toàn diện:
   - Độ phủ lưới (grid_occupancy) trên lưới 10x10.
   - Khoảng cách lân cận nhỏ nhất trung bình (mean nearest-neighbor distance).
   - Tỉ lệ điểm tập trung trong cụm tương phản cao (cluster concentration ratio).
5. Xuất báo cáo, bảng số liệu JSON/CSV và các đồ thị phân tích.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "r1") not in sys.path:
    sys.path.insert(0, str(ROOT / "r1"))

from r1.r1_harris import harris_classic
from r3.anms import anms, grid_occupancy, top_n

RESULTS_DIR = Path(__file__).resolve().parent.parent / "anh" / "r3" / "results"


def tao_anh_thi_nghiem(shape: tuple[int, int] = (320, 440)) -> np.ndarray:
    """Tạo ảnh tổng hợp kiểm nghiệm hiện tượng tụ cụm (clustering).

    Cấu trúc:
    - Vùng góc trên-trái (row: 20..110, col: 20..110): Cụm lưới ô vuông tần số cao
      với tương phản cực đại (0.95 -> 0.90), tạo ra khoảng 45-50 điểm góc rất mạnh.
    - 8 khối cấu trúc đa giác/chữ nhật rải rác đều trên các phần còn lại của ảnh
      với độ tương phản trung bình (0.65 -> 0.78), tạo ra các góc rõ ràng nhưng R thấp hơn.
    """
    H, W = shape
    img = np.full((H, W), 0.5, dtype=np.float64)

    # 1. Cụm lưới dày đặc tương phản cao (Góc trên-trái)
    for r in range(25, 105, 10):
        for c in range(25, 105, 10):
            val = 0.96 - 0.002 * ((r - 25) + (c - 25))
            img[r : r + 5, c : c + 5] = val

    # 2. Các khối hình học trung bình phân bố đều các vùng còn lại
    # Hàng trên (giữa và phải)
    img[35:85, 180:250] = 0.78
    img[30:80, 310:400] = 0.72

    # Hàng giữa (trái, giữa, phải)
    img[140:190, 35:105] = 0.70
    img[135:205, 175:255] = 0.65
    img[140:190, 320:395] = 0.75

    # Hàng dưới (trái, giữa, phải)
    img[240:300, 45:115] = 0.68
    img[235:295, 185:265] = 0.74
    img[245:305, 330:415] = 0.71

    return img


def mean_min_distance(points: np.ndarray) -> float:
    """Tính khoảng cách nhỏ nhất trung bình tới điểm lân cận gần nhất (px)."""
    if len(points) <= 1:
        return 0.0
    coords = points[:, :2]
    diff = coords[:, None, :] - coords[None, :, :]
    dist = np.sqrt(np.sum(diff ** 2, axis=2))
    np.fill_diagonal(dist, np.inf)
    min_dists = dist.min(axis=1)
    return float(np.mean(min_dists))


def cluster_ratio(points: np.ndarray, r_max: float = 120.0, c_max: float = 120.0) -> float:
    """Tính tỉ lệ phần trăm số điểm bị giam cầm trong cụm góc trên-trái."""
    if len(points) == 0:
        return 0.0
    in_cluster = (points[:, 0] <= r_max) & (points[:, 1] <= c_max)
    return float(np.count_nonzero(in_cluster) / len(points))


def chay_thi_nghiem(output_dir: Path = RESULTS_DIR) -> dict:
    """Chạy toàn bộ thí nghiệm Cặp 2, lưu đồ thị và dữ liệu định lượng."""
    output_dir.mkdir(parents=True, exist_ok=True)

    img = tao_anh_thi_nghiem(shape=(320, 440))
    H, W = img.shape

    # Bước 1: Trích xuất ứng viên Harris một tỉ lệ từ R1
    candidates = harris_classic(img, sigma_i=1.5, sigma_d=1.0, thresh_rel=0.005)
    n_total = len(candidates)
    n_in_cluster = int(round(cluster_ratio(candidates) * n_total))

    print(f"Tổng số ứng viên Harris trích xuất: {n_total} điểm")
    print(f"Số điểm nằm trong cụm tương phản cao: {n_in_cluster} điểm ({n_in_cluster/n_total*100:.1f}%)")

    # =========================================================================
    # Phép quét 1: Quét số lượng điểm chọn N từ 5 đến 90
    # =========================================================================
    n_list = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 60, 70, 80, 90]
    n_cells = 10
    c_robust_default = 0.9

    rows_n = []
    for n in n_list:
        actual_n = min(n, n_total)
        pts_t = top_n(candidates, actual_n)
        pts_a = anms(candidates, actual_n, c_robust=c_robust_default)

        occ_t = grid_occupancy(pts_t, img.shape, n_cells=n_cells)
        occ_a = grid_occupancy(pts_a, img.shape, n_cells=n_cells)

        dmin_t = mean_min_distance(pts_t)
        dmin_a = mean_min_distance(pts_a)

        c_ratio_t = cluster_ratio(pts_t)
        c_ratio_a = cluster_ratio(pts_a)

        rows_n.append({
            "N": actual_n,
            "top_occupancy": occ_t,
            "anms_occupancy": occ_a,
            "occupancy_gain": occ_a / occ_t if occ_t > 0 else 1.0,
            "top_mean_dmin": dmin_t,
            "anms_mean_dmin": dmin_a,
            "top_cluster_ratio": c_ratio_t,
            "anms_cluster_ratio": c_ratio_a,
        })

    # =========================================================================
    # Phép quét 2: Quét c_robust từ 0.0 đến 1.0 (tại N=30)
    # =========================================================================
    c_list = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.85, 0.9, 0.95, 0.99, 1.0]
    fixed_n = 30
    pts_top_fixed = top_n(candidates, fixed_n)
    occ_top_fixed = grid_occupancy(pts_top_fixed, img.shape, n_cells=n_cells)
    dmin_top_fixed = mean_min_distance(pts_top_fixed)
    c_ratio_top_fixed = cluster_ratio(pts_top_fixed)

    rows_c = []
    for c in c_list:
        pts_a = anms(candidates, fixed_n, c_robust=c)
        occ_a = grid_occupancy(pts_a, img.shape, n_cells=n_cells)
        dmin_a = mean_min_distance(pts_a)
        c_ratio_a = cluster_ratio(pts_a)

        rows_c.append({
            "c_robust": c,
            "anms_occupancy": occ_a,
            "anms_mean_dmin": dmin_a,
            "anms_cluster_ratio": c_ratio_a,
            "top_occupancy": occ_top_fixed,
            "top_mean_dmin": dmin_top_fixed,
            "top_cluster_ratio": c_ratio_top_fixed,
        })

    # =========================================================================
    # Lưu bảng dữ liệu CSV và JSON
    # =========================================================================
    csv_n_path = output_dir / "a2_results_sweep_n.csv"
    with open(csv_n_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows_n[0].keys()))
        writer.writeheader()
        writer.writerows(rows_n)

    csv_c_path = output_dir / "a2_results_sweep_c.csv"
    with open(csv_c_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows_c[0].keys()))
        writer.writeheader()
        writer.writerows(rows_c)

    results_data = {
        "dataset": {
            "image_shape": [H, W],
            "n_total_candidates": n_total,
            "n_cluster_candidates": n_in_cluster,
            "n_cells": n_cells,
            "total_cells": n_cells * n_cells,
        },
        "sweep_n": rows_n,
        "sweep_c_robust": rows_c,
    }

    json_path = output_dir / "a2_results.json"
    json_path.write_text(json.dumps(results_data, indent=2), encoding="utf-8")

    # =========================================================================
    # Vẽ đồ thị phân tích tổng hợp (4 biểu đồ)
    # =========================================================================
    fig, axes = plt.subplots(2, 2, figsize=(15, 11))

    # Đồ thị 1: Độ phủ lưới theo N (Phép quét 1 - Điểm chuyển pha)
    ax1 = axes[0, 0]
    ns = [r["N"] for r in rows_n]
    ax1.plot(ns, [r["anms_occupancy"] * 100 for r in rows_n], "o-", color="tab:cyan", linewidth=2.2, label="ANMS (c_robust=0.9)")
    ax1.plot(ns, [r["top_occupancy"] * 100 for r in rows_n], "s--", color="tab:red", linewidth=2.0, label="Top-N (Baseline)")
    ax1.axvline(n_in_cluster, color="tab:gray", linestyle=":", label=f"Ngưỡng cạn cụm (N={n_in_cluster})")
    ax1.set_xlabel("Số lượng điểm chọn (N)", fontsize=10, fontweight="bold")
    ax1.set_ylabel("Độ phủ lưới (%)", fontsize=10, fontweight="bold")
    ax1.set_title("1. Độ phủ lưới theo N (Điểm chuyển pha khi N cạn cụm)", fontsize=11, fontweight="bold")
    ax1.grid(True, linestyle="--", alpha=0.6)
    ax1.legend(loc="upper left", fontsize=9)

    # Đồ thị 2: Khoảng cách lân cận nhỏ nhất theo N
    ax2 = axes[0, 1]
    ax2.plot(ns, [r["anms_mean_dmin"] for r in rows_n], "o-", color="tab:cyan", linewidth=2.2, label="ANMS (c_robust=0.9)")
    ax2.plot(ns, [r["top_mean_dmin"] for r in rows_n], "s--", color="tab:red", linewidth=2.0, label="Top-N (Baseline)")
    ax2.set_xlabel("Số lượng điểm chọn (N)", fontsize=10, fontweight="bold")
    ax2.set_ylabel("Khoảng cách lân cận nhỏ nhất TB (pixel)", fontsize=10, fontweight="bold")
    ax2.set_title("2. Mức độ phân tán không gian (Mean d_min) theo N", fontsize=11, fontweight="bold")
    ax2.grid(True, linestyle="--", alpha=0.6)
    ax2.legend(loc="upper right", fontsize=9)

    # Đồ thị 3: Quét c_robust từ 0 đến 1 (Phép quét 2 - Suy biến về Top-N)
    ax3 = axes[1, 0]
    cs = [r["c_robust"] for r in rows_c]
    ax3.plot(cs, [r["anms_occupancy"] * 100 for r in rows_c], "o-", color="tab:purple", linewidth=2.2, label="ANMS (N=30)")
    ax3.axhline(occ_top_fixed * 100, color="tab:red", linestyle="--", label=f"Top-N (N=30) = {occ_top_fixed*100:.1f}%")
    ax3.set_xlabel("Hệ số độ bền vững c_robust", fontsize=10, fontweight="bold")
    ax3.set_ylabel("Độ phủ lưới (%)", fontsize=10, fontweight="bold")
    ax3.set_title("3. Ảnh hưởng của c_robust (Suy biến về Top-N khi c -> 0)", fontsize=11, fontweight="bold")
    ax3.grid(True, linestyle="--", alpha=0.6)
    ax3.legend(loc="lower right", fontsize=9)

    # Đồ thị 4: Tỉ lệ điểm bị giam trong cụm theo c_robust
    ax4 = axes[1, 1]
    ax4.plot(cs, [r["anms_cluster_ratio"] * 100 for r in rows_c], "d-", color="tab:orange", linewidth=2.2, label="ANMS")
    ax4.axhline(c_ratio_top_fixed * 100, color="tab:red", linestyle="--", label=f"Top-N = {c_ratio_top_fixed*100:.1f}%")
    ax4.set_xlabel("Hệ số độ bền vững c_robust", fontsize=10, fontweight="bold")
    ax4.set_ylabel("Tỉ lệ điểm trong cụm tương phản cao (%)", fontsize=10, fontweight="bold")
    ax4.set_title("4. Tỉ lệ giam cầm điểm trong cụm theo c_robust", fontsize=11, fontweight="bold")
    ax4.grid(True, linestyle="--", alpha=0.6)
    ax4.legend(loc="center right", fontsize=9)

    plt.suptitle("Thí nghiệm Cặp 2: Khảo sát định lượng ANMS (A2) vs Harris Top-N", fontsize=14, fontweight="bold", y=0.99)
    plt.tight_layout()

    plot_path = output_dir / "a2_experiment_plot.png"
    fig.savefig(plot_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Đã lưu đồ thị phân tích tại: {plot_path}")

    # =========================================================================
    # Vẽ hình phân bố điểm chi tiết đối chiếu tại N=30
    # =========================================================================
    pts_t30 = top_n(candidates, 30)
    pts_a30 = anms(candidates, 30, c_robust=0.9)
    occ_t30 = grid_occupancy(pts_t30, img.shape, 10)
    occ_a30 = grid_occupancy(pts_a30, img.shape, 10)

    fig_vis, axes_vis = plt.subplots(1, 2, figsize=(14, 6), sharey=True)
    for ax, pts, occ, title, color in [
        (axes_vis[0], pts_t30, occ_t30, "Top-N (N=30) — Bị tụ cụm hoàn toàn ở góc trên-trái", "tab:red"),
        (axes_vis[1], pts_a30, occ_a30, "ANMS (N=30, c=0.9) — Phân bố trải đều toàn bộ ảnh", "tab:cyan"),
    ]:
        ax.imshow(img, cmap="gray", vmin=0, vmax=1)
        for i in range(1, 10):
            ax.axhline(i * H / 10, color="yellow", linestyle="--", linewidth=0.7, alpha=0.5)
            ax.axvline(i * W / 10, color="yellow", linestyle="--", linewidth=0.7, alpha=0.5)

        r_idx = np.clip((pts[:, 0] * 10 / H).astype(int), 0, 9)
        c_idx = np.clip((pts[:, 1] * 10 / W).astype(int), 0, 9)
        for r_cell, c_cell in set(zip(r_idx.tolist(), c_idx.tolist())):
            rect = plt.Rectangle((c_cell * W / 10, r_cell * H / 10), W / 10, H / 10,
                                 facecolor="lime" if "ANMS" in title else "orange", alpha=0.2, edgecolor="none")
            ax.add_patch(rect)

        ax.scatter(pts[:, 1], pts[:, 0], c=color, s=45, edgecolors="white", linewidths=0.8, zorder=5)
        ax.set_title(f"{title}\nĐộ phủ lưới: {occ*100:.1f}% ({int(round(occ*100))}/100 ô)", fontsize=11, fontweight="bold")
        ax.set_xlim(0, W)
        ax.set_ylim(H, 0)
        ax.set_xticks([])
        ax.set_yticks([])

    plt.suptitle("Đối chiếu trực quan phân bố điểm đặc trưng tại N=30 trên lưới 10x10", fontsize=13, fontweight="bold", y=0.98)
    plt.tight_layout()

    vis_path = output_dir / "a2_distribution_n30.png"
    fig_vis.savefig(vis_path, dpi=200, bbox_inches="tight")
    plt.close(fig_vis)
    print(f"Đã lưu hình ảnh trực quan đối chiếu tại: {vis_path}")

    return results_data


if __name__ == "__main__":
    chay_thi_nghiem()
