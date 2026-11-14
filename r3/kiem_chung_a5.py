"""Kiểm chứng A5 — Phân bố điểm đặc trưng ANMS vs Top-N (Vai trò R3).

Yêu cầu (PDF mục 3.7.5 & docs/INTERFACE.md mục 10):
- Giữ cùng số lượng điểm N cho cả top_n và anms.
- Đo độ phủ lưới grid_occupancy trên lưới n_cells x n_cells (mặc định 10x10).
- Làm rõ nguồn gốc hàm grid_occupancy trước khi dùng.
- Trực quan hóa hình ảnh phân bố điểm, kèm lưới và số đo độ phủ tương ứng.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

# Cho phép import module từ thư mục gốc và r1
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "r1") not in sys.path:
    sys.path.insert(0, str(ROOT / "r1"))

from r1.r1_harris import harris_classic
from r3.anms import anms, grid_occupancy, top_n


def tao_anh_kiem_chung_a5(shape: tuple[int, int] = (300, 400)) -> np.ndarray:
    """Tạo ảnh tổng hợp kiểm chứng A5 làm nổi bật sự khác biệt giữa Top-N và ANMS.

    Cấu trúc ảnh:
    - Vùng trên-trái: Cụm góc dày đặc có tương phản rất cao (tạo ra hàng chục điểm Harris
      tập trung trong 1-2 ô lưới, khiến Top-N bị dồn cụm).
    - Các vùng còn lại: Các hình đa giác/chữ nhật phân bố đều khắp các ô lưới với tương phản
      vừa phải (ANMS sẽ chọn các điểm này nhờ cơ chế ức chế bán kính).
    """
    H, W = shape
    img = np.full((H, W), 0.5, dtype=np.float64)

    # 1. Cụm dày đặc có tương phản rất cao ở góc trên-trái (ô lưới [0..2, 0..2])
    # Độ sáng biến thiên nhẹ để tạo nhiều góc có độ mạnh giảm dần
    for r in range(30, 80, 8):
        for c in range(30, 80, 8):
            val = 0.92 - 0.003 * ((r - 30) + (c - 30))
            img[r : r + 4, c : c + 4] = val

    # 2. Các hình chữ nhật phân bố rải rác đều khắp các phần còn lại của ảnh
    # Phía trên-phải
    img[40:80, 250:320] = 0.75
    # Giữa-trái
    img[130:170, 50:120] = 0.70
    # Trung tâm
    img[130:180, 200:260] = 0.65
    # Giữa-phải
    img[120:170, 310:370] = 0.72
    # Dưới-trái
    img[220:270, 40:110] = 0.68
    # Dưới-giữa
    img[210:260, 180:240] = 0.74
    # Dưới-phải
    img[220:270, 290:360] = 0.71

    return img


def chay_kiem_chung_a5(
    n_keep: int = 30,
    n_cells: int = 10,
    c_robust: float = 0.9,
    save_fig: bool = True,
) -> dict:
    """Chạy kiểm chứng A5 và đo độ phủ lưới cho Top-N và ANMS."""
    img = tao_anh_kiem_chung_a5(shape=(300, 400))
    H, W = img.shape

    # Bước 1: Trích xuất tập ứng viên Harris một tỉ lệ từ R1
    pts_harris = harris_classic(img, sigma_i=1.5, sigma_d=1.0, thresh_rel=0.01)
    n_candidates = len(pts_harris)

    # Bước 2: Dùng 2 hàm của R3 để chọn N điểm từ cùng tập ứng viên
    pts_top = top_n(pts_harris, n_keep=n_keep)
    pts_anms = anms(pts_harris, n_keep=n_keep, c_robust=c_robust)

    # Bước 3: Đo độ phủ lưới grid_occupancy (chuẩn hóa theo docs/INTERFACE.md mục 10)
    occ_top = grid_occupancy(pts_top, img.shape, n_cells=n_cells)
    occ_anms = grid_occupancy(pts_anms, img.shape, n_cells=n_cells)

    total_cells = n_cells * n_cells
    cells_top = int(round(occ_top * total_cells))
    cells_anms = int(round(occ_anms * total_cells))

    results = {
        "n_keep": n_keep,
        "n_cells": n_cells,
        "total_cells": total_cells,
        "n_candidates": n_candidates,
        "c_robust": c_robust,
        "top_n_occupancy": occ_top,
        "top_n_occupied_cells": cells_top,
        "anms_occupancy": occ_anms,
        "anms_occupied_cells": cells_anms,
    }

    print("=" * 65)
    print("KẾT QUẢ KIỂM CHỨNG A5 — PHÂN BỐ ANMS VS TOP-N")
    print("=" * 65)
    print(f"Tổng số ứng viên Harris phát hiện (R1): {n_candidates} điểm")
    print(f"Số điểm chọn N                       : {n_keep}")
    print(f"Kích thước lưới                      : {n_cells}x{n_cells} ({total_cells} ô)")
    print(f"Hệ số c_robust của ANMS              : {c_robust}")
    print("-" * 65)
    print(f"Top-N : Độ phủ = {occ_top:.4f} ({cells_top}/{total_cells} ô — {occ_top*100:.1f}%)")
    print(f"ANMS  : Độ phủ = {occ_anms:.4f} ({cells_anms}/{total_cells} ô — {occ_anms*100:.1f}%)")
    print(f"-> ANMS tăng độ phủ gấp {occ_anms / occ_top:.2f} lần so với Top-N")
    print("=" * 65)

    if save_fig:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6), sharey=True)

        for ax, pts, occ, cells, title, color in [
            (axes[0], pts_top, occ_top, cells_top, f"Top-N (N={n_keep})", "tab:red"),
            (axes[1], pts_anms, occ_anms, cells_anms, f"ANMS (N={n_keep}, c={c_robust})", "tab:cyan"),
        ]:
            ax.imshow(img, cmap="gray", vmin=0, vmax=1)

            # Vẽ các đường lưới grid
            for i in range(1, n_cells):
                y = i * H / n_cells
                x = i * W / n_cells
                ax.axhline(y, color="yellow", linestyle="--", linewidth=0.7, alpha=0.5)
                ax.axvline(x, color="yellow", linestyle="--", linewidth=0.7, alpha=0.5)

            # Đánh dấu các ô lưới có chứa điểm
            r_idx = np.clip((pts[:, 0] * n_cells / H).astype(int), 0, n_cells - 1)
            c_idx = np.clip((pts[:, 1] * n_cells / W).astype(int), 0, n_cells - 1)
            occ_set = set(zip(r_idx.tolist(), c_idx.tolist()))
            for r_cell, c_cell in occ_set:
                rect = plt.Rectangle(
                    (c_cell * W / n_cells, r_cell * H / n_cells),
                    W / n_cells,
                    H / n_cells,
                    facecolor="lime" if "ANMS" in title else "orange",
                    alpha=0.18,
                    edgecolor="none",
                )
                ax.add_patch(rect)

            # Vẽ các điểm đặc trưng
            ax.scatter(pts[:, 1], pts[:, 0], c=color, s=40, edgecolors="white", linewidths=0.8, zorder=5)
            ax.set_title(
                f"{title}\nĐộ phủ lưới: {occ*100:.1f}% ({cells}/{total_cells} ô)",
                fontsize=11,
                fontweight="bold",
            )
            ax.set_xlim(0, W)
            ax.set_ylim(H, 0)
            ax.set_xticks([])
            ax.set_yticks([])

        plt.suptitle(
            f"Kiểm chứng A5: So sánh phân bố không gian và độ phủ lưới 10x10 (N={n_keep})",
            fontsize=13,
            fontweight="bold",
            y=0.98,
        )
        plt.tight_layout()

        out_dir = Path(__file__).resolve().parent.parent / "anh" / "r3"
        out_dir.mkdir(parents=True, exist_ok=True)
        out_path = out_dir / "r3_a5_distribution.png"
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"Đã lưu biểu đồ phân bố điểm tại: {out_path}")

        # Lưu kết quả JSON để tiện kiểm tra
        json_path = out_dir / "r3_a5_results.json"
        json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"Đã lưu kết quả đo đạc tại: {json_path}")

    return results


if __name__ == "__main__":
    chay_kiem_chung_a5(n_keep=30, n_cells=10, c_robust=0.9)
