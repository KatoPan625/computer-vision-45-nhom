"""Kịch bản thực thi và trực quan hóa các bài Kiểm chứng B3, B4, B5 - Vai trò R5.

Bao gồm:
- B3: Kiểm chứng đảo thứ tự hạt giống (trước và sau khi chuẩn hóa nhãn).
- B4: So sánh đối chiếu Region Growing (Stack vs Queue) và SRG (đếm pixel khác biệt).
- B5: Kiểm chứng trên ảnh phẳng 2 hạt giống, chứng minh đổi luật phá hòa (tie-breaking)
      làm thay đổi hình dạng đường ranh giới phân vùng.
"""

from __future__ import annotations

import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
import numpy as np

# Import công cụ
PARENT_DIR = Path(__file__).resolve().parent.parent
for r4_candidate in [PARENT_DIR / "r4", PARENT_DIR / "R4"]:
    if r4_candidate.exists() and str(r4_candidate) not in sys.path:
        sys.path.insert(0, str(r4_candidate))

try:
    from r4.region_growing import region_growing_classic, srg
except ImportError:
    from region_growing import region_growing_classic, srg

try:
    from r5.srg_tools import align_labels_by_seeds
except ImportError:
    from srg_tools import align_labels_by_seeds

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def make_gradient_image(height: int = 120, width: int = 180) -> np.ndarray:
    """Tạo ảnh gradient tổng hợp có dải chuyển tiếp mượt và nhiễu nhẹ."""
    rows, cols = np.mgrid[0:height, 0:width]
    transition = np.clip((cols - 70) / 40.0, 0.0, 1.0)
    transition = transition**2 * (3.0 - 2.0 * transition)
    intensity = (
        45.0
        + 160.0 * transition
        + 2.0 * np.sin(rows / 7.0)
        + 1.5 * np.cos(cols / 5.0)
        + 0.8 * np.sin((rows + cols) / 9.0)
    )
    return np.clip(np.rint(intensity), 0, 255).astype(np.uint8)


def run_verification_b3() -> dict[str, int]:
    """Kiểm chứng B3: Đảo thứ tự danh sách hạt giống."""
    print("\n" + "=" * 60)
    print("CHẠY KIỂM CHỨNG B3: ĐẢO THỨ TỰ DANH SÁCH HẠT GIỐNG")
    print("=" * 60)

    image = make_gradient_image()
    seeds_orig = [(60, 25), (60, 155)]
    seeds_inverted = [(60, 155), (60, 25)]

    labels_orig, _ = srg(image, seeds_orig, stale="lazy", tie="insertion")
    labels_inverted, _ = srg(image, seeds_inverted, stale="lazy", tie="insertion")

    # So sánh thô (chưa ánh xạ nhãn)
    diff_raw = int(np.count_nonzero(labels_orig != labels_inverted))

    # Ánh xạ lại nhãn theo hạt giống tương ứng
    labels_inverted_aligned = align_labels_by_seeds(labels_inverted, seeds_inverted, seeds_orig)
    diff_aligned = int(np.count_nonzero(labels_orig != labels_inverted_aligned))

    print(f"Tổng số pixel ảnh: {image.size}")
    print(f"- Số pixel khác nhau khi so sánh thô (chưa đảo ID nhãn): {diff_raw} pixel ({diff_raw / image.size * 100:.2f}%)")
    print(f"- Số pixel khác nhau sau khi ánh xạ chuẩn hóa nhãn: {diff_aligned} pixel ({diff_aligned / image.size * 100:.2f}%)")

    # Lưu hình ảnh đối chiếu B3
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    cmap = ListedColormap(["#3b82f6", "#f97316"])
    norm = BoundaryNorm([-0.5, 0.5, 1.5], cmap.N)

    axes[0].imshow(labels_orig, cmap=cmap, norm=norm)
    axes[0].scatter([25, 155], [60, 60], c=["deepskyblue", "orangered"], edgecolors="black", s=100, marker="*")
    axes[0].set_title("Hạt giống gốc: [S0(trái), S1(phải)]\n(Vùng 0: Xanh, Vùng 1: Cam)")
    axes[0].axis("off")

    axes[1].imshow(labels_inverted, cmap=cmap, norm=norm)
    axes[1].scatter([155, 25], [60, 60], c=["deepskyblue", "orangered"], edgecolors="black", s=100, marker="*")
    axes[1].set_title("Hạt giống đảo ngược: [S1, S0] (Thô)\n(Nhãn bị đảo màu tương ứng)")
    axes[1].axis("off")

    axes[2].imshow(labels_inverted_aligned, cmap=cmap, norm=norm)
    axes[2].scatter([25, 155], [60, 60], c=["deepskyblue", "orangered"], edgecolors="black", s=100, marker="*")
    axes[2].set_title(f"Sau khi ánh xạ chuẩn hóa\n(Số pixel lệch thực chất: {diff_aligned})")
    axes[2].axis("off")

    fig.suptitle("Kiểm chứng B3: Đảo thứ tự danh sách hạt giống", fontsize=14, fontweight="bold")
    fig.tight_layout()
    b3_path = OUTPUT_DIR / "kiem_chung_b3_dao_seed.png"
    fig.savefig(b3_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"-> Đã lưu ảnh minh họa B3 tại: {b3_path.name}")

    return {"diff_raw": diff_raw, "diff_aligned": diff_aligned}


def run_verification_b4(T: float = 20.0) -> dict[str, int]:
    """Kiểm chứng B4: So sánh Region Growing (Stack vs Queue) và SRG."""
    print("\n" + "=" * 60)
    print(f"CHẠY KIỂM CHỨNG B4: SO SÁNH STACK vs QUEUE vs SRG (T={T})")
    print("=" * 60)

    image = make_gradient_image()
    seeds = [(60, 25), (60, 155)]

    stack_labels = region_growing_classic(image, seeds, T=T, order="stack")
    queue_labels = region_growing_classic(image, seeds, T=T, order="queue")
    srg_labels, _ = srg(image, seeds, stale="lazy", tie="insertion")

    diff_stack_queue = int(np.count_nonzero(stack_labels != queue_labels))
    diff_stack_srg = int(np.count_nonzero(stack_labels != srg_labels))
    diff_queue_srg = int(np.count_nonzero(queue_labels != srg_labels))

    print(f"- Cặp Stack – Queue: Lệch {diff_stack_queue} pixel (do thứ tự DFS/LIFO so với BFS/FIFO)")
    print(f"- Cặp Stack – SRG: Lệch {diff_stack_srg} pixel (do Region Growing dừng theo ngưỡng, SRG phân hoạch toàn ảnh)")
    print(f"- Cặp Queue – SRG: Lệch {diff_queue_srg} pixel")

    # Lưu bảng so sánh số liệu
    b4_csv_path = OUTPUT_DIR / "kiem_chung_b4_so_sanh.csv"
    with open(b4_csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["Cặp phương pháp", "Số pixel khác biệt", "Tỉ lệ / Tổng ảnh (%)", "Nhận xét"])
        writer.writerow(["Stack vs Queue", diff_stack_queue, f"{diff_stack_queue / image.size * 100:.2f}%", "Khác nhau ở thứ tự duyệt đường biên"])
        writer.writerow(["Stack vs SRG", diff_stack_srg, f"{diff_stack_srg / image.size * 100:.2f}%", "RG bỏ sót pixel ngoài ngưỡng T, SRG gán toàn bộ"])
        writer.writerow(["Queue vs SRG", diff_queue_srg, f"{diff_queue_srg / image.size * 100:.2f}%", "SRG tối ưu hàng đợi ưu tiên toàn cục"])
    print(f"-> Đã lưu bảng dữ liệu B4 tại: {b4_csv_path.name}")

    return {
        "diff_stack_queue": diff_stack_queue,
        "diff_stack_srg": diff_stack_srg,
        "diff_queue_srg": diff_queue_srg,
    }


def run_verification_b5(height: int = 40, width: int = 60) -> dict[str, int]:
    """Kiểm chứng B5: Ảnh phẳng và quy tắc phá hòa (Tie-breaking)."""
    print("\n" + "=" * 60)
    print("CHẠY KIỂM CHỨNG B5: ẢNH PHẲNG VÀ CÁC QUY TẮC PHÁ HÒA (TIE-BREAKING)")
    print("=" * 60)

    # Tạo ảnh phẳng đồng màu (mọi pixel đều có cường độ 128)
    flat_image = np.full((height, width), 128, dtype=np.uint8)
    seeds = [(height // 2, width // 4), (height // 2, 3 * width // 4)]

    # Chạy 3 luật phá hòa
    labels_ins, _ = srg(flat_image, seeds, tie="insertion")
    labels_ras, _ = srg(flat_image, seeds, tie="raster")
    labels_rnd, _ = srg(flat_image, seeds, tie="random")

    diff_ins_ras = int(np.count_nonzero(labels_ins != labels_ras))
    diff_ins_rnd = int(np.count_nonzero(labels_ins != labels_rnd))
    diff_ras_rnd = int(np.count_nonzero(labels_ras != labels_rnd))

    print(f"Kích thước ảnh phẳng: {height}x{width} = {flat_image.size} pixel")
    print(f"- Lệch giữa Insertion và Raster: {diff_ins_ras} pixel ({diff_ins_ras / flat_image.size * 100:.2f}%)")
    print(f"- Lệch giữa Insertion và Random: {diff_ins_rnd} pixel ({diff_ins_rnd / flat_image.size * 100:.2f}%)")
    print(f"- Lệch giữa Raster và Random:    {diff_ras_rnd} pixel ({diff_ras_rnd / flat_image.size * 100:.2f}%)")
    print("=> KẾT LUẬN: Đổi quy tắc phá hòa làm biến đổi trực tiếp hình dạng đường biên ranh giới!")

    # Trực quan hóa hình ảnh B5
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    cmap = ListedColormap(["#3b82f6", "#f97316"])
    norm = BoundaryNorm([-0.5, 0.5, 1.5], cmap.N)
    rules = [
        (labels_ins, "Quy tắc 'insertion' (FIFO)\nĐường biên cân xứng tự nhiên"),
        (labels_ras, "Quy tắc 'raster' (Quét hàng-cột)\nBị kéo lệch theo hướng quét"),
        (labels_rnd, "Quy tắc 'random' (Ngẫu nhiên tái lập)\nĐường biên gồ ghề ngẫu nhiên"),
    ]

    for ax, (lbls, title) in zip(axes, rules):
        ax.imshow(lbls, cmap=cmap, norm=norm)
        for idx, (r, c) in enumerate(seeds):
            ax.scatter(c, r, marker="*", s=150, c=["white", "yellow"][idx], edgecolors="black", linewidths=1.0)
        ax.set_title(title, fontsize=11)
        ax.axis("off")

    fig.suptitle("Kiểm chứng B5: Phân đoạn trên ảnh phẳng chứng minh vai trò của Phá hòa (Tie-breaking)", fontsize=14, fontweight="bold")
    fig.tight_layout()
    b5_path = OUTPUT_DIR / "kiem_chung_b5_anh_phang_pha_hoa.png"
    fig.savefig(b5_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"-> Đã lưu ảnh minh họa B5 tại: {b5_path.name}")

    return {
        "diff_ins_ras": diff_ins_ras,
        "diff_ins_rnd": diff_ins_rnd,
        "diff_ras_rnd": diff_ras_rnd,
    }


def main() -> None:
    print("BẮT ĐẦU CHẠY TOÀN BỘ KIỂM CHỨNG PHẦN B (R5)...")
    res_b3 = run_verification_b3()
    res_b4 = run_verification_b4()
    res_b5 = run_verification_b5()
    print("\nHOÀN THÀNH TẤT CẢ KIỂM CHỨNG B3, B4, B5!")


if __name__ == "__main__":
    main()
