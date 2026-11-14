"""Kịch bản thực thi toàn bộ Thí nghiệm Phần B (R5.7) cho Huy.

Bao gồm:
1. Thí nghiệm 1: Đối chiếu chuyên sâu Lazy vs Frozen (Đo lường định lượng và trực quan hóa).
2. Thí nghiệm 2: Diễn biến tiến trình lan vùng theo thời gian (srg_step_frames với n_frames=8).
3. Thí nghiệm 3: Bản đồ nhiệt độ nhạy hạt giống (seed_sensitivity heatmap & quét jitter Lazy vs Frozen).
"""

from __future__ import annotations

import csv
from pathlib import Path
import shutil
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap, BoundaryNorm
import numpy as np

# Cho phép import module từ r4 kế bên hoặc root
PARENT_DIR = Path(__file__).resolve().parent.parent
for r4_candidate in [PARENT_DIR / "r4", PARENT_DIR / "R4"]:
    if r4_candidate.exists() and str(r4_candidate) not in sys.path:
        sys.path.insert(0, str(r4_candidate))

try:
    from r4.region_growing import srg
except ImportError:
    from region_growing import srg

try:
    from r5.srg_tools import srg_step_frames, seed_sensitivity
except ImportError:
    from srg_tools import srg_step_frames, seed_sensitivity

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
ANH_OUTPUT_DIR = PARENT_DIR / "anh" / "r5" / "outputs"
ANH_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def make_gradient_image(height: int = 120, width: int = 180) -> np.ndarray:
    """Tạo ảnh gradient có dải chuyển tiếp mượt và các gợn sóng cường độ."""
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


def experiment_lazy_vs_frozen(image: np.ndarray, seeds: list[tuple[int, int]]) -> dict[str, any]:
    """Thí nghiệm 1: So sánh Lazy (trung bình động) vs Frozen (cố định theo seed)."""
    print("\n" + "=" * 60)
    print("THÍ NGHIỆM B.1: ĐỐI CHIẾU LAZY vs FROZEN")
    print("=" * 60)

    lazy_labels, lazy_boundary = srg(image, seeds, stale="lazy", tie="insertion")
    frozen_labels, frozen_boundary = srg(image, seeds, stale="frozen", tie="insertion")

    diff_mask = (lazy_labels != frozen_labels)
    diff_pixels = int(np.count_nonzero(diff_mask))
    diff_percentage = diff_pixels / image.size * 100.0

    print(f"- Số pixel phân chia khác nhau giữa Lazy và Frozen: {diff_pixels} pixel ({diff_percentage:.2f}%)")

    # Quét tham số: Thử nghiệm với các vị trí seed dịch chuyển dọc theo trục X
    sweep_results = []
    col_offsets = range(-20, 25, 5)
    for offset in col_offsets:
        cur_seeds = [(seeds[0][0], seeds[0][1] + offset), (seeds[1][0], seeds[1][1] - offset)]
        l_lbl, _ = srg(image, cur_seeds, stale="lazy")
        f_lbl, _ = srg(image, cur_seeds, stale="frozen")
        cnt = int(np.count_nonzero(l_lbl != f_lbl))
        sweep_results.append((offset, cnt, cnt / image.size * 100.0))

    # Vẽ hình đối chiếu 4 panel
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.5))
    cmap = ListedColormap(["#3b82f6", "#f97316"])
    norm = BoundaryNorm([-0.5, 0.5, 1.5], cmap.N)

    axes[0].imshow(image, cmap="gray", vmin=0, vmax=255)
    for idx, (r, c) in enumerate(seeds):
        axes[0].scatter(c, r, marker="*", s=160, c=["deepskyblue", "orangered"][idx], edgecolors="black")
    axes[0].set_title("Ảnh đầu vào & Hạt giống")
    axes[0].axis("off")

    axes[1].imshow(lazy_labels, cmap=cmap, norm=norm)
    axes[1].set_title("SRG Lazy\n(Cập nhật trung bình động)")
    axes[1].axis("off")

    axes[2].imshow(frozen_labels, cmap=cmap, norm=norm)
    axes[2].set_title("SRG Frozen\n(Cố định theo cường độ seed)")
    axes[2].axis("off")

    # Panel 4: Vùng sai khác
    diff_display = np.zeros((*image.shape, 3), dtype=np.uint8)
    diff_display[lazy_labels == 0] = [59, 130, 246]   # Xanh dương
    diff_display[lazy_labels == 1] = [249, 115, 22]   # Cam
    diff_display[diff_mask] = [239, 68, 68]           # Đỏ đánh dấu vùng tranh chấp khác biệt
    axes[3].imshow(diff_display)
    axes[3].set_title(f"Vùng sai khác (Màu đỏ)\n({diff_pixels} pixel lệch nhau)")
    axes[3].axis("off")

    fig.suptitle("Thí nghiệm B1: So sánh cơ chế thích nghi vùng Lazy vs Frozen", fontsize=14, fontweight="bold")
    fig.tight_layout()
    out_fig = OUTPUT_DIR / "thi_nghiem_b1_lazy_vs_frozen.png"
    fig.savefig(out_fig, dpi=160, bbox_inches="tight")
    fig.savefig(ANH_OUTPUT_DIR / "thi_nghiem_b1_lazy_vs_frozen.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"-> Đã lưu ảnh đối chiếu B1 tại: {out_fig.name}")

    return {
        "diff_pixels": diff_pixels,
        "diff_percentage": diff_percentage,
        "sweep_results": sweep_results,
    }


def experiment_step_frames(image: np.ndarray, seeds: list[tuple[int, int]], n_frames: int = 8) -> list[np.ndarray]:
    """Thí nghiệm 2: Diễn biến lan vùng qua 8 mốc thời gian (12.5% -> 100%)."""
    print("\n" + "=" * 60)
    print(f"THÍ NGHIỆM B.2: TIẾN TRÌNH LAN VÙNG ({n_frames} FRAMES)")
    print("=" * 60)

    frames = srg_step_frames(image, seeds, n_frames=n_frames, stale="lazy", tie="insertion")

    fig, axes = plt.subplots(1, n_frames, figsize=(2.7 * n_frames, 3.8))
    cmap = ListedColormap(["#d1d5db", "#3b82f6", "#f97316"])
    norm = BoundaryNorm([-1.5, -0.5, 0.5, 1.5], cmap.N)

    milestone_pcts = [round(k * 100.0 / n_frames, 1) for k in range(1, n_frames + 1)]

    for idx, (ax, frame, pct) in enumerate(zip(axes, frames, milestone_pcts)):
        ax.imshow(frame, cmap=cmap, norm=norm)
        for s_idx, (r, c) in enumerate(seeds):
            ax.scatter(c, r, marker="*", s=100, c=["deepskyblue", "orangered"][s_idx], edgecolors="black")
        assigned_cnt = int(np.count_nonzero(frame >= 0))
        ax.set_title(f"Mốc {idx+1}: {pct}%\n({assigned_cnt}/{image.size} px)", fontsize=9)
        ax.axis("off")

    fig.suptitle(
        f"Thí nghiệm B2: Trực quan hóa diễn biến phát triển vùng theo thời gian ({n_frames} mốc tiến trình)",
        fontsize=13,
        fontweight="bold",
    )
    fig.tight_layout()
    out_fig = OUTPUT_DIR / "thi_nghiem_b2_step_frames.png"
    fig.savefig(out_fig, dpi=160, bbox_inches="tight")
    fig.savefig(ANH_OUTPUT_DIR / "thi_nghiem_b2_step_frames.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"-> Đã lưu ảnh tiến trình B2 tại: {out_fig.name}")
    return frames


def experiment_seed_sensitivity(
    image: np.ndarray,
    n_trials: int = 20,
    jitter: int = 3,
) -> tuple[np.ndarray, np.ndarray, list[tuple[int, int, int]]]:
    """Thí nghiệm 3: Bản đồ nhiệt độ nhạy hạt giống & quét tham số jitter Lazy vs Frozen."""
    print("\n" + "=" * 60)
    print(f"THÍ NGHIỆM B.3: BẢN ĐỒ NHIỆT ĐỘ NHẠY HẠT GIỐNG (n_trials={n_trials}, jitter=±{jitter}px)")
    print("=" * 60)

    # Đặt hạt giống gần dải biên gradient để kiểm chứng độ nhạy thực tế
    seeds = [(60, 65), (60, 115)]

    fn_lazy = lambda im, s: srg(im, s, stale="lazy")[0]
    fn_frozen = lambda im, s: srg(im, s, stale="frozen")[0]

    sens_lazy = seed_sensitivity(image, seeds, segment_fn=fn_lazy, n_trials=n_trials, jitter=jitter)
    sens_frozen = seed_sensitivity(image, seeds, segment_fn=fn_frozen, n_trials=n_trials, jitter=jitter)

    sens_lazy_px = int(np.count_nonzero(sens_lazy > 0))
    sens_frozen_px = int(np.count_nonzero(sens_frozen > 0))

    print(f"- [Chế độ Lazy]: {sens_lazy_px} pixel bị đổi nhãn (Max: {int(np.max(sens_lazy))}/{n_trials} lần)")
    print(f"- [Chế độ Frozen]: {sens_frozen_px} pixel bị đổi nhãn (Max: {int(np.max(sens_frozen))}/{n_trials} lần)")

    # Quét tham số jitter (Gợi ý Cặp 3: jitter từ 1 đến 10)
    print("\n* Đang quét tham số jitter [1, 2, 3, 5, 8, 10]...")
    jitter_sweep = []
    for j_val in [1, 2, 3, 5, 8, 10]:
        sl = seed_sensitivity(image, seeds, segment_fn=fn_lazy, n_trials=10, jitter=j_val)
        sf = seed_sensitivity(image, seeds, segment_fn=fn_frozen, n_trials=10, jitter=j_val)
        c_l = int(np.count_nonzero(sl > 0))
        c_f = int(np.count_nonzero(sf > 0))
        jitter_sweep.append((j_val, c_l, c_f))
        print(f"  + jitter=±{j_val}px: Lazy = {c_l} px | Frozen = {c_f} px")

    # Trực quan hóa 4 panel (thêm đường cong quét jitter)
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.5))

    # Panel 1: Ảnh gốc và vị trí hạt giống thử nghiệm
    axes[0].imshow(image, cmap="gray", vmin=0, vmax=255)
    for idx, (r, c) in enumerate(seeds):
        circle = plt.Circle((c, r), jitter, color="yellow", fill=False, linestyle="--", linewidth=1.5)
        axes[0].add_patch(circle)
        axes[0].scatter(c, r, marker="*", s=140, c=["deepskyblue", "orangered"][idx], edgecolors="black")
    axes[0].set_title(f"Ảnh đầu vào & Hạt giống gần dải biên\n(Vòng vàng: vùng rung lắc ±{jitter}px)")
    axes[0].axis("off")

    # Panel 2: Heatmap Lazy
    im1 = axes[1].imshow(sens_lazy, cmap="inferno", vmin=0, vmax=max(n_trials, 1))
    axes[1].set_title(f"Độ nhạy SRG Lazy (jitter=±{jitter})\n({sens_lazy_px} px đổi nhãn - Độ bền tuyệt đối)")
    axes[1].axis("off")
    fig.colorbar(im1, ax=axes[1], orientation="vertical", fraction=0.046, pad=0.04)

    # Panel 3: Heatmap Frozen
    im2 = axes[2].imshow(sens_frozen, cmap="inferno", vmin=0, vmax=max(n_trials, 1))
    axes[2].set_title(f"Độ nhạy SRG Frozen (jitter=±{jitter})\n({sens_frozen_px} px đổi nhãn - Nhạy cảm ở dải biên)")
    axes[2].axis("off")
    cbar2 = fig.colorbar(im2, ax=axes[2], orientation="vertical", fraction=0.046, pad=0.04)
    cbar2.set_label(f"Số lần đổi nhãn (trên {n_trials} lần)")

    # Panel 4: Đường cong quét tham số jitter
    j_vals = [item[0] for item in jitter_sweep]
    l_counts = [item[1] for item in jitter_sweep]
    f_counts = [item[2] for item in jitter_sweep]
    axes[3].plot(j_vals, l_counts, marker="o", color="#3b82f6", linewidth=2.0, label="SRG Lazy (μ động)")
    axes[3].plot(j_vals, f_counts, marker="s", color="#ef4444", linewidth=2.0, label="SRG Frozen (I cố định)")
    axes[3].set_title("Quét tham số Jitter vs Số pixel nhạy cảm\n(Gợi ý Cặp 3 - Đề mục 5.1.2)", fontsize=11)
    axes[3].set_xlabel("Bán kính rung lắc Jitter (pixel)")
    axes[3].set_ylabel("Số pixel đổi nhãn")
    axes[3].set_ylim(-5, max(f_counts) + 15)
    axes[3].grid(True, linestyle="--", alpha=0.6)
    axes[3].legend(loc="upper left")

    fig.suptitle(
        "Thí nghiệm B3: Bản đồ nhiệt độ nhạy hạt giống & Quét tham số rung lắc (Lazy vs Frozen)",
        fontsize=14,
        fontweight="bold",
    )
    fig.tight_layout()
    out_fig = OUTPUT_DIR / "thi_nghiem_b3_seed_sensitivity.png"
    fig.savefig(out_fig, dpi=160, bbox_inches="tight")
    fig.savefig(ANH_OUTPUT_DIR / "thi_nghiem_b3_seed_sensitivity.png", dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"-> Đã lưu ảnh bản đồ nhiệt B3 tại: {out_fig.name}")

    return sens_lazy, sens_frozen, jitter_sweep


def save_summary_metrics(
    res_b1: dict,
    sens_lazy: np.ndarray,
    sens_frozen: np.ndarray,
    total_pixels: int,
    n_trials: int,
    jitter_sweep: list[tuple[int, int, int]],
) -> None:
    """Lưu bảng tổng hợp số liệu đo lường cho toàn bộ Phần B vào CSV."""
    csv_path = OUTPUT_DIR / "thi_nghiem_b_tong_hop_so_lieu.csv"
    with open(csv_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["Tham số / Đại lượng đo", "Giá trị", "Đơn vị / Ghi chú"])
        writer.writerow(["Tổng số pixel ảnh", total_pixels, "pixel"])
        writer.writerow(["Số pixel lệch giữa Lazy và Frozen", res_b1["diff_pixels"], f"pixel ({res_b1['diff_percentage']:.2f}%)"])
        writer.writerow(["Số pixel nhạy cảm ở chế độ Lazy", int(np.count_nonzero(sens_lazy > 0)), f"pixel ({np.count_nonzero(sens_lazy > 0) / total_pixels * 100:.2f}%)"])
        writer.writerow(["Số pixel nhạy cảm ở chế độ Frozen", int(np.count_nonzero(sens_frozen > 0)), f"pixel ({np.count_nonzero(sens_frozen > 0) / total_pixels * 100:.2f}%)"])
        writer.writerow(["Độ nhạy cực đại (Lazy)", f"{int(np.max(sens_lazy))}/{n_trials}", "Số lần đổi nhãn cao nhất"])
        writer.writerow(["Độ nhạy cực đại (Frozen)", f"{int(np.max(sens_frozen))}/{n_trials}", "Số lần đổi nhãn cao nhất"])
        writer.writerow([])
        writer.writerow(["Độ lệch vị trí Seed (Offset X)", "Số pixel lệch Lazy-Frozen", "Tỉ lệ lệch (%)"])
        for off, cnt, pct in res_b1["sweep_results"]:
            writer.writerow([off, cnt, f"{pct:.2f}%"])
        writer.writerow([])
        writer.writerow(["Bán kính Jitter (px)", "Pixel nhạy cảm Lazy", "Pixel nhạy cảm Frozen"])
        for j_val, c_l, c_f in jitter_sweep:
            writer.writerow([j_val, c_l, c_f])
    shutil.copyfile(csv_path, ANH_OUTPUT_DIR / "thi_nghiem_b_tong_hop_so_lieu.csv")
    print(f"-> Đã xuất bảng số liệu tổng hợp tại: {csv_path.name}")


def main() -> None:
    print("BẮT ĐẦU CHẠY TOÀN BỘ THÍ NGHIỆM PHẦN B (R5)...")
    image = make_gradient_image()
    seeds = [(60, 25), (60, 155)]

    res_b1 = experiment_lazy_vs_frozen(image, seeds)
    experiment_step_frames(image, seeds, n_frames=8)
    sens_lazy, sens_frozen, jitter_sweep = experiment_seed_sensitivity(image, n_trials=20, jitter=3)
    save_summary_metrics(res_b1, sens_lazy, sens_frozen, image.size, n_trials=20, jitter_sweep=jitter_sweep)

    print("\nHOÀN TẤT TOÀN BỘ THÍ NGHIỆM B! TOÀN BỘ KẾT QUẢ ĐÃ ĐƯỢC LƯU TRONG THƯ MỤC OUTPUTS.")


if __name__ == "__main__":
    main()
