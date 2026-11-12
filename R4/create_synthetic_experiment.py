"""Tao anh tong hop va ket qua thi nghiem Region Growing/SRG cho R4."""

from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.colors import BoundaryNorm, ListedColormap
import numpy as np

from region_growing import region_growing_classic, srg


ROOT = Path(__file__).resolve().parent
IMAGE_PATH = ROOT / "synthetic_gradient.png"
FIGURE_PATH = ROOT / "segmentation_comparison.png"
METRICS_PATH = ROOT / "threshold_sweep.csv"
SWEEP_FIGURE_PATH = ROOT / "threshold_sweep.png"
TIE_FIGURE_PATH = ROOT / "flat_image_ties.png"
HEIGHT = 120
WIDTH = 180
SEEDS = [(HEIGHT // 2, 25), (HEIGHT // 2, 155)]
THRESHOLDS = (0, 5, 10, 15, 20, 25, 30, 40, 50, 60, 80, 100)
DISPLAY_THRESHOLD = 20


def make_synthetic_image() -> np.ndarray:
    rows, cols = np.mgrid[0:HEIGHT, 0:WIDTH]
    transition = np.clip((cols - 70) / 40, 0.0, 1.0)
    transition = transition**2 * (3.0 - 2.0 * transition)
    intensity = (
        45.0
        + 160.0 * transition
        + 2.0 * np.sin(rows / 7.0)
        + 1.5 * np.cos(cols / 5.0)
        + 0.8 * np.sin((rows + cols) / 9.0)
    )
    return np.clip(np.rint(intensity), 0, 255).astype(np.uint8)


def save_input_image(image: np.ndarray) -> None:
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.imshow(image, cmap="gray", vmin=0, vmax=255)
    for index, (row, col) in enumerate(SEEDS):
        ax.scatter(col, row, marker="*", s=190, c=("deepskyblue", "orangered")[index],
                   edgecolors="black", linewidths=0.8, label=f"Hạt giống {index}")
    ax.set_title("Ảnh xám tổng hợp: hai vùng và dải chuyển tiếp")
    ax.axis("off")
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(IMAGE_PATH, dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_comparison(
    image: np.ndarray,
    stack_labels: np.ndarray,
    queue_labels: np.ndarray,
    srg_labels: np.ndarray,
    boundary_mask: np.ndarray,
) -> None:
    fig, axes = plt.subplots(1, 5, figsize=(19, 5))
    axes[0].imshow(image, cmap="gray", vmin=0, vmax=255)
    axes[0].set_title("Ảnh đầu vào\n(hai hạt giống)")
    for index, (row, col) in enumerate(SEEDS):
        axes[0].scatter(
            col, row, marker="*", s=140, c=("deepskyblue", "orangered")[index],
            edgecolors="black", linewidths=0.7,
        )

    labels_cmap = ListedColormap(["#d1d5db", "#3b82f6", "#f97316"])
    labels_norm = BoundaryNorm([-1.5, -0.5, 0.5, 1.5], labels_cmap.N)
    panels = (
        (stack_labels, f"Region Growing - stack\nT={DISPLAY_THRESHOLD}"),
        (queue_labels, f"Region Growing - queue\nT={DISPLAY_THRESHOLD}"),
        (srg_labels, "SRG - lazy\nkhông cần ngưỡng T"),
    )
    for ax, (labels, title) in zip(axes[1:4], panels):
        ax.imshow(labels, cmap=labels_cmap, norm=labels_norm, interpolation="nearest")
        for index, (row, col) in enumerate(SEEDS):
            ax.scatter(
                col, row, marker="*", s=140, c=("deepskyblue", "orangered")[index],
                edgecolors="black", linewidths=0.7,
            )
        ax.set_title(title)

    axes[4].imshow(boundary_mask, cmap="gray", interpolation="nearest", vmin=0, vmax=1)
    axes[4].set_title(f"SRG boundary_mask\n{np.count_nonzero(boundary_mask)} pixel")
    for ax in axes:
        ax.axis("off")
    fig.suptitle("So sánh phân đoạn và mặt nạ biên trên cùng ảnh tổng hợp", fontsize=15)
    fig.tight_layout()
    fig.savefig(FIGURE_PATH, dpi=160, bbox_inches="tight")
    plt.close(fig)


def save_threshold_sweep(
    image: np.ndarray, srg_labels: np.ndarray
) -> list[tuple[int, int, int, int, int, int]]:
    rows = []
    for threshold in THRESHOLDS:
        stack_labels = region_growing_classic(image, SEEDS, threshold, order="stack")
        queue_labels = region_growing_classic(image, SEEDS, threshold, order="queue")
        rows.append(
            (
                threshold,
                int(np.count_nonzero(stack_labels >= 0)),
                int(np.count_nonzero(queue_labels >= 0)),
                int(np.count_nonzero(stack_labels != queue_labels)),
                int(np.count_nonzero(stack_labels != srg_labels)),
                int(np.count_nonzero(queue_labels != srg_labels)),
            )
        )

    with METRICS_PATH.open("w", newline="", encoding="utf-8-sig") as file:
        writer = csv.writer(file)
        writer.writerow(
            (
                "T",
                "stack_labeled_pixels",
                "queue_labeled_pixels",
                "stack_queue_different_pixels",
                "stack_srg_different_pixels",
                "queue_srg_different_pixels",
            )
        )
        writer.writerows(rows)

    thresholds = [row[0] for row in rows]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for column, label in ((1, "stack"), (2, "queue")):
        axes[0].plot(
            thresholds,
            [row[column] / image.size * 100 for row in rows],
            marker="o",
            label=label,
        )
    axes[0].set_title("Độ phủ pixel theo ngưỡng T")
    axes[0].set_xlabel("Ngưỡng T")
    axes[0].set_ylabel("Pixel được gán nhãn (%)")
    axes[0].set_ylim(0, 105)
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    axes[1].plot(
        thresholds,
        [row[3] for row in rows],
        marker="o",
        label="stack - queue",
    )
    axes[1].plot(
        thresholds,
        [row[4] for row in rows],
        marker="o",
        label="stack - SRG",
    )
    axes[1].set_title("Số pixel khác nhãn")
    axes[1].set_xlabel("Ngưỡng T")
    axes[1].set_ylabel("Pixel khác nhãn")
    axes[1].legend()
    axes[1].grid(alpha=0.3)
    fig.suptitle("Quét ngưỡng trên ảnh tổng hợp 120×180", fontsize=14)
    fig.tight_layout()
    fig.savefig(SWEEP_FIGURE_PATH, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return rows


def save_flat_tie_comparison() -> dict[str, tuple[int, int]]:
    image = np.zeros((3, 5), dtype=np.uint8)
    seeds = [(1, 0), (1, 4)]
    colors = ListedColormap(["#3b82f6", "#f97316"])
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.5))
    counts_by_policy = {}
    for ax, tie in zip(axes, ("insertion", "raster", "random")):
        labels, _ = srg(image, seeds, tie=tie)
        counts = np.bincount(labels.ravel(), minlength=len(seeds))
        counts_by_policy[tie] = (int(counts[0]), int(counts[1]))
        ax.imshow(labels, cmap=colors, vmin=0, vmax=1, interpolation="nearest")
        for index, (row, col) in enumerate(seeds):
            ax.scatter(
                col,
                row,
                marker="*",
                s=130,
                c=("deepskyblue", "orangered")[index],
                edgecolors="black",
                linewidths=0.7,
            )
        ax.set_title(f"{tie}\nnhãn 0/1: {counts[0]}/{counts[1]}")
        ax.set_xticks(range(image.shape[1]))
        ax.set_yticks(range(image.shape[0]))
        ax.grid(color="white", linewidth=1)
    fig.suptitle("SRG trên ảnh phẳng 3×5: kết quả phụ thuộc quy tắc đồng hạng")
    fig.tight_layout()
    fig.savefig(TIE_FIGURE_PATH, dpi=160, bbox_inches="tight")
    plt.close(fig)
    return counts_by_policy


def main() -> None:
    image = make_synthetic_image()
    stack_labels = region_growing_classic(image, SEEDS, DISPLAY_THRESHOLD, order="stack")
    queue_labels = region_growing_classic(image, SEEDS, DISPLAY_THRESHOLD, order="queue")
    srg_labels, boundary_mask = srg(
        image, SEEDS, connectivity=4, stale="lazy", tie="insertion"
    )

    assert srg_labels.shape == image.shape
    assert srg_labels.dtype == np.int32
    assert boundary_mask.shape == image.shape
    assert boundary_mask.dtype == np.bool_
    assert np.all(srg_labels >= 0), "SRG must label every pixel (B1)"
    assert np.unique(srg_labels).size == len(SEEDS), "SRG must preserve seed count (B2)"
    assert all(srg_labels[seed] == index for index, seed in enumerate(SEEDS))
    assert np.any(boundary_mask), "The selected image should expose competing boundaries"

    reversed_labels, _ = srg(
        image, list(reversed(SEEDS)), connectivity=4, stale="lazy", tie="insertion"
    )
    reversed_labels = len(SEEDS) - 1 - reversed_labels
    seed_order_differences = int(np.count_nonzero(srg_labels != reversed_labels))
    assert seed_order_differences == 0, "SRG changed beyond a label-ID permutation (B3)"

    save_input_image(image)
    save_comparison(image, stack_labels, queue_labels, srg_labels, boundary_mask)
    sweep_rows = save_threshold_sweep(image, srg_labels)
    tie_counts = save_flat_tie_comparison()

    print(f"Da tao anh: {IMAGE_PATH.name} ({HEIGHT}x{WIDTH}, grayscale)")
    print(f"Da tao hinh so sanh: {FIGURE_PATH.name}")
    print(f"Da tao bang do tham so: {METRICS_PATH.name}")
    print(f"Da tao bieu do quet nguong: {SWEEP_FIGURE_PATH.name}")
    print(f"Da tao so sanh dong hang anh phang: {TIE_FIGURE_PATH.name}")
    print(
        f"B1-B2: {srg_labels.size} pixel da gan nhan; "
        f"{np.unique(srg_labels).size} nhan cho {len(SEEDS)} hat giong."
    )
    print(
        f"B3: so pixel khac sau khi doi chieu nhan theo thu tu seed: "
        f"{seed_order_differences}."
    )
    print(f"T={DISPLAY_THRESHOLD}: stack-queue khac nhau "
          f"{np.count_nonzero(stack_labels != queue_labels)} pixel.")
    print(f"T={DISPLAY_THRESHOLD}: stack-SRG khac nhau "
          f"{np.count_nonzero(stack_labels != srg_labels)} pixel.")
    print(f"T={DISPLAY_THRESHOLD}: queue-SRG khac nhau "
          f"{np.count_nonzero(queue_labels != srg_labels)} pixel.")
    print(f"boundary_mask: {np.count_nonzero(boundary_mask)} pixel.")
    print(f"Anh phang, so pixel nhan 0/1: {tie_counts}.")
    for row in sweep_rows:
        print(
            f"T={row[0]}: stack/queue da gan nhan {row[1]}/{row[2]} pixel; "
            f"stack-queue khac {row[3]} pixel."
        )


if __name__ == "__main__":
    main()
