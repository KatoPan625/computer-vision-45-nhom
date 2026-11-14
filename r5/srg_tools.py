"""Cài đặt các công cụ mở rộng và đo lường cho Seeded Region Growing (SRG) - Phần R5.

Bao gồm:
- srg_step_frames: Trích xuất các snapshot của nhãn qua các mốc tiến trình phát triển vùng.
- seed_sensitivity: Đánh giá độ nhạy cảm của phân đoạn ảnh khi làm rung lắc vị trí hạt giống.
- align_labels_by_seeds: Chuẩn hóa/ánh xạ lại nhãn giữa hai lần chạy khi thay đổi thứ tự hạt giống.
"""

from __future__ import annotations

import heapq
import math
from itertools import count
from pathlib import Path
import random
import sys
from typing import Callable, Iterable

import numpy as np

# Cho phép import module từ thư mục r4 kế bên hoặc từ root
PARENT_DIR = Path(__file__).resolve().parent.parent
for r4_candidate in [PARENT_DIR / "r4", PARENT_DIR / "R4"]:
    if r4_candidate.exists() and str(r4_candidate) not in sys.path:
        sys.path.insert(0, str(r4_candidate))

try:
    from r4.region_growing import (
        Coordinate,
        _as_gray_image,
        _neighbors,
        _normalize_seeds,
        _validate_connectivity,
        region_growing_classic,
        srg,
    )
except ImportError:
    from region_growing import (
        Coordinate,
        _as_gray_image,
        _neighbors,
        _normalize_seeds,
        _validate_connectivity,
        region_growing_classic,
        srg,
    )


def srg_step_frames(
    img: np.ndarray,
    seeds: Iterable[Coordinate],
    n_frames: int = 8,
    **kwargs,
) -> list[np.ndarray]:
    """Phân đoạn ảnh bằng SRG và trích xuất các mốc tiến trình lan vùng.

    Tham số:
        img: Ảnh xám đầu vào (2 chiều).
        seeds: Danh sách tọa độ hạt giống (row, col).
        n_frames: Số lượng khung hình nhãn cần trích xuất (mặc định 8, tối thiểu 1).
        **kwargs: Chuyển tiếp cho srg (connectivity=4, stale='lazy', tie='insertion').

    Trả về:
        Danh sách n_frames ma trận nhãn (mỗi ma trận có shape bằng ảnh đầu vào, int32).
        Frame k được ghi nhận tại mốc k/n_frames (k = 1..n_frames), frame cuối = 100%.
        Các pixel chưa được gán nhãn ở các frame trung gian mang giá trị -1.
    """
    if n_frames < 1:
        raise ValueError("n_frames phải >= 1 để thể hiện được tiến trình phát triển")

    connectivity = kwargs.pop("connectivity", 4)
    stale = kwargs.pop("stale", "lazy")
    tie = kwargs.pop("tie", "insertion")
    if kwargs:
        raise TypeError(f"srg_step_frames() nhận tham số không hợp lệ: {list(kwargs.keys())}")

    image = _as_gray_image(img)
    seed_points = _normalize_seeds(seeds, image.shape)
    _validate_connectivity(connectivity)
    if stale not in ("lazy", "frozen"):
        raise ValueError("stale must be 'lazy' or 'frozen'")
    if tie not in ("insertion", "raster", "random"):
        raise ValueError("tie must be 'insertion', 'raster', or 'random'")

    height, width = image.shape
    total_pixels = height * width
    num_seeds = len(seed_points)

    labels = np.full(image.shape, -1, dtype=np.int32)
    means = np.zeros(num_seeds, dtype=np.float64)
    counts = np.zeros(num_seeds, dtype=np.int64)
    seed_values = np.empty(num_seeds, dtype=np.float64)

    for label, (row, col) in enumerate(seed_points):
        labels[row, col] = label
        val = image[row, col]
        means[label] = seed_values[label] = val
        counts[label] = 1

    # Các mốc tiến trình k / n_frames với k = 1..n_frames (frame cuối = 100%)
    milestones = [
        int(round(k * total_pixels / n_frames))
        for k in range(1, n_frames + 1)
    ]
    milestones[-1] = total_pixels

    frames: list[np.ndarray] = []
    next_milestone_idx = 0
    assigned_pixels = num_seeds

    # Nếu số lượng hạt giống ban đầu đã đạt hoặc vượt mốc đầu tiên
    while next_milestone_idx < n_frames - 1 and assigned_pixels >= milestones[next_milestone_idx]:
        frames.append(labels.copy())
        next_milestone_idx += 1

    random_rank: dict[int, int] = {}
    if tie == "random":
        pixel_order = list(range(height * width))
        random.Random(0).shuffle(pixel_order)
        random_rank = {pixel: rank for rank, pixel in enumerate(pixel_order)}

    serials = count()
    versions = np.zeros(image.shape, dtype=np.int64)
    active = np.zeros(image.shape, dtype=bool)
    queued_delta = np.zeros(image.shape, dtype=np.float64)
    queued_owner = np.full(image.shape, -1, dtype=np.int32)
    heap: list[tuple[float, int, int, int, int, int, int]] = []

    def candidate(row: int, col: int) -> tuple[float, int] | None:
        adjacent_labels = {
            int(labels[nr, nc])
            for nr, nc in _neighbors(row, col, image.shape, connectivity)
            if labels[nr, nc] >= 0
        }
        if not adjacent_labels:
            return None
        reference = seed_values if stale == "frozen" else means
        delta, owner = min((abs(image[row, col] - reference[lbl]), lbl) for lbl in adjacent_labels)
        return float(delta), owner

    def push_candidate(row: int, col: int) -> None:
        if labels[row, col] >= 0:
            return
        curr = candidate(row, col)
        if curr is None:
            return
        delta, owner = curr
        if active[row, col] and queued_owner[row, col] == owner and math.isclose(
            queued_delta[row, col], delta, rel_tol=0.0, abs_tol=1e-12
        ):
            return

        versions[row, col] += 1
        ver = int(versions[row, col])
        active[row, col] = True
        queued_delta[row, col] = delta
        queued_owner[row, col] = owner
        flat_idx = row * width + col
        if tie == "insertion":
            tie_rank = next(serials)
        elif tie == "raster":
            tie_rank = flat_idx
        else:
            tie_rank = random_rank[flat_idx]
        serial = next(serials)
        heapq.heappush(heap, (delta, tie_rank, serial, row, col, owner, ver))

    for row, col in seed_points:
        for nr, nc in _neighbors(row, col, image.shape, connectivity):
            push_candidate(nr, nc)

    while heap:
        stored_delta, _, _, row, col, stored_owner, version = heapq.heappop(heap)
        if labels[row, col] >= 0 or not active[row, col] or versions[row, col] != version:
            continue

        curr = candidate(row, col)
        if curr is None:
            active[row, col] = False
            continue
        curr_delta, curr_owner = curr
        if curr_owner != stored_owner or not math.isclose(
            curr_delta, stored_delta, rel_tol=0.0, abs_tol=1e-12
        ):
            push_candidate(row, col)
            continue

        active[row, col] = False
        labels[row, col] = curr_owner
        counts[curr_owner] += 1
        means[curr_owner] += (image[row, col] - means[curr_owner]) / counts[curr_owner]
        assigned_pixels += 1

        # Ghi nhận frame khi đạt mốc tiến trình
        while next_milestone_idx < n_frames - 1 and assigned_pixels >= milestones[next_milestone_idx]:
            frames.append(labels.copy())
            next_milestone_idx += 1

        for nr, nc in _neighbors(row, col, image.shape, connectivity):
            push_candidate(nr, nc)

    if np.any(labels < 0):
        raise RuntimeError("SRG không thể gán nhãn toàn bộ ảnh; kiểm tra liên thông và hạt giống")

    # Lưu frame cuối cùng (100% hoàn tất) và bảo đảm đủ n_frames
    while len(frames) < n_frames:
        frames.append(labels.copy())

    return frames


def seed_sensitivity(
    img: np.ndarray,
    seeds: Iterable[Coordinate],
    segment_fn: Callable[[np.ndarray, list[Coordinate]], np.ndarray],
    n_trials: int = 20,
    jitter: int = 3,
) -> np.ndarray:
    """Đo lường độ nhạy cảm của thuật toán phân đoạn ảnh khi dịch chuyển nhẹ hạt giống.

    Tham số:
        img: Ảnh xám đầu vào.
        seeds: Danh sách tọa độ hạt giống gốc.
        segment_fn: Hàm nhận (img, seeds) và trả về nhãn labels (bắt buộc).
        n_trials: Số lần chạy lặp lại với các hạt giống bị nhiễu (mặc định 20).
        jitter: Bán kính rung lắc tối đa xung quanh tọa độ gốc (|dr| <= jitter, |dc| <= jitter, mặc định 3).

    Trả về:
        Mảng số nguyên 2 chiều (int32) cùng kích thước ảnh, đếm số lần mỗi pixel
        bị đổi nhãn trên n_trials lần thử so với kết quả của hạt giống gốc.
    """
    if n_trials < 1:
        raise ValueError("n_trials phải >= 1")
    if jitter < 0:
        raise ValueError("jitter phải >= 0")

    image = _as_gray_image(img)
    base_seeds = _normalize_seeds(seeds, image.shape)
    height, width = image.shape

    # Chạy cơ sở với hạt giống gốc
    base_res = segment_fn(image, base_seeds)
    base_labels = base_res[0] if isinstance(base_res, tuple) else base_res
    if base_labels.shape != image.shape:
        raise ValueError("Kết quả từ segment_fn không khớp kích thước ảnh")

    diff_counts = np.zeros(image.shape, dtype=np.int32)

    for trial in range(n_trials):
        rng = np.random.default_rng(trial)
        perturbed_seeds: list[Coordinate] = []
        used_coords = set()
        for r, c in base_seeds:
            if jitter == 0:
                chosen_coord = (r, c)
            else:
                chosen_coord = (r, c)
                for _ in range(50):
                    dr = int(rng.integers(-jitter, jitter + 1))
                    dc = int(rng.integers(-jitter, jitter + 1))
                    nr = int(np.clip(r + dr, 0, height - 1))
                    nc = int(np.clip(c + dc, 0, width - 1))
                    if (nr, nc) not in used_coords:
                        chosen_coord = (nr, nc)
                        break
            used_coords.add(chosen_coord)
            perturbed_seeds.append(chosen_coord)

        trial_res = segment_fn(image, perturbed_seeds)
        trial_labels = trial_res[0] if isinstance(trial_res, tuple) else trial_res
        diff_mask = (trial_labels != base_labels)
        diff_counts += diff_mask.astype(np.int32)

    return diff_counts


def align_labels_by_seeds(
    source_labels: np.ndarray,
    source_seeds: list[Coordinate],
    target_seeds: list[Coordinate],
) -> np.ndarray:
    """Ánh xạ lại các nhãn trong source_labels theo vị trí hạt giống tương ứng trong target_seeds.

    Giúp so sánh kết quả phân đoạn khi thay đổi thứ tự hạt giống (Kiểm chứng B3),
    tránh việc đếm sai chỉ vì ID số nguyên của nhãn bị hoán đổi.
    """
    if len(source_seeds) != len(target_seeds):
        raise ValueError("Số lượng hạt giống phải bằng nhau")

    # Tìm ánh xạ từ nhãn nguồn (src_idx) sang nhãn đích (tgt_idx)
    mapping = {}
    for src_idx, src_pt in enumerate(source_seeds):
        if src_pt not in target_seeds:
            raise ValueError(f"Hạt giống {src_pt} không tìm thấy trong target_seeds")
        tgt_idx = target_seeds.index(src_pt)
        mapping[src_idx] = tgt_idx

    aligned = np.full_like(source_labels, -1)
    for src_idx, tgt_idx in mapping.items():
        aligned[source_labels == src_idx] = tgt_idx

    # Giữ nguyên các pixel không thuộc vùng (-1)
    aligned[source_labels == -1] = -1
    return aligned
