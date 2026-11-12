"""Cài đặt Region Growing cổ điển và Seeded Region Growing (SRG)."""

from __future__ import annotations

from collections import deque
import math
import random
import heapq
from itertools import count
from typing import Iterable

import numpy as np


Coordinate = tuple[int, int]


def _as_gray_image(img: np.ndarray) -> np.ndarray:
    image = np.asarray(img)
    if image.ndim != 2 or not image.size:
        raise ValueError("img must be a non-empty 2-D grayscale array")
    if image.dtype.kind not in "uif":
        raise TypeError("img must contain real numeric intensities")
    image = image.astype(np.float64, copy=False)
    if not np.isfinite(image).all():
        raise ValueError("img must contain only finite intensities")
    return image


def _normalize_seeds(seeds: Iterable[Coordinate], shape: tuple[int, int]) -> list[Coordinate]:
    try:
        points = np.asarray(seeds)
    except (TypeError, ValueError) as exc:
        raise ValueError("seeds must be one (row, col) pair or a sequence of pairs") from exc

    if points.ndim == 1 and points.shape == (2,):
        points = points.reshape(1, 2)
    if points.ndim != 2 or points.shape[1] != 2 or points.shape[0] == 0:
        raise ValueError("seeds must be one (row, col) pair or a non-empty sequence of pairs")
    if points.dtype.kind not in "iu" and (
        points.dtype.kind != "f"
        or not np.isfinite(points).all()
        or not np.equal(points, np.floor(points)).all()
    ):
        raise ValueError("seed coordinates must be integers")

    normalized = [(int(row), int(col)) for row, col in points]
    height, width = shape
    for row, col in normalized:
        if not (0 <= row < height and 0 <= col < width):
            raise ValueError(f"seed {(row, col)} is outside image bounds {shape}")
    if len(set(normalized)) != len(normalized):
        raise ValueError("seed coordinates must be distinct")
    return normalized


def _neighbors(row: int, col: int, shape: tuple[int, int], connectivity: int) -> Iterable[Coordinate]:
    height, width = shape
    offsets = ((-1, 0), (0, -1), (0, 1), (1, 0))
    if connectivity == 8:
        offsets += ((-1, -1), (-1, 1), (1, -1), (1, 1))
    for dr, dc in offsets:
        nr, nc = row + dr, col + dc
        if 0 <= nr < height and 0 <= nc < width:
            yield nr, nc


def _validate_connectivity(connectivity: int) -> None:
    if isinstance(connectivity, bool) or connectivity not in (4, 8):
        raise ValueError("connectivity must be 4 or 8")


def region_growing_classic(img: np.ndarray, seeds: Iterable[Coordinate], T: float, order: str = "stack") -> np.ndarray:
    """Phát triển vùng theo ngưỡng, dùng ngăn xếp LIFO hoặc hàng đợi FIFO.

    Hạt giống có tọa độ (hàng, cột) và được gán nhãn theo thứ tự đầu vào.
    Một pixel được thêm vào vùng nếu độ lệch cường độ so với trung bình vùng
    hiện tại không vượt quá T. Pixel không đạt ngưỡng được giữ nhãn -1.
    """
    image = _as_gray_image(img)
    seed_points = _normalize_seeds(seeds, image.shape)
    if isinstance(T, bool) or not isinstance(T, (int, float, np.number)) or not math.isfinite(float(T)) or T < 0:
        raise ValueError("T must be a finite non-negative number")
    if order not in ("stack", "queue"):
        raise ValueError("order must be 'stack' or 'queue'")

    labels = np.full(image.shape, -1, dtype=np.int32)
    means = np.empty(len(seed_points), dtype=np.float64)
    counts = np.ones(len(seed_points), dtype=np.int64)
    for label, (row, col) in enumerate(seed_points):
        labels[row, col] = label
        means[label] = image[row, col]

    if order == "stack":
        frontier = list(seed_points)
        pop = frontier.pop
    else:
        frontier = deque(seed_points)
        pop = frontier.popleft

    while frontier:
        row, col = pop()
        label = int(labels[row, col])
        for nr, nc in _neighbors(row, col, image.shape, 4):
            if labels[nr, nc] != -1 or abs(image[nr, nc] - means[label]) > T:
                continue
            labels[nr, nc] = label
            counts[label] += 1
            means[label] += (image[nr, nc] - means[label]) / counts[label]
            frontier.append((nr, nc))
    return labels


def srg(
    img: np.ndarray,
    seeds: Iterable[Coordinate],
    connectivity: int = 4,
    stale: str = "lazy",
    tie: str = "insertion",
) -> tuple[np.ndarray, np.ndarray]:
    """Phân đoạn ảnh bằng SRG với hàng đợi ưu tiên toàn cục.

    ``stale='lazy'`` tính độ tương phản theo trung bình vùng hiện tại; nếu độ
    ưu tiên hoặc vùng phù hợp nhất thay đổi thì cập nhật lại phần tử trong
    hàng đợi. ``'frozen'`` tính độ tương phản theo cường độ của hạt giống.
    Khi các pixel đồng độ ưu tiên, thứ tự xử lý được xác định theo thứ tự
    thêm vào hàng đợi, vị trí raster hoặc thứ tự giả ngẫu nhiên có thể tái lập.
    """
    image = _as_gray_image(img)
    seed_points = _normalize_seeds(seeds, image.shape)
    _validate_connectivity(connectivity)
    if stale not in ("lazy", "frozen"):
        raise ValueError("stale must be 'lazy' or 'frozen'")
    if tie not in ("insertion", "raster", "random"):
        raise ValueError("tie must be 'insertion', 'raster', or 'random'")

    height, width = image.shape
    labels = np.full(image.shape, -1, dtype=np.int32)
    boundary_mask = np.zeros(image.shape, dtype=bool)
    means = np.zeros(len(seed_points), dtype=np.float64)
    counts = np.zeros(len(seed_points), dtype=np.int64)
    seed_values = np.empty(len(seed_points), dtype=np.float64)
    for label, (row, col) in enumerate(seed_points):
        labels[row, col] = label
        value = image[row, col]
        means[label] = seed_values[label] = value
        counts[label] = 1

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
        if len(adjacent_labels) > 1:
            boundary_mask[row, col] = True
        reference = seed_values if stale == "frozen" else means
        delta, owner = min((abs(image[row, col] - reference[label]), label) for label in adjacent_labels)
        return float(delta), owner

    def push_candidate(row: int, col: int) -> None:
        if labels[row, col] >= 0:
            return
        current = candidate(row, col)
        if current is None:
            return
        delta, owner = current
        if active[row, col] and queued_owner[row, col] == owner and math.isclose(
            queued_delta[row, col], delta, rel_tol=0.0, abs_tol=1e-12
        ):
            return

        versions[row, col] += 1
        version = int(versions[row, col])
        active[row, col] = True
        queued_delta[row, col] = delta
        queued_owner[row, col] = owner
        flat_index = row * width + col
        if tie == "insertion":
            tie_rank = next(serials)
        elif tie == "raster":
            tie_rank = flat_index
        else:
            tie_rank = random_rank[flat_index]
        serial = next(serials)
        heapq.heappush(heap, (delta, tie_rank, serial, row, col, owner, version))

    for row, col in seed_points:
        for nr, nc in _neighbors(row, col, image.shape, connectivity):
            push_candidate(nr, nc)

    while heap:
        stored_delta, _, _, row, col, stored_owner, version = heapq.heappop(heap)
        if labels[row, col] >= 0 or not active[row, col] or versions[row, col] != version:
            continue

        current = candidate(row, col)
        if current is None:
            active[row, col] = False
            continue
        current_delta, current_owner = current
        if current_owner != stored_owner or not math.isclose(
            current_delta, stored_delta, rel_tol=0.0, abs_tol=1e-12
        ):
            push_candidate(row, col)
            continue

        active[row, col] = False
        labels[row, col] = current_owner
        counts[current_owner] += 1
        means[current_owner] += (image[row, col] - means[current_owner]) / counts[current_owner]
        for nr, nc in _neighbors(row, col, image.shape, connectivity):
            push_candidate(nr, nc)

    if np.any(labels < 0):
        raise RuntimeError("SRG failed to assign every pixel; check image connectivity and seeds")
    return labels, boundary_mask
