"""Mô-đun tính độ lặp lại (repeatability) cho đặc trưng điểm - Vai trò R3.

Theo quy ước giao diện chung tại docs/INTERFACE.md (Mục 11 & 18, Mục 9):
- Hàm: repeatability(pts_a, pts_b, transform, img_shape, eps=3.0)
- Tọa độ: (row, col), gốc trên-trái.
- transform: hàm (row, col) ở ảnh A -> (row', col') ở ảnh B (số thực).
- img_shape: kích thước ảnh B (H, W) hoặc (H, W, ...).
- eps: ngưỡng khoảng cách Euclidean (mặc định 3.0 pixel).
- Chỉ xét các điểm A có hình chiếu nằm trong miền ảnh B:
  0 <= row' <= H - 1 và 0 <= col' <= W - 1.
- Một điểm được coi là lặp lại nếu tồn tại ít nhất một điểm ở B
  có khoảng cách Euclidean <= eps (không yêu cầu ghép cặp 1-1).
- Trả về: float trong đoạn [0.0, 1.0]. Nếu không có điểm hợp lệ nào, trả về 0.0.
"""

from __future__ import annotations

from typing import Callable, Sequence
import numpy as np


def repeatability(
    pts_a: Sequence | np.ndarray,
    pts_b: Sequence | np.ndarray,
    transform: Callable[[float, float], tuple[float, float]],
    img_shape: tuple[int, ...] | list[int] | Sequence[int],
    eps: float = 3.0,
) -> float:
    """Tính tỉ lệ điểm đặc trưng lặp lại từ ảnh A sang ảnh B qua phép biến đổi.

    Parameters
    ----------
    pts_a : Sequence hoặc np.ndarray
        Danh sách hoặc mảng các điểm đặc trưng trong ảnh A, hình dạng (N, >=2).
        Hai cột đầu tiên là tọa độ (row, col).
    pts_b : Sequence hoặc np.ndarray
        Danh sách hoặc mảng các điểm đặc trưng trong ảnh B, hình dạng (M, >=2).
        Hai cột đầu tiên là tọa độ (row, col).
    transform : Callable[[float, float], tuple[float, float]]
        Hàm biến đổi tọa độ điểm từ ảnh A sang ảnh B:
        (row, col) -> (row_prime, col_prime).
    img_shape : tuple hoặc Sequence int
        Kích thước ảnh B (H, W) hoặc (H, W, ...).
    eps : float, default=3.0
        Bán kính dung sai khoảng cách Euclidean trong hệ tọa độ ảnh B (pixel).

    Returns
    -------
    float
        Giá trị độ lặp lại trong đoạn [0.0, 1.0].
        Nếu không có điểm nào trong ảnh A chiếu hợp lệ vào ảnh B, trả về 0.0.
    """
    if pts_a is None or pts_b is None:
        return 0.0

    arr_a = np.asarray(pts_a, dtype=np.float64)
    arr_b = np.asarray(pts_b, dtype=np.float64)

    # Xử lý trường hợp mảng 1D (chỉ 1 điểm)
    if arr_a.ndim == 1:
        if arr_a.size >= 2:
            arr_a = arr_a.reshape(1, -1)
        else:
            return 0.0

    if arr_b.ndim == 1:
        if arr_b.size >= 2:
            arr_b = arr_b.reshape(1, -1)
        else:
            arr_b = np.empty((0, 2), dtype=np.float64)

    # Nếu tập điểm nguồn A rỗng -> không có điểm nào lặp lại
    if len(arr_a) == 0:
        return 0.0

    if len(img_shape) < 2:
        raise ValueError("img_shape phải có ít nhất 2 chiều (H, W)")

    height, width = float(img_shape[0]), float(img_shape[1])
    if height <= 0 or width <= 0:
        return 0.0

    # Ánh xạ từng điểm (row, col) của A sang tọa độ (row', col') trong B
    coords_a = arr_a[:, :2]
    projected = np.array(
        [transform(float(r), float(c)) for r, c in coords_a],
        dtype=np.float64,
    )
    if projected.ndim == 1:
        projected = projected.reshape(-1, 2)

    # Lọc chỉ các điểm chiếu nằm trong phạm vi ảnh B:
    # 0 <= row' <= H - 1 và 0 <= col' <= W - 1
    eligible_mask = (
        (projected[:, 0] >= 0.0)
        & (projected[:, 0] <= height - 1.0)
        & (projected[:, 1] >= 0.0)
        & (projected[:, 1] <= width - 1.0)
    )

    n_eligible = int(np.count_nonzero(eligible_mask))
    if n_eligible == 0:
        return 0.0

    # Nếu có điểm hợp lệ nhưng tập đích B rỗng -> không thể khớp
    if len(arr_b) == 0:
        return 0.0

    if eps < 0.0:
        return 0.0

    proj_eligible = projected[eligible_mask]  # (K, 2)
    coords_b = arr_b[:, :2]                  # (M, 2)

    # Tính khoảng cách Euclidean ngắn nhất từ mỗi điểm chiếu tới tập điểm B
    # Áp dụng chunking nếu số lượng điểm lớn để tối ưu bộ nhớ
    max_chunk = 1000
    if len(proj_eligible) > max_chunk:
        matched_count = 0
        for i in range(0, len(proj_eligible), max_chunk):
            chunk = proj_eligible[i : i + max_chunk]
            diff = chunk[:, None, :] - coords_b[None, :, :]
            min_dist = np.sqrt(np.sum(diff ** 2, axis=2)).min(axis=1)
            matched_count += int(np.count_nonzero(min_dist <= eps))
    else:
        diff = proj_eligible[:, None, :] - coords_b[None, :, :]
        min_dist = np.sqrt(np.sum(diff ** 2, axis=2)).min(axis=1)
        matched_count = int(np.count_nonzero(min_dist <= eps))

    score = float(matched_count / n_eligible)
    # Giữ an toàn trong đoạn [0.0, 1.0]
    return float(np.clip(score, 0.0, 1.0))
