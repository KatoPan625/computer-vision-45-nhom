"""Mô-đun lựa chọn đặc trưng điểm: Top-N và ANMS - Vai trò R3.

Theo quy ước giao diện chung tại docs/INTERFACE.md (Mục 10, Mục 14, Mục 8):
- Hàm: top_n(points, n_keep)
- points: mảng (N, 3) gồm (row, col, response).
- n_keep: số lượng điểm mạnh nhất cần giữ lại.
- Trả về: mảng (min(n_keep, N), 3) gồm (row, col, response), sắp xếp giảm dần theo response.
- Nếu n_keep >= N: trả về toàn bộ N điểm.
- Nếu points rỗng hoặc n_keep <= 0: trả về mảng rỗng (0, 3).
"""

from __future__ import annotations

from typing import Sequence
import numpy as np


def top_n(
    points: Sequence | np.ndarray,
    n_keep: int,
) -> np.ndarray:
    """Lấy n_keep điểm đặc trưng có giá trị đáp ứng (response) lớn nhất.

    Đóng vai trò là phương pháp cơ sở (baseline) khi so sánh với ANMS,
    sử dụng chung tập ứng viên điểm Harris từ R1.

    Parameters
    ----------
    points : Sequence hoặc np.ndarray
        Mảng hoặc danh sách các điểm đặc trưng, hình dạng (N, >=3).
        3 cột đầu tương ứng là (row, col, response).
    n_keep : int
        Số lượng điểm cần giữ lại.

    Returns
    -------
    np.ndarray
        Mảng điểm đặc trưng hình dạng (min(n_keep, N), 3),
        được sắp xếp giảm dần theo response.
        Nếu points rỗng hoặc n_keep <= 0, trả về mảng shape (0, 3).
    """
    if points is None or n_keep <= 0:
        return np.empty((0, 3), dtype=np.float64)

    arr = np.asarray(points, dtype=np.float64)

    # Xử lý mảng 1D (trường hợp truyền vào 1 điểm đơn lẻ)
    if arr.ndim == 1:
        if arr.size >= 3:
            arr = arr.reshape(1, -1)
        else:
            return np.empty((0, 3), dtype=np.float64)

    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 3:
        return np.empty((0, 3), dtype=np.float64)

    # Chỉ lấy 3 cột đầu: row, col, response
    pts3 = arr[:, :3]

    # Sắp xếp giảm dần theo response (cột index 2) bằng thuật toán stable sort
    # để bảo toàn thứ tự ban đầu khi các điểm có cùng response
    resp = pts3[:, 2]
    order = np.argsort(-resp, kind="stable")
    sorted_pts = pts3[order]

    # Lấy tối đa n_keep điểm
    return sorted_pts[:n_keep]
