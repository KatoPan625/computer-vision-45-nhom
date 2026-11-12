"""Mô-đun lựa chọn đặc trưng điểm: Top-N và ANMS - Vai trò R3.

Theo quy ước giao diện chung tại docs/INTERFACE.md (Mục 10, Mục 14, Mục 8):
- Hàm: top_n(points, n_keep)
- points: mảng (N, 3) gồm (row, col, response).
- n_keep: số lượng điểm mạnh nhất cần giữ lại.
- Trả về: mảng (min(n_keep, N), 3) gồm (row, col, response), sắp xếp giảm dần theo response.

- Hàm: anms(points, n_keep, c_robust=0.9)
- points: mảng (N, 3) gồm (row, col, response).
- n_keep: số lượng điểm cần giữ lại.
- c_robust: hệ số lọc mạnh hơn đáng kể (mặc định 0.9).
- Trả về: mảng (min(n_keep, N), 3) gồm (row, col, response), sắp xếp giảm dần theo bán kính r.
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
    resp = pts3[:, 2]
    order = np.argsort(-resp, kind="stable")
    sorted_pts = pts3[order]

    return sorted_pts[:n_keep]


def compute_anms_radii(
    points: Sequence | np.ndarray,
    c_robust: float = 0.9,
) -> np.ndarray:
    """Tính bán kính ức chế ANMS r_i cho từng điểm đặc trưng.

    Công thức Brown et al. (CVPR 2005):
        r_i = min_{j} ||x_i - x_j|| sao cho f_i < c_robust * f_j
    Nếu không có điểm nào mạnh hơn đáng kể, r_i = inf.

    Parameters
    ----------
    points : Sequence hoặc np.ndarray
        Mảng các điểm đặc trưng hình dạng (N, >=3).
    c_robust : float, default=0.9
        Hệ số độ bền vững.

    Returns
    -------
    np.ndarray
        Mảng 1D hình dạng (N,) chứa bán kính ức chế r của từng điểm.
    """
    if points is None:
        return np.empty((0,), dtype=np.float64)

    arr = np.asarray(points, dtype=np.float64)
    if arr.ndim == 1:
        if arr.size >= 3:
            arr = arr.reshape(1, -1)
        else:
            return np.empty((0,), dtype=np.float64)

    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 3:
        return np.empty((0,), dtype=np.float64)

    N = arr.shape[0]
    if N == 1:
        return np.array([np.inf], dtype=np.float64)

    coords = arr[:, :2]
    f = arr[:, 2]

    # Nếu số lượng điểm vừa phải (<= 3000), vector hóa toàn bộ ma trận (N x N)
    if N <= 3000:
        mask = f[:, None] < (c_robust * f[None, :])
        diff = coords[:, None, :] - coords[None, :, :]
        dist = np.sqrt(np.sum(diff ** 2, axis=2))
        dist_masked = np.where(mask, dist, np.inf)
        r = dist_masked.min(axis=1)
    else:
        # Nếu tập điểm lớn, lặp theo từng điểm để tiết kiệm bộ nhớ RAM
        r = np.full(N, np.inf, dtype=np.float64)
        for i in range(N):
            better_idx = np.nonzero(f[i] < c_robust * f)[0]
            if len(better_idx) > 0:
                diff = coords[i] - coords[better_idx]
                r[i] = np.sqrt(np.sum(diff ** 2, axis=1)).min()

    return r


def anms(
    points: Sequence | np.ndarray,
    n_keep: int,
    c_robust: float = 0.9,
) -> np.ndarray:
    """Adaptive Non-Maximal Suppression (Brown et al., CVPR 2005).

    Lựa chọn n_keep điểm đặc trưng phân bố đều khắp ảnh bằng cách tính
    bán kính ức chế r_i tới điểm gần nhất mạnh hơn đáng kể, sau đó xếp hạng
    và lấy các điểm có r_i lớn nhất.

    Parameters
    ----------
    points : Sequence hoặc np.ndarray
        Mảng hoặc danh sách các điểm đặc trưng, hình dạng (N, >=3).
        3 cột đầu tương ứng là (row, col, response).
    n_keep : int
        Số lượng điểm cần giữ lại.
    c_robust : float, default=0.9
        Hệ số độ bền vững nhằm loại trừ các điểm có đáp ứng tương đương.

    Returns
    -------
    np.ndarray
        Mảng điểm đặc trưng hình dạng (min(n_keep, N), 3) gồm (row, col, response),
        được sắp xếp giảm dần theo bán kính ức chế r.
        Hòa bán kính thì bảo toàn thứ tự ban đầu (stable sort).
        Nếu points rỗng hoặc n_keep <= 0, trả về mảng shape (0, 3).
    """
    if points is None or n_keep <= 0:
        return np.empty((0, 3), dtype=np.float64)

    arr = np.asarray(points, dtype=np.float64)
    if arr.ndim == 1:
        if arr.size >= 3:
            arr = arr.reshape(1, -1)
        else:
            return np.empty((0, 3), dtype=np.float64)

    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 3:
        return np.empty((0, 3), dtype=np.float64)

    pts3 = arr[:, :3]
    N = len(pts3)

    if N <= 1:
        return pts3[:n_keep]

    # Tính bán kính ức chế r cho từng điểm
    r = compute_anms_radii(pts3, c_robust=c_robust)

    # Sắp xếp giảm dần theo bán kính r; hòa r thì giữ nguyên thứ tự đầu vào
    # Trong NumPy, -inf là nhỏ nhất nên sort -r theo ascending đưa inf lên đầu
    order = np.argsort(-r, kind="stable")
    sorted_pts = pts3[order]

    return sorted_pts[:n_keep]
