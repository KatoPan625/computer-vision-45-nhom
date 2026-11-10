"""R1 - Harris nen tang (gaussian_blur, structure_tensor, harris_response, nms_2d, harris_classic).
Quy uoc: anh xam 2D float64 thang [0,1] (uint8 se chia 255); toa do (row, col).
Chi dung numpy + scipy.ndimage.gaussian_filter (duoc phep).
"""
import numpy as np
from scipy.ndimage import gaussian_filter


def _to_float(img):
    img = np.asarray(img)
    if np.issubdtype(img.dtype, np.integer):
        return img.astype(np.float64) / 255.0
    return img.astype(np.float64)


def gaussian_blur(img, sigma):
    """Lam mo Gauss (bien: reflect). -> float64 cung kich thuoc."""
    return gaussian_filter(_to_float(img), sigma=sigma, mode="reflect")


def structure_tensor(img, sigma_i, sigma_d):
    """Ma tran mo-men bac hai da nhan sigma_d**2. -> (Mxx, Mxy, Myy)."""
    if np.ndim(img) != 2:
        raise ValueError(f"can anh xam 2D, nhan shape {np.shape(img)}")
    smooth = gaussian_blur(img, sigma_d)           # lam mo o ti le dao ham
    Ly, Lx = np.gradient(smooth)                   # axis0 = row (y), axis1 = col (x)
    s2 = sigma_d ** 2
    Mxx = s2 * gaussian_blur(Lx * Lx, sigma_i)     # lay trung binh o ti le tich hop
    Mxy = s2 * gaussian_blur(Lx * Ly, sigma_i)
    Myy = s2 * gaussian_blur(Ly * Ly, sigma_i)
    return Mxx, Mxy, Myy


def harris_response(img, sigma_i, sigma_d, k=0.04):
    """R = det(M) - k * trace(M)**2."""
    Mxx, Mxy, Myy = structure_tensor(img, sigma_i, sigma_d)
    det = Mxx * Myy - Mxy ** 2
    tr = Mxx + Myy
    return det - k * tr ** 2


def nms_2d(response, window=3):
    """Cuc dai dia phuong trong cua so window x window. -> mang bool.
    Pha hoa tat dinh: >= moi lang gieng va > lang gieng dung truoc (thu tu raster),
    nen dinh phang chi giu 1 pixel. Ngoai anh coi la -inf."""
    response = np.asarray(response)
    H, W = response.shape
    pad = window // 2
    padded = np.pad(response, pad, mode="constant", constant_values=-np.inf)
    keep = np.ones((H, W), dtype=bool)
    for dr in range(-pad, pad + 1):
        for dc in range(-pad, pad + 1):
            if dr == 0 and dc == 0:
                continue
            nb = padded[pad + dr:pad + dr + H, pad + dc:pad + dc + W]
            keep &= (response > nb) if (dr, dc) < (0, 0) else (response >= nb)
    return keep


def harris_classic(img, sigma_i=2.0, sigma_d=1.4, k=0.04, thresh_rel=0.01):
    """Harris mot ti le. -> (N,3): (row, col, response), giam dan theo response."""
    R = harris_response(img, sigma_i, sigma_d, k)
    r_max = R.max()
    # Anh hang cho R = 0 dung tuyet doi; khong dung nguong tuyet doi vi R ti le voi tuong phan^4
    if r_max <= 0:
        return np.empty((0, 3))
    mask = nms_2d(R) & (R > thresh_rel * r_max)
    rows, cols = np.nonzero(mask)
    resp = R[rows, cols]
    order = np.argsort(-resp, kind="stable")
    return np.column_stack([rows, cols, resp])[order]
