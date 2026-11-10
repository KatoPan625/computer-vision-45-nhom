"""Test cho R1.2-R1.3. Chay: python -m pytest r1 -v   (tu thu muc goc)."""
import numpy as np
import pytest
from r1_harris import gaussian_blur, structure_tensor, harris_response, nms_2d, harris_classic


def make_checkerboard(n_squares=8, size=32):
    tile = (np.add.outer(np.arange(n_squares), np.arange(n_squares)) % 2).astype(float)
    return np.kron(tile, np.ones((size, size)))


def inner_corners(n_squares=8, size=32):
    k = np.arange(1, n_squares) * size - 0.5  # giao diem nam giua 2 pixel
    return np.array([(r, c) for r in k for c in k])


# ---------- R1.2 ----------
def test_gaussian_blur_constant_image_unchanged():
    img = np.full((50, 70), 0.7)
    out = gaussian_blur(img, 2.0)
    assert out.shape == img.shape
    assert np.allclose(out, 0.7)


def test_gaussian_blur_impulse_mass_and_symmetry():
    img = np.zeros((65, 65)); img[32, 32] = 1.0
    out = gaussian_blur(img, 2.0)
    assert out.sum() == pytest.approx(1.0, abs=1e-6)
    assert out[32, 30] == pytest.approx(out[32, 34], rel=1e-6)
    assert out[30, 32] == pytest.approx(out[34, 32], rel=1e-6)


def test_structure_tensor_ramp_checks_sigma_d_squared_normalization():
    # I = cot c -> Lx = 1, Ly = 0 o vung giua: Mxx = sigma_d**2, Mxy = Myy = 0
    img = np.tile(np.arange(80, dtype=float), (80, 1))
    sd = 1.4
    Mxx, Mxy, Myy = structure_tensor(img, 2.0, sd)
    assert Mxx.shape == img.shape
    mid = (slice(25, -25), slice(25, -25))
    assert np.allclose(Mxx[mid], sd ** 2, rtol=1e-2)
    assert np.allclose(Mxy[mid], 0, atol=1e-6)
    assert np.allclose(Myy[mid], 0, atol=1e-6)


def test_structure_tensor_is_positive_semidefinite():
    img = np.random.default_rng(0).random((60, 60))
    Mxx, Mxy, Myy = structure_tensor(img, 2.0, 1.4)
    assert (Mxx >= -1e-12).all() and (Myy >= -1e-12).all()
    assert (Mxx * Myy - Mxy ** 2 >= -1e-9).all()


# ---------- R1.3 ----------
def test_harris_response_constant_image_is_zero():
    R = harris_response(np.full((40, 40), 0.5), 2.0, 1.4)
    assert R.shape == (40, 40)
    assert np.allclose(R, 0)


def test_harris_response_corner_positive_edge_negative():
    img = np.zeros((64, 64)); img[16:48, 16:48] = 1.0
    R = harris_response(img, 2.0, 1.4)
    assert R[13:19, 13:19].max() > 0            # goc hinh vuong
    assert R[30:35, 13:19].min() < 0            # giua canh thang


def test_nms_2d_matches_bruteforce_on_interior():
    R = np.random.default_rng(1).random((30, 30))
    got = nms_2d(R, window=3)
    assert got.dtype == bool and got.shape == R.shape
    for r in range(1, 29):
        for c in range(1, 29):
            assert got[r, c] == (R[r, c] == R[r - 1:r + 2, c - 1:c + 2].max())


def test_nms_2d_plateau_does_not_crash():
    out = nms_2d(np.zeros((10, 10)))
    assert out.shape == (10, 10)


def test_nms_2d_plateau_keeps_one_pixel():
    # Loi da sua: dinh phang 2x2 (goc ban co nam giua 4 pixel) tung bi giu ca 4 pixel
    R = np.zeros((8, 8)); R[3:5, 3:5] = 1.0
    assert np.argwhere(nms_2d(R) & (R > 0)).tolist() == [[3, 3]]


def test_harris_classic_checkerboard_one_point_per_corner():
    assert len(harris_classic(make_checkerboard())) == len(inner_corners())


def test_harris_classic_output_format():
    pts = harris_classic(make_checkerboard())
    assert pts.ndim == 2 and pts.shape[1] == 3 and len(pts) > 0
    assert (np.diff(pts[:, 2]) <= 0).all()      # giam dan theo response
    assert (pts[:, 0] >= 0).all() and (pts[:, 0] < 256).all()
    assert (pts[:, 1] >= 0).all() and (pts[:, 1] < 256).all()


def test_harris_classic_checkerboard_recall_within_1px():
    pts = harris_classic(make_checkerboard())
    missing = [tuple(g) for g in inner_corners()
               if np.min(np.hypot(pts[:, 0] - g[0], pts[:, 1] - g[1])) > 1.0]
    assert missing == []


@pytest.mark.parametrize("value", [0.0, 0.3, 0.5, 0.7, 1.0])
def test_harris_classic_constant_image_returns_empty_n3(value):
    pts = harris_classic(np.full((40, 50), value))
    assert pts.shape == (0, 3)
    assert harris_classic(np.full((40, 50), int(value * 255), dtype=np.uint8)).shape == (0, 3)


def test_harris_classic_low_contrast_same_corners():
    # Loi da sua: nguong tuyet doi 1e-12 tren R (ti le voi tuong phan^4) lam mat het goc
    low = harris_classic(0.5 + 0.002 * (make_checkerboard() - 0.5))
    assert len(low) == len(inner_corners())
    d = np.hypot(low[:, None, 0] - inner_corners()[None, :, 0], low[:, None, 1] - inner_corners()[None, :, 1])
    assert d.min(axis=0).max() <= 1.0


def test_structure_tensor_rejects_color_image():
    with pytest.raises(ValueError):
        structure_tensor(np.zeros((20, 20, 3)), 2.0, 1.4)


def test_harris_classic_nonsquare_and_uint8_same_positions():
    img = np.zeros((40, 80)); img[10:30, 20:60] = 1.0
    a = harris_classic(img)
    b = harris_classic((img * 255).astype(np.uint8))
    assert (a[:, 0] < 40).all() and (a[:, 1] < 80).all()   # row/col khong bi doi cho
    assert {(int(r), int(c)) for r, c, _ in a} == {(int(r), int(c)) for r, c, _ in b}
