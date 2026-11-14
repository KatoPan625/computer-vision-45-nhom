"""Kiểm thử R2.1 scale_pyramid, R2.2 log_normalized và R2.3 harris_laplace.
Chạy từ thư mục gốc dự án:

    .venv/bin/python -m pytest r2/test_harris_laplace.py -v

Quy ước: sigma0 và xi là số thực hữu hạn, sigma0 > 0, xi > 1;
n_levels là số nguyên >= 1, không nhận bool. Sai kiểu báo TypeError;
giá trị không hợp lệ báo ValueError. Dãy sigma phải hữu hạn, dương và tăng
nghiêm ngặt trong float64; kết quả không biểu diễn được báo ValueError.
Chấp nhận số dương dưới ngưỡng chuẩn hóa (subnormal). Mỗi tầng được làm tròn
từ sigma0 * xi**n sau khi chuyển tham số sang float64. Nếu các tầng trùng nhau
sau khi làm tròn, hàm báo ValueError.

Quy ước tính số của R2.2 (PDF không bắt buộc stencil đạo hàm cụ thể):
Gaussian reflect, truncate=4; lấy đạo hàm bậc nhất hai lần trên mỗi trục với
bước lưới bằng 1, sai phân trung tâm ở trong và một phía tại biên
(np.gradient edge_order=1). sigma là số thực hữu hạn > 0, không nhận bool;
sai kiểu báo TypeError. Giá trị không hợp lệ, ảnh không phải 2D hoặc chiều
ngắn hơn 2 pixel báo ValueError. Cường độ ảnh phải hữu hạn trong [0,1];
ảnh số nguyên trong [0,255] được chia cho 255. sigma**2 phải biểu diễn được
trong float64. Bộ tham chiếu không bao giờ thay thế hàm log_normalized.

Quy ước R2.3: lọc ngưỡng Harris riêng từng tầng; bỏ tầng đầu và cuối;
dãy hợp lệ chỉ có một hoặc hai tầng trả mảng rỗng (0,4). Sigmas là dãy số thực
không rỗng, dương, hữu hạn và tăng nghiêm ngặt. k >= 0, thresh_rel trong [0,1],
log_thresh >= 0; tất cả là số thực hữu hạn, không nhận bool. So sánh LoG và
cả hai ngưỡng đều dùng dấu lớn hơn nghiêm ngặt. Giữ nguyên đáp ứng Harris,
sắp xếp giảm dần và ổn định khi bằng nhau; các tỉ lệ khác nhau có thể cùng
tọa độ pixel. Bộ tham chiếu không gọi các hàm Harris, NMS hoặc LoG đang kiểm thử.
"""

from fractions import Fraction
import inspect

import numpy as np
from numpy.testing import assert_allclose
import pytest

import harris_laplace as r2_module
from harris_laplace import scale_pyramid


def test_scale_pyramid_signature_and_defaults():
    parameters = inspect.signature(scale_pyramid).parameters
    assert list(parameters) == ["sigma0", "xi", "n_levels"]
    assert [parameter.default for parameter in parameters.values()] == [1.2, 1.2, 10]
    assert all(
        parameter.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD
        for parameter in parameters.values()
    )


def test_scale_pyramid_defaults():
    expected = np.array([
        1.2, 1.44, 1.728, 2.0736, 2.48832,
        2.985984, 3.5831808, 4.29981696, 5.159780352, 6.1917364224,
    ])
    assert_allclose(scale_pyramid(), expected, rtol=1e-14, atol=0)


@pytest.mark.parametrize("sigma0, xi, n_levels", [
    (0.5, 2.0, 5),
    (2.5, 1.4, 7),
    (0.75, 1.01, 20),
    (1, 2, 8),
    (np.float32(0.8), np.float64(1.25), np.int64(6)),
])
def test_scale_pyramid_custom_parameters_follow_formula(sigma0, xi, n_levels):
    expected = [float(sigma0) * float(xi) ** n for n in range(n_levels)]
    assert_allclose(
        scale_pyramid(sigma0, xi, n_levels), expected, rtol=1e-14, atol=0,
    )


@pytest.mark.parametrize("sigma0, xi, n_levels", [
    (1.2, 1.2, 10),
    (0.5, 2.0, 5),
    (2.0, 1.5, 3),
])
def test_scale_pyramid_first_and_last_values(sigma0, xi, n_levels):
    sigmas = scale_pyramid(sigma0, xi, n_levels)
    assert_allclose(sigmas[0], sigma0, rtol=1e-14, atol=0)
    assert_allclose(sigmas[-1], sigma0 * xi ** (n_levels - 1), rtol=1e-14, atol=0)


@pytest.mark.parametrize("sigma0, xi", [
    (1.2, 1.2),
    (0.5, 2.0),
    (3, 4),
])
def test_scale_pyramid_single_level(sigma0, xi):
    sigmas = scale_pyramid(sigma0=sigma0, xi=xi, n_levels=1)
    assert sigmas.shape == (1,)
    assert sigmas.dtype == np.dtype(np.float64)
    assert_allclose(sigmas, [sigma0], rtol=1e-14, atol=0)


@pytest.mark.parametrize("n_levels", [1, 2, 10, np.int64(16)])
def test_scale_pyramid_array_shape_dtype_and_length(n_levels):
    sigmas = scale_pyramid(sigma0=1, xi=2, n_levels=n_levels)
    assert isinstance(sigmas, np.ndarray)
    assert sigmas.ndim == 1
    assert sigmas.dtype == np.dtype(np.float64)
    assert sigmas.shape == (n_levels,)
    assert sigmas.size == n_levels


@pytest.mark.parametrize("sigma0, xi, n_levels", [
    (1.2, 1.2, 10),
    (0.5, 2.0, 5),
    (0.75, 1.01, 20),
])
def test_scale_pyramid_is_strictly_increasing(sigma0, xi, n_levels):
    sigmas = scale_pyramid(sigma0=sigma0, xi=xi, n_levels=n_levels)
    assert np.all(np.isfinite(sigmas))
    assert np.all(sigmas > 0)
    assert np.all(np.diff(sigmas) > 0)


@pytest.mark.parametrize("name", ["sigma0", "xi"])
@pytest.mark.parametrize("value", [
    True, False, np.bool_(True), "1.2", None, 1.2 + 0j,
    [1.2], np.array(1.2), np.array([1.2]),
])
def test_scale_pyramid_rejects_wrong_scale_types(name, value):
    with pytest.raises(TypeError, match=name):
        scale_pyramid(**{name: value})


@pytest.mark.parametrize("value", [0, -1, np.nan, np.inf, -np.inf])
def test_scale_pyramid_rejects_invalid_sigma0(value):
    with pytest.raises(ValueError, match="sigma0"):
        scale_pyramid(sigma0=value)


@pytest.mark.parametrize("value", [1, 0.5, 0, -1, np.nan, np.inf, -np.inf])
def test_scale_pyramid_rejects_invalid_xi(value):
    with pytest.raises(ValueError, match="xi"):
        scale_pyramid(xi=value)


@pytest.mark.parametrize("value", [
    True, False, np.bool_(True), 1.0, 1.5, "10", None, 1 + 0j,
    [10], np.array(10), np.nan, np.inf,
])
def test_scale_pyramid_rejects_wrong_n_levels_types(value):
    with pytest.raises(TypeError, match="n_levels"):
        scale_pyramid(n_levels=value)


@pytest.mark.parametrize("value", [0, -1, np.int64(0), np.int64(-3)])
def test_scale_pyramid_rejects_invalid_n_levels(value):
    with pytest.raises(ValueError, match="n_levels"):
        scale_pyramid(n_levels=value)


@pytest.mark.parametrize("sigma0, xi, n_levels", [
    pytest.param(1e308, 2, 3, id="multiplication-overflow"),
    pytest.param(1, 1e308, 3, id="geometric-growth-overflow"),
])
def test_scale_pyramid_rejects_unrepresentable_scales(sigma0, xi, n_levels):
    with np.errstate(all="raise"):
        with pytest.raises(ValueError, match="float64"):
            scale_pyramid(sigma0, xi, n_levels)


def test_scale_pyramid_avoids_unnecessary_intermediate_overflow():
    with np.errstate(all="raise"):
        sigmas = scale_pyramid(1e-300, 1e200, 3)
    assert np.isfinite(sigmas).all()
    assert np.all(sigmas[1:] > sigmas[:-1])
    assert_allclose(sigmas, [1e-300, 1e-100, 1e100], rtol=1e-14, atol=0)


@pytest.mark.parametrize("sigma0, xi, n_levels, expected", [
    pytest.param(
        np.finfo(np.float64).max, np.finfo(np.float64).max, 1,
        [np.finfo(np.float64).max], id="single-level-no-extra-multiplication",
    ),
    pytest.param(
        np.finfo(np.float64).max / 2, 2, 2,
        [np.finfo(np.float64).max / 2, np.finfo(np.float64).max],
        id="largest-finite-last-level",
    ),
])
def test_scale_pyramid_accepts_largest_finite_scales(sigma0, xi, n_levels, expected):
    with np.errstate(all="raise"):
        sigmas = scale_pyramid(sigma0, xi, n_levels)
    assert np.isfinite(sigmas).all()
    assert_allclose(sigmas, expected, rtol=0, atol=0)


@pytest.mark.parametrize("n_levels", [1, 5])
def test_scale_pyramid_preserves_smallest_positive_float64(n_levels):
    smallest = np.finfo(np.float64).smallest_subnormal
    expected = np.array([smallest * 2**n for n in range(n_levels)])
    with np.errstate(all="raise"):
        sigmas = scale_pyramid(smallest, 2, n_levels)
    assert sigmas.dtype == np.dtype(np.float64)
    assert np.all(sigmas > 0)
    assert np.all(sigmas[1:] > sigmas[:-1])
    assert_allclose(sigmas, expected, rtol=0, atol=0)


def test_scale_pyramid_accepts_inexact_positive_subnormal_products():
    smallest = np.finfo(np.float64).smallest_subnormal
    expected = np.array([8, 9, 10], dtype=np.float64) * smallest
    with np.errstate(all="raise"):
        sigmas = scale_pyramid(8 * smallest, 1.1, 3)
    assert np.all(sigmas > 0)
    assert np.all(sigmas[1:] > sigmas[:-1])
    assert_allclose(sigmas, expected, rtol=0, atol=0)


@pytest.mark.parametrize("multiple, xi", [(1, 1.2), (8, 1.01)])
def test_scale_pyramid_rejects_levels_collapsed_by_rounding(multiple, xi):
    sigma0 = multiple * np.finfo(np.float64).smallest_subnormal
    with np.errstate(all="raise"):
        with pytest.raises(ValueError, match="strictly increasing"):
            scale_pyramid(sigma0, xi, 3)


@pytest.mark.parametrize("sigma0", [
    pytest.param(1e-400, id="float-literal-rounded-to-zero"),
    pytest.param(Fraction(1, 10**400), id="positive-real-rounded-to-zero"),
])
def test_scale_pyramid_rejects_sigma0_rounded_to_zero(sigma0):
    assert float(sigma0) == 0
    with pytest.raises(ValueError, match="sigma0"):
        scale_pyramid(sigma0=sigma0)


def test_scale_pyramid_rejects_subnormal_formula_with_repeated_levels():
    smallest = np.finfo(np.float64).smallest_subnormal
    with np.errstate(all="raise"):
        with pytest.raises(ValueError, match="strictly increasing"):
            scale_pyramid(smallest, 1.5, 4)


def test_scale_pyramid_accepts_strict_prefix_before_subnormal_collision():
    smallest = np.finfo(np.float64).smallest_subnormal
    expected = np.array([1, 2], dtype=np.float64) * smallest
    with np.errstate(all="raise"):
        sigmas = scale_pyramid(smallest, 1.5, 2)
    assert_allclose(sigmas, expected, rtol=0, atol=0)


@pytest.mark.parametrize("multiple, expected_units", [
    (2, [2, 3, 4, 7]),
    (3, [3, 4, 7, 10]),
    (4, [4, 6, 9, 14, 20]),
])
def test_scale_pyramid_preserves_subnormal_formula_without_accumulated_rounding(
    multiple, expected_units,
):
    smallest = np.finfo(np.float64).smallest_subnormal
    expected = np.array(expected_units, dtype=np.float64) * smallest
    with np.errstate(all="raise"):
        sigmas = scale_pyramid(multiple * smallest, 1.5, len(expected_units))
    assert np.isfinite(sigmas).all()
    assert np.all(sigmas[1:] > sigmas[:-1])
    assert_allclose(sigmas, expected, rtol=0, atol=0)


@pytest.fixture
def log_normalized_fn():
    assert hasattr(r2_module, "log_normalized"), "R2.2: log_normalized is missing"
    function = r2_module.log_normalized
    assert callable(function), "log_normalized exists but is not callable"
    return function


def _reference_gaussian_smooth(image, sigma, padding="symmetric"):
    radius = int(4 * sigma + 0.5)
    offsets = np.arange(-radius, radius + 1, dtype=np.float64)
    weights = np.exp(-0.5 * (offsets / sigma) ** 2)
    weights /= weights.sum()
    kernel = np.outer(weights, weights)
    padded = np.pad(image, radius, mode=padding)
    width = 2 * radius + 1
    smooth = np.empty(image.shape, dtype=np.float64)
    for row in range(image.shape[0]):
        for col in range(image.shape[1]):
            patch = padded[row:row + width, col:col + width]
            smooth[row, col] = np.sum(patch * kernel)
    return smooth


def _reference_second_derivative(image, axis):
    values = np.moveaxis(image, axis, 0)
    result = np.empty_like(values)
    result[2:-2] = (values[4:] - 2 * values[2:-2] + values[:-4]) / 4
    result[0] = (values[2] - 2 * values[1] + values[0]) / 2
    result[1] = (values[3] - 3 * values[1] + 2 * values[0]) / 4
    result[-2] = (values[-4] - 3 * values[-2] + 2 * values[-1]) / 4
    result[-1] = (values[-3] - 2 * values[-2] + values[-1]) / 2
    return np.moveaxis(result, 0, axis)


def test_log_reference_quadratic_and_reflect_are_discriminating():
    coordinates = np.arange(-20, 21, dtype=np.float64)
    rows, cols = np.meshgrid(coordinates, coordinates, indexing="ij")
    image = (rows**2 + cols**2) / 800
    smooth = _reference_gaussian_smooth(image, 1.3)
    for axis in (0, 1):
        second = _reference_second_derivative(smooth, axis)
        assert_allclose(second[8:-8, 8:-8], 2 / 800, rtol=1e-11, atol=1e-13)
    impulse = np.zeros((9, 13), dtype=np.float64)
    impulse[0, 0] = 1
    reflect = _reference_gaussian_smooth(impulse, 0.9, padding="symmetric")
    mirror = _reference_gaussian_smooth(impulse, 0.9, padding="reflect")
    assert np.max(np.abs(reflect - mirror)) > 0.05


def test_log_normalized_signature(log_normalized_fn):
    parameters = inspect.signature(log_normalized_fn).parameters
    assert list(parameters) == ["img", "sigma"]
    assert all(
        parameter.default is inspect.Parameter.empty
        and parameter.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD
        for parameter in parameters.values()
    )


def test_log_normalized_constant_image_is_zero(log_normalized_fn):
    image = np.full((21, 29), 0.37, dtype=np.float64)
    assert_allclose(log_normalized_fn(image, 1.4), 0, rtol=0, atol=1e-12)


def test_log_normalized_structure_output_and_input_unchanged(log_normalized_fn):
    image = np.zeros((25, 37), dtype=np.float64)
    image[7:19, 11:27] = 0.75
    image[3, 5] = 1
    original = image.copy()
    actual = log_normalized_fn(image, 1.2)
    assert isinstance(actual, np.ndarray)
    assert actual.shape == image.shape
    assert actual.dtype == np.dtype(np.float64)
    assert np.isfinite(actual).all()
    assert np.all(actual >= 0)
    assert actual.max() > 1e-6
    np.testing.assert_array_equal(image, original)


def test_log_normalized_quadratic_checks_sigma_squared(log_normalized_fn):
    coordinates = np.arange(-24, 25, dtype=np.float64)
    rows, cols = np.meshgrid(coordinates, coordinates, indexing="ij")
    image = (rows**2 + cols**2) / 1152
    sigma = 1.7
    actual = log_normalized_fn(image, sigma)
    assert_allclose(actual[9:-9, 9:-9], sigma**2 * 4 / 1152, rtol=1e-10, atol=1e-12)


def test_log_normalized_takes_absolute_value_after_sum(log_normalized_fn):
    coordinates = np.arange(-24, 25, dtype=np.float64)
    rows, cols = np.meshgrid(coordinates, coordinates, indexing="ij")
    image = 0.5 + (cols**2 - rows**2) / 1152
    actual = log_normalized_fn(image, 1.7)
    assert_allclose(actual[9:-9, 9:-9], 0, rtol=0, atol=1e-12)


def test_log_normalized_uint8_and_float_match_independent_reference(log_normalized_fn):
    image = np.random.default_rng(22).integers(0, 256, size=(11, 17), dtype=np.uint8)
    original = image.copy()
    normalized = image.astype(np.float64) / 255
    sigma = 1.3
    smooth = _reference_gaussian_smooth(normalized, sigma)
    expected = sigma**2 * np.abs(
        _reference_second_derivative(smooth, 0)
        + _reference_second_derivative(smooth, 1)
    )
    actual_uint8 = log_normalized_fn(image, sigma)
    actual_float = log_normalized_fn(normalized, sigma)
    assert actual_uint8.dtype == np.dtype(np.float64)
    assert_allclose(actual_uint8, expected, rtol=1e-11, atol=1e-13)
    assert_allclose(actual_float, expected, rtol=1e-11, atol=1e-13)
    np.testing.assert_array_equal(image, original)


def test_log_normalized_gaussian_boundary_uses_reflect(log_normalized_fn):
    image = np.zeros((9, 13), dtype=np.float64)
    image[0, 0] = 1
    image[-1, 3] = 0.6
    sigma = 0.9
    smooth = _reference_gaussian_smooth(image, sigma, padding="symmetric")
    expected = sigma**2 * np.abs(
        _reference_second_derivative(smooth, 0)
        + _reference_second_derivative(smooth, 1)
    )
    mirror = _reference_gaussian_smooth(image, sigma, padding="reflect")
    wrong_boundary = sigma**2 * np.abs(
        _reference_second_derivative(mirror, 0)
        + _reference_second_derivative(mirror, 1)
    )
    assert np.max(np.abs(expected - wrong_boundary)) > 1e-3
    actual = log_normalized_fn(image, sigma)
    assert_allclose(actual, expected, rtol=1e-11, atol=1e-13)


@pytest.mark.parametrize("sigma, error", [
    (0, ValueError),
    (-1, ValueError),
    (np.nan, ValueError),
    (np.inf, ValueError),
    (1e200, ValueError),
    (True, TypeError),
    ("1.2", TypeError),
])
def test_log_normalized_rejects_invalid_sigma(log_normalized_fn, sigma, error):
    with pytest.raises(error):
        log_normalized_fn(np.zeros((9, 13), dtype=np.float64), sigma)


@pytest.mark.parametrize("shape", [(9,), (9, 13, 3)])
def test_log_normalized_rejects_non_grayscale_images(log_normalized_fn, shape):
    with pytest.raises(ValueError):
        log_normalized_fn(np.zeros(shape, dtype=np.float64), 1.2)


@pytest.mark.parametrize("shape", [(0, 9), (1, 9), (9, 1)])
def test_log_normalized_rejects_images_too_small_for_derivatives(log_normalized_fn, shape):
    with pytest.raises(ValueError, match="2 pixels"):
        log_normalized_fn(np.zeros(shape, dtype=np.float64), 1.2)


def test_log_normalized_accepts_smallest_supported_shape(log_normalized_fn):
    image = np.array([[0, 0.5, 1], [1, 0.5, 0]], dtype=np.float64)
    actual = log_normalized_fn(image, 0.8)
    assert actual.shape == image.shape
    assert actual.dtype == np.dtype(np.float64)
    assert np.isfinite(actual).all()
    assert np.all(actual >= 0)


@pytest.mark.parametrize("value", [-0.1, 1.1, np.nan])
def test_log_normalized_rejects_invalid_intensities(log_normalized_fn, value):
    image = np.zeros((9, 13), dtype=np.float64)
    image[3, 4] = value
    with pytest.raises(ValueError):
        log_normalized_fn(image, 1.2)


@pytest.fixture
def harris_laplace_fn():
    assert hasattr(r2_module, "harris_laplace"), "R2.3: harris_laplace is missing"
    function = r2_module.harris_laplace
    assert callable(function), "harris_laplace exists but is not callable"
    return function


def _install_harris_laplace_maps(monkeypatch, sigmas, responses, logs):
    calls = {"harris": [], "log": []}

    def level_for(sigma):
        return list(sigmas).index(sigma)

    def harris(image, sigma_i, sigma_d, k=0.04):
        calls["harris"].append((image.copy(), sigma_i, sigma_d, k))
        return responses[level_for(sigma_i)].copy()

    def log(image, sigma):
        calls["log"].append((image.copy(), sigma))
        return logs[level_for(sigma)].copy()

    monkeypatch.setattr(r2_module, "harris_response", harris)
    monkeypatch.setattr(r2_module, "log_normalized", log)
    return calls


def _center_maps(values, shape=(9, 11), point=(4, 5)):
    maps = []
    for value in values:
        image = np.zeros(shape, dtype=np.float64)
        image[point] = value
        maps.append(image)
    return maps


def test_harris_laplace_signature_and_defaults(harris_laplace_fn):
    parameters = inspect.signature(harris_laplace_fn).parameters
    assert list(parameters) == ["img", "sigmas", "k", "thresh_rel", "log_thresh"]
    assert [parameters[name].default for name in ("k", "thresh_rel", "log_thresh")] == [
        0.04, 0.01, 0.0,
    ]
    assert all(
        parameters[name].default is inspect.Parameter.empty
        for name in ("img", "sigmas")
    )
    assert all(
        parameter.kind == inspect.Parameter.POSITIONAL_OR_KEYWORD
        for parameter in parameters.values()
    )


def test_harris_laplace_uses_correct_scales_raw_response_and_normalization(
    monkeypatch, harris_laplace_fn,
):
    image = np.arange(99, dtype=np.uint8).reshape(9, 11)
    original = image.copy()
    sigmas = [1.0, 2.0, 3.0]
    responses = _center_maps([0.01, 0.123, 0.02])
    logs = _center_maps([1, 3, 2])
    calls = _install_harris_laplace_maps(monkeypatch, sigmas, responses, logs)
    actual = harris_laplace_fn(image, sigmas, k=0.05)
    assert_allclose(actual, [[4, 5, 2, 0.123]], rtol=0, atol=0)
    assert actual.dtype == np.dtype(np.float64)
    assert len(calls["harris"]) == len(sigmas)
    assert len(calls["log"]) == len(sigmas)
    for scale, (seen, sigma_i, sigma_d, k) in zip(sigmas, calls["harris"]):
        assert sigma_i == scale
        assert sigma_d == 0.7 * scale
        assert k == 0.05
        assert_allclose(seen, image.astype(np.float64) / 255, rtol=0, atol=0)
    for scale, (seen, log_sigma) in zip(sigmas, calls["log"]):
        assert log_sigma == scale
        assert_allclose(seen, image.astype(np.float64) / 255, rtol=0, atol=0)
    np.testing.assert_array_equal(image, original)


def test_harris_laplace_applies_per_level_strict_threshold_and_spatial_nms(
    monkeypatch, harris_laplace_fn,
):
    sigmas = [1.0, 2.0, 3.0]
    responses = [np.zeros((9, 11), dtype=np.float64) for _ in sigmas]
    responses[0][0, 0] = responses[2][0, 0] = 1000
    for point, value in [((2, 2), 10), ((2, 6), 5), ((6, 2), 4), ((6, 6), 6)]:
        responses[1][point] = value
    responses[1][2, 3] = 9
    logs = [np.full((9, 11), value, dtype=np.float64) for value in (1, 3, 2)]
    _install_harris_laplace_maps(monkeypatch, sigmas, responses, logs)
    actual = harris_laplace_fn(np.zeros((9, 11)), sigmas, thresh_rel=0.5)
    assert_allclose(actual, [[2, 2, 2, 10], [6, 6, 2, 6]], rtol=0, atol=0)


def test_harris_laplace_selects_log_peak_instead_of_harris_argmax(
    monkeypatch, harris_laplace_fn,
):
    sigmas = [1.0, 2.0, 3.0, 4.0]
    _install_harris_laplace_maps(
        monkeypatch, sigmas, _center_maps([1, 100, 5, 2]), _center_maps([1, 2, 4, 1]),
    )
    actual = harris_laplace_fn(np.zeros((9, 11)), sigmas, thresh_rel=0)
    assert_allclose(actual, [[4, 5, 3, 5]], rtol=0, atol=0)


@pytest.mark.parametrize("log_values, log_thresh, keep", [
    ([1, 3, 2], 0, True),
    ([3, 3, 1], 0, False),
    ([1, 3, 3], 0, False),
    ([1, 2, 3], 0, False),
    ([1, 3, 2], 3, False),
])
def test_harris_laplace_requires_strict_log_peak_and_threshold(
    monkeypatch, harris_laplace_fn, log_values, log_thresh, keep,
):
    sigmas = [1.0, 2.0, 3.0]
    _install_harris_laplace_maps(
        monkeypatch, sigmas, _center_maps([1, 10, 1]), _center_maps(log_values),
    )
    actual = harris_laplace_fn(np.zeros((9, 11)), sigmas, log_thresh=log_thresh)
    assert actual.shape == ((1, 4) if keep else (0, 4))
    assert actual.dtype == np.dtype(np.float64)
    if keep:
        assert_allclose(actual, [[4, 5, 2, 10]], rtol=0, atol=0)


def test_harris_laplace_checks_log_neighbor_without_harris_candidates(
    monkeypatch, harris_laplace_fn,
):
    sigmas = [1.0, 2.0, 3.0]
    _install_harris_laplace_maps(
        monkeypatch, sigmas, _center_maps([0, 10, 0]), _center_maps([4, 3, 1]),
    )
    actual = harris_laplace_fn(np.zeros((9, 11)), sigmas)
    assert actual.shape == (0, 4)


def test_harris_laplace_excludes_endpoint_scales(monkeypatch, harris_laplace_fn):
    sigmas = [1.0, 2.0, 3.0, 4.0]
    _install_harris_laplace_maps(
        monkeypatch, sigmas, _center_maps([10, 10, 10, 10]), _center_maps([5, 1, 2, 5]),
    )
    actual = harris_laplace_fn(np.zeros((9, 11)), sigmas)
    assert actual.shape == (0, 4)


@pytest.mark.parametrize("sigmas", [[1.0], [1.0, 2.0]])
def test_harris_laplace_short_valid_scale_sequence_is_empty(harris_laplace_fn, sigmas):
    actual = harris_laplace_fn(np.zeros((9, 11)), sigmas)
    assert actual.shape == (0, 4)
    assert actual.dtype == np.dtype(np.float64)


def test_harris_laplace_keeps_multiple_scale_peaks_and_sorts_stably(
    monkeypatch, harris_laplace_fn,
):
    sigmas = [1.0, 2.0, 3.0, 4.0, 5.0]
    responses = _center_maps([1, 5, 1, 8, 1], point=(2, 2))
    responses[1][6, 6] = 5
    logs = _center_maps([1, 3, 1, 3, 1], point=(2, 2))
    logs[1][6, 6] = 3
    _install_harris_laplace_maps(monkeypatch, sigmas, responses, logs)
    actual = harris_laplace_fn(np.zeros((9, 11)), sigmas)
    expected = [[2, 2, 4, 8], [2, 2, 2, 5], [6, 6, 2, 5]]
    assert_allclose(actual, expected, rtol=0, atol=0)


def test_harris_laplace_constant_image_has_no_points(harris_laplace_fn):
    image = np.full((13, 17), 0.37, dtype=np.float64)
    original = image.copy()
    actual = harris_laplace_fn(image, [0.7, 1.2, 2.1])
    assert actual.shape == (0, 4)
    assert actual.dtype == np.dtype(np.float64)
    np.testing.assert_array_equal(image, original)


def _reference_first_derivative(image, axis):
    values = np.moveaxis(image, axis, 0)
    result = np.empty_like(values)
    result[1:-1] = (values[2:] - values[:-2]) / 2
    result[0] = values[1] - values[0]
    result[-1] = values[-1] - values[-2]
    return np.moveaxis(result, 0, axis)


def _reference_harris_laplace(image, sigmas, k=0.04, thresh_rel=0.01, log_thresh=0):
    responses = []
    logs = []
    for sigma in sigmas:
        sigma_d = 0.7 * sigma
        smooth = _reference_gaussian_smooth(image, sigma_d)
        ly = _reference_first_derivative(smooth, 0)
        lx = _reference_first_derivative(smooth, 1)
        xx = sigma_d**2 * _reference_gaussian_smooth(lx * lx, sigma)
        xy = sigma_d**2 * _reference_gaussian_smooth(lx * ly, sigma)
        yy = sigma_d**2 * _reference_gaussian_smooth(ly * ly, sigma)
        responses.append(xx * yy - xy * xy - k * (xx + yy)**2)
        smooth = _reference_gaussian_smooth(image, sigma)
        logs.append(sigma**2 * np.abs(
            _reference_second_derivative(smooth, 0)
            + _reference_second_derivative(smooth, 1)
        ))

    points = []
    height, width = image.shape
    for level in range(1, len(sigmas) - 1):
        response = responses[level]
        if response.max() <= 0:
            continue
        for row, col in zip(*np.nonzero(response > thresh_rel * response.max())):
            spatial_maximum = True
            for other_row in range(max(0, row - 1), min(height, row + 2)):
                for other_col in range(max(0, col - 1), min(width, col + 2)):
                    if (other_row, other_col) == (row, col):
                        continue
                    neighbor = response[other_row, other_col]
                    if neighbor > response[row, col] or (
                        (other_row, other_col) < (row, col)
                        and neighbor == response[row, col]
                    ):
                        spatial_maximum = False
            if (
                spatial_maximum
                and logs[level][row, col] > logs[level - 1][row, col]
                and logs[level][row, col] > logs[level + 1][row, col]
                and logs[level][row, col] > log_thresh
            ):
                points.append((row, col, sigmas[level], response[row, col]))
    result = np.asarray(points, dtype=np.float64).reshape(-1, 4)
    return result[np.argsort(-result[:, 3], kind="stable")]


@pytest.mark.parametrize("dtype", [np.float64, np.uint8])
def test_harris_laplace_matches_independent_synthetic_reference(harris_laplace_fn, dtype):
    image = np.zeros((31, 41), dtype=dtype)
    image[8:23, 11:30] = 255 if dtype == np.uint8 else 1
    original = image.copy()
    normalized = image.astype(np.float64) / (255 if dtype == np.uint8 else 1)
    sigmas = (0.6, 0.9, 1.35, 2.0, 3.0, 4.5)
    expected = _reference_harris_laplace(normalized, sigmas)
    actual = harris_laplace_fn(image, sigmas)
    assert expected.shape == actual.shape == (8, 4)
    assert actual.dtype == np.dtype(np.float64)
    assert np.isfinite(actual).all()
    assert np.all(np.diff(actual[:, 3]) <= 0)
    expected = expected[np.lexsort((expected[:, 2], expected[:, 1], expected[:, 0]))]
    actual = actual[np.lexsort((actual[:, 2], actual[:, 1], actual[:, 0]))]
    np.testing.assert_array_equal(actual[:, :2], expected[:, :2])
    np.testing.assert_allclose(actual[:, 2:], expected[:, 2:], rtol=1e-9, atol=1e-12)
    np.testing.assert_array_equal(image, original)


@pytest.mark.parametrize("sigmas, error", [
    ([], ValueError),
    (1.2, ValueError),
    ([[1.0, 2.0, 3.0]], ValueError),
    ([0.0, 1.0, 2.0], ValueError),
    ([1.0, np.nan, 3.0], ValueError),
    ([1.0, 3.0, 2.0], ValueError),
    ([1.0, 1.0, 2.0], ValueError),
    ([True, 2.0, 3.0], TypeError),
    ([1.0, 2.0 + 1j, 3.0], TypeError),
    ([1.0, "2.0", 3.0], TypeError),
])
def test_harris_laplace_rejects_invalid_sigmas(harris_laplace_fn, sigmas, error):
    with pytest.raises(error):
        harris_laplace_fn(np.zeros((9, 11)), sigmas)


@pytest.mark.parametrize("name, value, error", [
    ("k", True, TypeError),
    ("k", -0.01, ValueError),
    ("thresh_rel", 1.1, ValueError),
    ("thresh_rel", "0.1", TypeError),
    ("log_thresh", np.nan, ValueError),
    ("log_thresh", 1j, TypeError),
])
def test_harris_laplace_rejects_invalid_parameters(harris_laplace_fn, name, value, error):
    with pytest.raises(error):
        harris_laplace_fn(np.zeros((9, 11)), [1.0, 2.0, 3.0], **{name: value})


@pytest.mark.parametrize("image, error", [
    (np.zeros((9, 11, 3)), ValueError),
    (np.zeros((1, 11)), ValueError),
    (np.full((9, 11), 1.1), ValueError),
    (np.full((9, 11), np.nan), ValueError),
    (np.ones((9, 11), dtype=np.complex128), TypeError),
])
def test_harris_laplace_rejects_invalid_images(harris_laplace_fn, image, error):
    with pytest.raises(error):
        harris_laplace_fn(image, [1.0, 2.0, 3.0])
