from numbers import Integral, Real

import numpy as np
from scipy.ndimage import gaussian_filter

from r1.r1_harris import harris_response, nms_2d


def scale_pyramid(sigma0=1.2, xi=1.2, n_levels=10):
    for name, value in (("sigma0", sigma0), ("xi", xi)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise TypeError(f"{name} must be a real scalar")

    if isinstance(n_levels, (bool, np.bool_)) or not isinstance(n_levels, Integral):
        raise TypeError("n_levels must be an integer, excluding bool")
    if n_levels < 1:
        raise ValueError("n_levels must be >= 1")

    try:
        sigma0 = float(sigma0)
        xi = float(xi)
    except OverflowError as exc:
        raise ValueError("sigma0 and xi must be finite in float64") from exc

    if not np.isfinite(sigma0) or sigma0 <= 0:
        raise ValueError("sigma0 must be finite and > 0 in float64")
    if not np.isfinite(xi) or xi <= 1:
        raise ValueError("xi must be finite and > 1 in float64")

    sigmas = np.empty(n_levels, dtype=np.float64)
    sigmas[0] = sigma0
    numerator, denominator = sigma0.as_integer_ratio()
    xi_numerator, xi_denominator = xi.as_integer_ratio()
    for level in range(1, n_levels):
        numerator *= xi_numerator
        denominator *= xi_denominator
        try:
            sigmas[level] = numerator / denominator
        except OverflowError as exc:
            raise ValueError("scales cannot be represented as finite float64 values") from exc
        if not np.isfinite(sigmas[level]) or sigmas[level] <= 0:
            raise ValueError("scales must be finite and > 0 in float64")
        if sigmas[level] <= sigmas[level - 1]:
            raise ValueError("scales must be strictly increasing in float64")
    return sigmas


def log_normalized(img, sigma):
    if isinstance(sigma, (bool, np.bool_)) or not isinstance(sigma, Real):
        raise TypeError("sigma must be a real scalar")
    try:
        sigma = float(sigma)
    except OverflowError as exc:
        raise ValueError("sigma must be finite and > 0 in float64") from exc
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be finite and > 0 in float64")
    sigma_squared = sigma * sigma
    if not np.isfinite(sigma_squared):
        raise ValueError("sigma**2 must be finite in float64")

    image = np.asarray(img)
    if image.ndim != 2:
        raise ValueError("img must be a 2D grayscale image")
    if min(image.shape) < 2:
        raise ValueError("img must have at least 2 pixels along each axis")
    if not np.issubdtype(image.dtype, np.number) or np.iscomplexobj(image):
        raise TypeError("img must contain real numeric intensities")
    if not np.isfinite(image).all():
        raise ValueError("img must contain finite intensities")
    upper = 255 if np.issubdtype(image.dtype, np.integer) else 1
    if np.any(image < 0) or np.any(image > upper):
        raise ValueError("img must be in [0, 1], or [0, 255] for integer input")
    image = image.astype(np.float64)
    if upper == 255:
        image /= 255.0

    try:
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            smooth = gaussian_filter(image, sigma=sigma, mode="reflect", truncate=4.0)
            ly, lx = np.gradient(smooth, edge_order=1)
            lyy = np.gradient(ly, axis=0, edge_order=1)
            lxx = np.gradient(lx, axis=1, edge_order=1)
            result = sigma_squared * np.abs(lxx + lyy)
    except (FloatingPointError, OverflowError) as exc:
        raise ValueError("LoG cannot be represented as finite float64 values") from exc
    if not np.isfinite(result).all():
        raise ValueError("LoG must contain finite float64 values")
    return result


def harris_laplace(img, sigmas, k=0.04, thresh_rel=0.01, log_thresh=0.0):
    parameters = []
    for name, value in (("k", k), ("thresh_rel", thresh_rel), ("log_thresh", log_thresh)):
        if isinstance(value, (bool, np.bool_)) or not isinstance(value, Real):
            raise TypeError(f"{name} must be a real scalar")
        try:
            value = float(value)
        except OverflowError as exc:
            raise ValueError(f"{name} must be finite") from exc
        if not np.isfinite(value):
            raise ValueError(f"{name} must be finite")
        parameters.append(value)
    k, thresh_rel, log_thresh = parameters
    if k < 0:
        raise ValueError("k must be >= 0")
    if not 0 <= thresh_rel <= 1:
        raise ValueError("thresh_rel must be in [0, 1]")
    if log_thresh < 0:
        raise ValueError("log_thresh must be >= 0")

    raw_scales = np.asarray(sigmas, dtype=object)
    if raw_scales.ndim != 1 or raw_scales.size == 0:
        raise ValueError("sigmas must be a nonempty 1D sequence")
    if any(isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
           for value in raw_scales):
        raise TypeError("sigmas must contain real scalars, excluding bool")
    try:
        scales = np.array([float(value) for value in raw_scales], dtype=np.float64)
    except OverflowError as exc:
        raise ValueError("sigmas must be finite in float64") from exc
    if not np.isfinite(scales).all() or np.any(scales <= 0):
        raise ValueError("sigmas must be finite and > 0 in float64")
    if np.any(scales[1:] <= scales[:-1]):
        raise ValueError("sigmas must be strictly increasing in float64")
    if any(not np.isfinite(float(value) * float(value)) for value in scales):
        raise ValueError("sigmas**2 must be finite in float64")

    image = np.asarray(img)
    if image.ndim != 2:
        raise ValueError("img must be a 2D grayscale image")
    if min(image.shape) < 2:
        raise ValueError("img must have at least 2 pixels along each axis")
    if not np.issubdtype(image.dtype, np.number) or np.iscomplexobj(image):
        raise TypeError("img must contain real numeric intensities")
    if not np.isfinite(image).all():
        raise ValueError("img must contain finite intensities")
    upper = 255 if np.issubdtype(image.dtype, np.integer) else 1
    if np.any(image < 0) or np.any(image > upper):
        raise ValueError("img must be in [0, 1], or [0, 255] for integer input")
    image = image.astype(np.float64)
    if upper == 255:
        image /= 255.0

    if scales.size < 3:
        return np.empty((0, 4), dtype=np.float64)

    responses = []
    logs = []
    try:
        with np.errstate(over="raise", invalid="raise", divide="raise", under="ignore"):
            for scale in scales:
                sigma = float(scale)
                response = harris_response(image, sigma_i=sigma, sigma_d=0.7 * sigma, k=k)
                if not np.isfinite(response).all():
                    raise ValueError("Harris responses must be finite in float64")
                responses.append(response)
                logs.append(log_normalized(image, sigma))
    except (FloatingPointError, OverflowError) as exc:
        raise ValueError("Harris-Laplace responses cannot be represented in float64") from exc

    points = []
    for level in range(1, scales.size - 1):
        response = responses[level]
        maximum = response.max()
        if maximum <= 0:
            continue
        keep = nms_2d(response) & (response > thresh_rel * maximum)
        keep &= (logs[level] > logs[level - 1]) & (logs[level] > logs[level + 1])
        keep &= logs[level] > log_thresh
        rows, cols = np.nonzero(keep)
        if rows.size:
            points.append(np.column_stack((
                rows, cols, np.full(rows.size, scales[level]), response[rows, cols],
            )))
    if not points:
        return np.empty((0, 4), dtype=np.float64)
    result = np.concatenate(points, axis=0)
    return result[np.argsort(-result[:, 3], kind="stable")]
