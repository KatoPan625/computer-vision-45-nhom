"""Archive comparison for roundoff-sensitive Harris maxima; no coordinate fuzz.

Matched Linux/Windows CI selects (48, 56), whereas the original archive selects
(47, 57): the same isolated 2x2 peak changes by 2 float64 ULP. Actual points must
still satisfy exact, raster-first 3x3 NMS and strict LoG selection. Only an
archived representative may move within its connected 8-ULP response plateau.
Counts, multiplicity, scales and responses remain checked one-to-one.
"""

from collections import deque

import numpy as np
import pytest

from r1.r1_harris import harris_response
from r2.harris_laplace import log_normalized


PLATEAU_ULPS = 8


def assert_archived_keypoints(actual, expected, image, *, sigmas=None, k=0.04,
                              thresh_rel=0.01, log_thresh=0.0, sigma_i=2.0,
                              sigma_d=1.4, subset=False):
    """Compare archives without requiring a build-specific plateau pixel.

    ``subset`` checks that every archived point has a distinct current Harris
    candidate. It is used only for the archived LoG-retained candidate subset.
    Production NMS is deliberately not called: argmax on a padded 3x3 window
    independently checks its exact raster-first rule, with no ULP tolerance.
    """
    assert actual.ndim == expected.ndim == 2
    assert actual.shape[1] == expected.shape[1] and actual.shape[1] in (3, 4)
    if subset:
        assert len(actual) >= len(expected)
    else:
        assert actual.shape == expected.shape
    assert np.isfinite(actual).all() and np.isfinite(expected).all()
    for points in (actual, expected):
        np.testing.assert_array_equal(points[:, :2], points[:, :2].astype(np.int64))
        assert np.all((points[:, 0] >= 0) & (points[:, 0] < image.shape[0]))
        assert np.all((points[:, 1] >= 0) & (points[:, 1] < image.shape[1]))
    assert len({tuple(point[:-1]) for point in actual}) == len(actual), "Duplicate keypoints"
    if not len(expected):
        return

    hl = actual.shape[1] == 4
    scales = np.asarray(sigmas) if sigmas is not None else None
    assert not hl or (scales is not None and len(scales) >= 3)
    maps, padded, logs, components = {}, {}, {}, {}

    def response_for(scale):
        if scale not in maps:
            integration, derivative = (scale, 0.7 * scale) if hl else (sigma_i, sigma_d)
            maps[scale] = harris_response(image, integration, derivative, k=k)
            padded[scale] = np.pad(maps[scale], 1, constant_values=-np.inf)
        return maps[scale]

    def log_triplet(scale, row, col):
        indices = np.flatnonzero(scales == scale)
        assert len(indices) == 1 and 0 < indices[0] < len(scales) - 1
        index = int(indices[0])
        values = []
        for neighbor in scales[index - 1:index + 2]:
            if neighbor not in logs:
                logs[neighbor] = log_normalized(image, float(neighbor))
            values.append(logs[neighbor][row, col])
        assert values[1] > values[0] and values[1] > values[2] and values[1] > log_thresh
        return values

    def plateau(scale, row, col):
        key = (scale, row, col)
        if key not in components:
            response = response_for(scale)
            peak = response[row, col]
            budget = PLATEAU_ULPS * np.spacing(abs(peak))
            found, pending = {(row, col)}, deque([(row, col)])
            while pending:
                r, c = pending.popleft()
                for rr in range(max(0, r - 1), min(response.shape[0], r + 2)):
                    for cc in range(max(0, c - 1), min(response.shape[1], c + 2)):
                        location = (rr, cc)
                        if location not in found and abs(response[rr, cc] - peak) <= budget:
                            found.add(location)
                            pending.append(location)
            # This must be an isolated near-flat local maximum, not a slope.
            for r, c in found:
                neighborhood = response[max(0, r - 1):r + 2, max(0, c - 1):c + 2]
                assert neighborhood.max() <= peak + budget, "Plateau has a higher neighbor"
            components[key] = found
        return components[key]

    for point in actual:
        row, col = map(int, point[:2])
        scale = float(point[2]) if hl else float(sigma_i)
        response = response_for(scale)
        assert response[row, col] > 0 and response[row, col] > thresh_rel * response.max()
        assert int(np.argmax(padded[scale][row:row + 3, col:col + 3])) == 4, "Point fails exact raster NMS"
        np.testing.assert_allclose(point[-1], response[row, col], rtol=1e-9, atol=1e-12)
        if hl:
            log_triplet(scale, row, col)

    choices = []
    for saved in expected:
        options = []
        for index, point in enumerate(actual):
            if not np.allclose(point[2:], saved[2:], rtol=1e-9, atol=1e-12):
                continue
            row, col = map(int, point[:2])
            saved_row, saved_col = map(int, saved[:2])
            if (row, col) == (saved_row, saved_col):
                options.append(index)
                continue
            scale = float(point[2]) if hl else float(sigma_i)
            if (saved_row, saved_col) not in plateau(scale, row, col):
                continue
            if hl:
                np.testing.assert_allclose(log_triplet(scale, row, col),
                                           log_triplet(scale, saved_row, saved_col),
                                           rtol=1e-9, atol=1e-12)
            options.append(index)
        assert options, f"No equivalent current NMS maximum for archived point {saved}"
        choices.append(options)

    # A bijection (or injection for subset) preserves multiplicity. Greedy
    # matching can otherwise consume the only candidate of a later point.
    assigned = {}

    def match(saved_index, visited):
        for index in choices[saved_index]:
            if index in visited:
                continue
            visited.add(index)
            if index not in assigned or match(assigned[index], visited):
                assigned[index] = saved_index
                return True
        return False

    assert all(match(index, set()) for index in range(len(expected))), "No one-to-one keypoint match"


@pytest.fixture
def plateau_response(monkeypatch):
    import sys

    response = np.zeros((7, 7), dtype=np.float64)
    response[2:4, 2:4] = 1.0
    response[3, 2] = np.nextafter(np.nextafter(1.0, np.inf), np.inf)
    monkeypatch.setattr(sys.modules[__name__], "harris_response", lambda *a, **k: response)
    return response


def test_accepts_archived_representative_of_same_ulp_plateau(plateau_response):
    actual = np.array([[3, 2, plateau_response[3, 2]]])
    archived = np.array([[2, 3, 1.0]])
    assert_archived_keypoints(actual, archived, plateau_response)


@pytest.mark.parametrize("error", ["non_nms_pixel", "low_neighbor", "response", "missing", "duplicate", "far_peak"])
def test_rejects_real_errors_even_next_to_a_plateau(plateau_response, error):
    actual = np.array([[3, 2, plateau_response[3, 2]]])
    archived = np.array([[2, 3, 1.0]])
    if error == "non_nms_pixel":
        actual[0] = [2, 3, 1.0]  # Within the plateau, but wrong on this build.
    elif error == "low_neighbor":
        archived[0, :2] = [3, 1]  # Only one pixel away, outside the response plateau.
    elif error == "response":
        actual[0, 2] += 1e-5
    elif error == "missing":
        actual = np.empty((0, 3))
    elif error == "duplicate":
        actual = np.repeat(actual, 2, axis=0)
        archived = np.repeat(archived, 2, axis=0)
    elif error == "far_peak":
        plateau_response[5, 5] = 1.0
        archived[0, :2] = [5, 5]
    with pytest.raises(AssertionError):
        assert_archived_keypoints(actual, archived, plateau_response)


def test_rejects_a_real_response_gap_at_neighboring_pixels(plateau_response):
    plateau_response[3, 2] = 1.0 + 1e-10  # Well outside the ULP budget.
    actual = np.array([[3, 2, plateau_response[3, 2]]])
    archived = np.array([[2, 3, 1.0]])
    with pytest.raises(AssertionError):
        assert_archived_keypoints(actual, archived, plateau_response)


@pytest.mark.parametrize("ulps", [8, 9])
def test_plateau_equivalence_has_an_eight_ulp_limit(plateau_response, ulps):
    plateau_response[3, 2] = 1.0 + ulps * np.spacing(1.0)
    actual = np.array([[3, 2, plateau_response[3, 2]]])
    archived = np.array([[2, 3, 1.0]])
    if ulps == 8:
        assert_archived_keypoints(actual, archived, plateau_response)
    else:
        with pytest.raises(AssertionError):
            assert_archived_keypoints(actual, archived, plateau_response)


def test_one_current_maximum_cannot_replace_two_archived_points(plateau_response):
    plateau_response[5, 5] = 0.5
    actual = np.array([[3, 2, plateau_response[3, 2]], [5, 5, 0.5]])
    archived = np.array([[2, 2, 1.0], [2, 3, 1.0]])
    with pytest.raises(AssertionError, match="one-to-one"):
        assert_archived_keypoints(actual, archived, plateau_response)


def test_archived_subset_uses_distinct_valid_current_candidates(plateau_response):
    plateau_response[5, 5] = 0.5
    actual = np.array([[3, 2, plateau_response[3, 2]], [5, 5, 0.5]])
    archived = np.array([[2, 3, 1.0]])
    assert_archived_keypoints(actual, archived, plateau_response, subset=True)
    with pytest.raises(AssertionError):
        assert_archived_keypoints(actual, archived, plateau_response)


@pytest.mark.parametrize("error", [None, "sigma", "log_peak"])
def test_hl_plateau_equivalence_still_checks_scale_and_log(monkeypatch, plateau_response, error):
    import sys

    def log(image, sigma):
        return np.full(image.shape, {1.0: 0.1, 2.0: 0.3, 3.0: 0.2}[sigma])

    monkeypatch.setattr(sys.modules[__name__], "log_normalized", log)
    actual = np.array([[3, 2, 2.0, plateau_response[3, 2]]])
    archived = np.array([[2, 3, 2.0, 1.0]])
    if error == "sigma":
        actual[0, 2] = 3.0
    elif error == "log_peak":
        monkeypatch.setattr(sys.modules[__name__], "log_normalized", lambda image, sigma: np.ones(image.shape))
    if error:
        with pytest.raises(AssertionError):
            assert_archived_keypoints(actual, archived, plateau_response, sigmas=[1.0, 2.0, 3.0])
    else:
        assert_archived_keypoints(actual, archived, plateau_response, sigmas=[1.0, 2.0, 3.0])
