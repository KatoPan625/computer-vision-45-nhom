"""Kiểm tra phép đo A3, dữ liệu bàn giao và bản cài đặt trong notebook."""

import ast
import hashlib
import json
from pathlib import Path
from unittest.mock import Mock

import cv2
import numpy as np
import pytest

from r1.r1_harris import harris_classic
from r2.scale_verification import _diagnostic_matches, _transform
from r2.harris_laplace import harris_laplace
from r2.test_keypoint_equivalence import assert_archived_keypoints as _assert_same_keypoints


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "r2/results/r24"


def test_resize_transform_uses_pixel_centers_and_row_col_order():
    np.testing.assert_allclose(_transform(0, 0), (1, 1), rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(_transform(127, 159), (382, 478), rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(_transform(0.5, 2.5), (2.5, 8.5), rtol=1e-9, atol=1e-12)


def test_diagnostic_uses_visible_sources_and_inclusive_euclidean_distance():
    source = np.array([[0, 0, 1], [2, 3, 1], [1, 1, 1], [100, 100, 1]])
    target = np.array([[1, 1, 1], [10, 10, 1]])
    summary, distances, visible = _diagnostic_matches(source, target, (20, 20))
    np.testing.assert_array_equal(visible, [True, True, True, False])
    np.testing.assert_allclose(distances, [0, 3, np.sqrt(18)], rtol=1e-9, atol=1e-12)
    assert summary["eligible_source_points"] == 3
    assert summary["matched_source_points"] == 2
    assert summary["diagnostic_repeatability"] == 2 / 3
    below_eps, _, _ = _diagnostic_matches(
        source, target, (20, 20), eps=np.nextafter(3.0, 0.0),
    )
    assert below_eps["matched_source_points"] == 1


def test_diagnostic_checks_target_pixel_center_boundaries():
    source = np.array([
        [-1 / 3, -1 / 3, 1], [1, 2, 1],
        [-0.34, 0, 1], [1.01, 2, 1], [1, 2.01, 1],
    ])
    target = np.array([[0, 0, 1], [4, 7, 1]])
    summary, distances, visible = _diagnostic_matches(source, target, (5, 8))
    np.testing.assert_array_equal(visible, [True, True, False, False, False])
    np.testing.assert_allclose(distances, [0, 0], rtol=1e-9, atol=1e-12)
    assert summary["diagnostic_repeatability"] == 1


def test_diagnostic_allows_many_to_one_and_ignores_scale_and_response():
    source = np.array([[0, 0, 2, 0.1], [0, 0, 5, 0.9]])
    target = np.array([[1, 1, 100, 0]])
    summary, distances, _ = _diagnostic_matches(source, target, (20, 20))
    np.testing.assert_allclose(distances, [0, 0], rtol=1e-9, atol=1e-12)
    assert summary["matched_source_points"] == 2
    assert summary["diagnostic_repeatability"] == 1


@pytest.mark.parametrize("source,target", [
    (np.empty((0, 4)), np.array([[1, 1, 1, 1]])),
    (np.array([[0, 0, 1]]), np.empty((0, 3))),
    (np.array([[100, 100, 1]]), np.array([[1, 1, 1]])),
])
def test_diagnostic_empty_or_invisible_data_is_not_a_success(source, target):
    summary, _, _ = _diagnostic_matches(source, target, (20, 20))
    assert summary["diagnostic_repeatability"] == 0
    assert summary["matched_source_points"] == 0


def test_saved_experiment_has_current_implementations_and_actual_threefold_resize():
    report = json.loads((RESULTS / "r24_results.json").read_text(encoding="utf-8"))
    for name, expected in report["implementation_sha256"].items():
        content = (ROOT / name).read_bytes().replace(b"\r\n", b"\n")
        assert hashlib.sha256(content).hexdigest() == expected
    with np.load(RESULTS / "r24_points.npz", allow_pickle=False) as data:
        image_a, image_b = data["image_a"], data["image_b"]
        assert image_a.dtype == image_b.dtype == np.float64
        assert list(image_a.shape) == report["shape_a"] == [128, 160]
        assert list(image_b.shape) == report["shape_b"] == [384, 480]
        np.testing.assert_allclose(image_b, cv2.resize(
            image_a, None, fx=3, fy=3, interpolation=cv2.INTER_LINEAR,
        ), rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(data["sigmas"], 1.2 * 1.2 ** np.arange(18), rtol=1e-9, atol=1e-12)
        assert np.all((0 <= image_a) & (image_a <= 1))
        assert np.all((0 <= image_b) & (image_b <= 1))


@pytest.mark.parametrize("method", ["harris", "harris_laplace"])
def test_saved_points_and_measurements_reproduce_independently(method):
    report = json.loads((RESULTS / "r24_results.json").read_text(encoding="utf-8"))
    summary = report["results"][method]
    with np.load(RESULTS / "r24_points.npz", allow_pickle=False) as data:
        source, target = data[method + "_a"], data[method + "_b"]
        params = report[method + "_parameters"].copy()
        reproduced = {}
        for suffix in ("a", "b"):
            detected = (
                harris_classic(data["image_" + suffix], **params)
                if method == "harris"
                else harris_laplace(data["image_" + suffix], **params)
            )
            _assert_same_keypoints(detected, data[method + "_" + suffix],
                                   data["image_" + suffix], **params)
            reproduced[suffix] = detected
        # Đối chiếu bằng vòng lặp độc lập, không gọi lại ánh xạ hoặc hàm đo đang kiểm tra.
        height, width = data["image_b"].shape
        # Check both the archive and the newly detected geometry independently.
        for source, target, archived_order in [
            (source, target, True), (reproduced["a"], reproduced["b"], False),
        ]:
            visible, distances = [], []
            for row, col in source[:, :2]:
                projected_row, projected_col = 3 * row + 1, 3 * col + 1
                inside = 0 <= projected_row <= height - 1 and 0 <= projected_col <= width - 1
                visible.append(inside)
                if inside:
                    distances.append(min((
                        np.hypot(projected_row - other_row, projected_col - other_col)
                        for other_row, other_col in target[:, :2]
                    ), default=np.inf))
            if archived_order:
                np.testing.assert_array_equal(visible, data[method + "_eligible"])
                np.testing.assert_allclose(distances, data[method + "_distances"], rtol=1e-9, atol=1e-12)
            matched = sum(distance <= report["eps_px_in_b"] for distance in distances)
            assert summary["points_a"] == len(source)
            assert summary["points_b"] == len(target)
            assert summary["eligible_source_points"] == len(distances)
            assert summary["matched_source_points"] == matched
            assert summary["diagnostic_repeatability"] == matched / len(distances)
            assert summary["unique_locations_a"] == len(np.unique(source[:, :2], axis=0))
            assert summary["unique_locations_b"] == len(np.unique(target[:, :2], axis=0))
            np.testing.assert_allclose(np.median(distances), summary["median_nearest_distance_px"],
                                       rtol=1e-9, atol=1e-12)
        if report["status"] == "PROVISIONAL_AWAITING_R3_1":
            assert report["repeatability_module"] is None
            assert summary["official_r3_repeatability"] is None


def test_harris_response_roundoff_does_not_change_keypoint_comparison(monkeypatch):
    from scipy.ndimage import gaussian_filter1d

    def reverse_axis_gaussian(image, sigma, mode):
        # Equivalent separable filtering changes rounding and near-tie ordering.
        # Harris B can differ at 10/48 array entries while retaining every point.
        return gaussian_filter1d(
            gaussian_filter1d(image, sigma, axis=1, mode=mode), sigma, axis=0, mode=mode,
        )

    monkeypatch.setattr("r1.r1_harris.gaussian_filter", reverse_axis_gaussian)
    with np.load(RESULTS / "r24_points.npz", allow_pickle=False) as data:
        actual = harris_classic(data["image_b"], sigma_i=2.0, sigma_d=1.4, k=0.04, thresh_rel=0.01)
        _assert_same_keypoints(actual, data["harris_b"], data["image_b"])
        # Still reject real changes to a location or its response.
        for column in (0, 2):
            changed = actual.copy()
            changed[0, column] += 1.0
            with pytest.raises(AssertionError):
                _assert_same_keypoints(changed, data["harris_b"], data["image_b"])


@pytest.mark.parametrize("name,key", [
    ("r2_a3_original.png", "image_a"), ("r2_a3_scaled_3x.png", "image_b"),
])
def test_exported_images_preserve_shape_and_sixteen_bit_intensities(name, key):
    image = cv2.imread(str(ROOT / "anh" / name), cv2.IMREAD_UNCHANGED)
    assert image is not None and image.dtype == np.uint16
    with np.load(RESULTS / "r24_points.npz", allow_pickle=False) as data:
        assert image.shape == data[key].shape
        np.testing.assert_array_equal(image, np.rint(65535 * data[key]).astype(np.uint16))


def test_notebook_embeds_current_r2_functions_and_saved_outputs():
    notebook = json.loads((ROOT / "bt1_TEN_NHOM.ipynb").read_text(encoding="utf-8"))
    cells = {cell["id"]: cell for cell in notebook["cells"]}
    embedded = ast.parse("".join(cells["r2-implementation"]["source"]))
    module = ast.parse((ROOT / "r2/harris_laplace.py").read_text(encoding="utf-8"))
    names = {"scale_pyramid", "log_normalized", "harris_laplace"}
    for name in names:
        actual = next(node for node in embedded.body if isinstance(node, ast.FunctionDef) and node.name == name)
        expected = next(node for node in module.body if isinstance(node, ast.FunctionDef) and node.name == name)
        assert ast.dump(actual) == ast.dump(expected)
    assert not any(
        isinstance(node, ast.ImportFrom) and node.module and node.module.startswith(("r1", "r2"))
        for node in ast.walk(embedded)
    )
    code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert not any(output["output_type"] == "error" for cell in code_cells for output in cell["outputs"])
    check = cells["r2-a3-scale-check"]
    assert any("image/png" in output.get("data", {}) for output in check["outputs"])
    text = "".join("".join(output.get("text", [])) for output in check["outputs"])
    assert "0.750000" in text and "0.787879" in text

    experiment = ast.parse("".join(check["source"]))
    assert not any(
        isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] == "r3"
        or isinstance(node, ast.Import) and any(alias.name.split(".")[0] == "r3" for alias in node.names)
        for node in ast.walk(experiment)
    ), "R2.4 must use the notebook's repeatability without a repository-only import."
    code_ids = [cell["id"] for cell in code_cells]
    assert code_ids.index("r3-repeat-code") < code_ids.index("r2-a3-scale-check")
    helpers = [node for node in experiment.body if isinstance(node, ast.FunctionDef)]
    measure = next((helper for helper in helpers if any(
        isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "repeatability"
        for node in ast.walk(helper)
    )), None)
    assert measure is not None, "R2.4 must call R3 to obtain its measurement."
    assert any(
        isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == measure.name
        for statement in experiment.body if not isinstance(statement, ast.FunctionDef)
        for node in ast.walk(statement)
    ), "The experiment must invoke the helper that calls R3."
    constants = next(node for node in experiment.body if isinstance(node, ast.Assign) and any(
        isinstance(target, ast.Name) and target.id == "R24_FACTOR"
        for lhs in node.targets for target in ast.walk(lhs)
    ))
    # Load only the existing helpers; do not run detectors, plots or rewrite outputs.
    namespace = {"np": np}
    exec(compile("".join(cells["r3-repeat-code"]["source"]), "<notebook R3.1>", "exec"), namespace)
    repeatability = namespace["repeatability"]
    setup = ast.Module(body=[constants, *helpers], type_ignores=[])
    exec(compile(setup, "<notebook R2.4 helpers>", "exec"), namespace)
    r3_calls = Mock(wraps=repeatability)
    namespace["repeatability"] = r3_calls
    report = json.loads((RESULTS / "r24_results.json").read_text(encoding="utf-8"))
    with np.load(RESULTS / "r24_points.npz", allow_pickle=False) as data:
        for method in ("harris", "harris_laplace"):
            source, target = data[method + "_a"], data[method + "_b"]
            summary = namespace[measure.name](source, target, data["image_b"].shape, eps=3.0)
            args, kwargs = r3_calls.call_args
            np.testing.assert_array_equal(args[0][:, :2], source[:, :2])
            np.testing.assert_array_equal(args[1][:, :2], target[:, :2])
            assert args[2](0, 0) == (1, 1)
            assert args[2](0.5, 2.5) == (2.5, 8.5)
            assert args[3] == data["image_b"].shape and kwargs == {"eps": 3.0}
            assert summary["repeatability"] == report["results"][method]["diagnostic_repeatability"]
    assert r3_calls.call_count == 2
