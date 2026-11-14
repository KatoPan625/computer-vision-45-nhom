"""Audit the saved R2.5 sweep independently of the runner's measurement helper."""

import ast
import csv
import hashlib
from html.parser import HTMLParser
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from r1.r1_harris import harris_classic
from r2.harris_laplace import harris_laplace, log_normalized, scale_pyramid
from r2.test_keypoint_equivalence import assert_archived_keypoints as _assert_same_keypoints


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "r2/results/a1"


@pytest.fixture(scope="module")
def report():
    return json.loads((RESULTS / "a1_results.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def arrays():
    with np.load(RESULTS / "a1_points.npz", allow_pickle=False) as saved:
        return {name: saved[name] for name in saved.files}


@pytest.mark.parametrize("suffix", [".py", ".json", ".png", ".npz"])
def test_source_hash_normalizes_text_newlines_but_preserves_binary(tmp_path, suffix):
    from r2.a1_experiment import _sha256

    path = tmp_path / ("source" + suffix)
    lf = "Dữ liệu R2\nsecond line\n".encode("utf-8")
    crlf = lf.replace(b"\n", b"\r\n")
    path.write_bytes(lf)
    assert _sha256(path) == hashlib.sha256(lf).hexdigest()
    path.write_bytes(crlf)
    expected = lf if suffix in {".py", ".json"} else crlf
    assert _sha256(path) == hashlib.sha256(expected).hexdigest()


@pytest.mark.parametrize("csv_present", [False, True])
def test_notebook_csv_crosscheck_is_optional(tmp_path, monkeypatch, report, csv_present):
    notebook = json.loads((ROOT / "bt1_TEN_NHOM.ipynb").read_text(encoding="utf-8"))
    cell = next(cell for cell in notebook["cells"] if cell["id"] == "r2-a1-experiment")
    tree = ast.parse("".join(cell["source"]))
    path_assignment = next(node for node in tree.body if isinstance(node, ast.Assign) and any(
        isinstance(target, ast.Name) and target.id == "r25_csv_path" for target in node.targets
    ))
    crosscheck = next(node for node in tree.body if isinstance(node, ast.If)
                      and ast.unparse(node.test) == "r25_csv_path.exists()")
    mapping = dict(hl_a="hl_points_a", hl_b="hl_points_b", hl_valid="hl_eligible",
                   hl_matched="hl_matched", hl_repeatability="hl_repeatability_diagnostic",
                   harris_repeatability="harris_repeatability_diagnostic")
    records = [dict(n_levels=row["n_levels"], **{key: row[value] for key, value in mapping.items()})
               for row in report["rows"]]
    if csv_present:
        path = tmp_path / "r2/results/a1/a1_results.csv"
        path.parent.mkdir(parents=True)
        path.write_bytes((RESULTS / "a1_results.csv").read_bytes())
    monkeypatch.chdir(tmp_path)
    namespace = {"np": np, "R25Path": Path, "r25_csv": csv,
                 "r25_records": records, "r25_levels": list(range(3, 26))}
    setup = ast.Module(body=[path_assignment, crosscheck], type_ignores=[])
    exec(compile(setup, "<notebook optional CSV>", "exec"), namespace)
    assert ("r25_saved" in namespace) == csv_present


def _scalar_measurement(source, target, target_shape, eps):
    """Independent scalar oracle: pixel centres, visible source denominator, <= eps."""
    visible, distances = [], []
    height, width = target_shape
    for row, col in source[:, :2]:
        mapped_row, mapped_col = 3 * row + 1, 3 * col + 1
        inside = 0 <= mapped_row <= height - 1 and 0 <= mapped_col <= width - 1
        visible.append(inside)
        if inside:
            distances.append(min((
                np.hypot(mapped_row - other_row, mapped_col - other_col)
                for other_row, other_col in target[:, :2]
            ), default=np.inf))
    matched = sum(distance <= eps for distance in distances)
    score = matched / len(distances) if distances else 0.0
    return np.array(visible, dtype=bool), np.array(distances), matched, score


def test_saved_table_and_csv_have_the_same_actual_parameters_and_results(report, arrays):
    rows = report["rows"]
    assert [row["n_levels"] for row in rows] == list(range(3, 26))
    with (RESULTS / "a1_results.csv").open(newline="", encoding="utf-8") as handle:
        csv_rows = list(csv.DictReader(handle))
    assert len(csv_rows) == len(rows)
    for row, csv_row in zip(rows, csv_rows):
        assert set(csv_row) == set(row)
        for key, value in row.items():
            if value is None:
                assert csv_row[key] == ""
            elif isinstance(value, (int, float)):
                assert float(csv_row[key]) == value, (row["n_levels"], key)
            else:
                assert csv_row[key] == str(value)
        for key, value in {
            "sigma0": 1.2, "xi": 1.2, "k": 0.04, "thresh_rel": 0.01,
            "log_thresh": 0.0, "eps": 3.0,
        }.items():
            assert row[key] == value
        sigmas = arrays[f"hl_n{row['n_levels']}_sigmas"]
        np.testing.assert_allclose(sigmas, scale_pyramid(1.2, 1.2, row["n_levels"]), rtol=1e-9, atol=1e-12)
        assert row["sigma_min"] == sigmas[0]
        assert row["sigma_max"] == sigmas[-1]
        assert row["sigma_selectable_min"] == sigmas[1]
        assert row["sigma_selectable_max"] == sigmas[-2]


def test_saved_inputs_control_and_level18_reuse_exact_r24_data(report, arrays):
    old_report = json.loads((ROOT / "r2/results/r24/r24_results.json").read_text(encoding="utf-8"))
    with np.load(ROOT / "r2/results/r24/r24_points.npz", allow_pickle=False) as old:
        for key in ("image_a", "image_b", "harris_a", "harris_b"):
            np.testing.assert_allclose(arrays[key], old[key], rtol=1e-9, atol=1e-12)
        for side in ("a", "b"):
            np.testing.assert_allclose(arrays[f"hl_n18_{side}"], old[f"harris_laplace_{side}"], rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(arrays["hl_n18_sigmas"], old["sigmas"], rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(arrays["image_b"], cv2.resize(
        arrays["image_a"], None, fx=3, fy=3, interpolation=cv2.INTER_LINEAR,
    ), rtol=1e-9, atol=1e-12)
    assert arrays["image_a"].dtype == arrays["image_b"].dtype == np.float64
    assert arrays["image_a"].shape == (128, 160)
    assert arrays["image_b"].shape == (384, 480)
    row18 = next(row for row in report["rows"] if row["n_levels"] == 18)
    for prefix, old_name in (("harris", "harris"), ("hl", "harris_laplace")):
        reference = old_report["results"][old_name]
        for new_key, old_key in (
            ("points_a", "points_a"), ("points_b", "points_b"),
            ("eligible", "eligible_source_points"), ("matched", "matched_source_points"),
            ("repeatability_diagnostic", "diagnostic_repeatability"),
        ):
            assert row18[f"{prefix}_{new_key}"] == reference[old_key]
    # One fixed Harris control must be shared by every level configuration.
    control_keys = [key for key in row18 if key.startswith("harris_")]
    assert all(row[key] == row18[key] for row in report["rows"] for key in control_keys)


def test_every_saved_measurement_matches_independent_scalar_geometry(report, arrays):
    for row in report["rows"]:
        for prefix, array_prefix in (("harris", "harris"), ("hl", f"hl_n{row['n_levels']}")):
            source, target = arrays[array_prefix + "_a"], arrays[array_prefix + "_b"]
            visible, distances, matched, score = _scalar_measurement(
                source, target, arrays["image_b"].shape, row["eps"],
            )
            np.testing.assert_array_equal(visible, arrays[array_prefix + "_eligible"])
            np.testing.assert_allclose(distances, arrays[array_prefix + "_distances"], rtol=1e-9, atol=1e-12)
            assert row[prefix + "_points_a"] == len(source)
            assert row[prefix + "_points_b"] == len(target)
            assert row[prefix + "_eligible"] == len(distances)
            assert row[prefix + "_matched"] == matched
            assert row[prefix + "_repeatability_diagnostic"] == score
            if report["status"] == "PROVISIONAL_AWAITING_R3_1":
                assert row[prefix + "_repeatability_official"] is None


@pytest.mark.parametrize("n_levels", [3, 10, 18, 25])
def test_saved_keypoints_reproduce_with_actual_public_detectors(n_levels, report, arrays):
    row = next(row for row in report["rows"] if row["n_levels"] == n_levels)
    reproduced, control = {}, {}
    for side in ("a", "b"):
        image = arrays["image_" + side]
        actual = harris_laplace(
            image, arrays[f"hl_n{n_levels}_sigmas"],
            k=row["k"], thresh_rel=row["thresh_rel"], log_thresh=row["log_thresh"],
        )
        _assert_same_keypoints(actual, arrays[f"hl_n{n_levels}_{side}"], image,
                               sigmas=arrays[f"hl_n{n_levels}_sigmas"], k=row["k"],
                               thresh_rel=row["thresh_rel"], log_thresh=row["log_thresh"])
        reproduced[side] = actual
        if n_levels == 18:
            actual_control = harris_classic(
                image, sigma_i=2.0, sigma_d=1.4, k=0.04, thresh_rel=0.01,
            )
            _assert_same_keypoints(actual_control, arrays["harris_" + side], image)
            control[side] = actual_control
    # Plateau equivalence must preserve the actual experiment, not just counts.
    methods = {"hl": reproduced}
    if control:
        methods["harris"] = control
    for prefix, points in methods.items():
        _, distances, matched, score = _scalar_measurement(
            points["a"], points["b"], arrays["image_b"].shape, row["eps"],
        )
        assert len(distances) == row[prefix + "_eligible"]
        assert matched == row[prefix + "_matched"]
        assert score == row[prefix + "_repeatability_diagnostic"]
        for side in ("a", "b"):
            assert len(np.unique(points[side][:, :2], axis=0)) == row[prefix + "_unique_locations_" + side]


def test_prefix_extension_preserves_selected_interior_points_without_assuming_score_monotonicity(report, arrays):
    # The unchanged implementation thresholds each scale independently. Appending a
    # scale leaves existing interior tests unchanged; the former endpoint can now qualify.
    for side in ("a", "b"):
        previous = set()
        for row in report["rows"]:
            prefix = f"hl_n{row['n_levels']}"
            points, sigmas = arrays[prefix + "_" + side], arrays[prefix + "_sigmas"]
            current = {tuple(point) for point in points}
            assert previous <= current
            assert set(points[:, 2]) <= set(sigmas[1:-1])
            assert row[f"hl_unique_locations_{side}"] == len(np.unique(points[:, :2], axis=0))
            previous = current


def test_provenance_identifies_the_current_sources_and_saved_figures(report):
    hashes = report["provenance"]["source_sha256"]
    assert {
        "r1/r1_harris.py", "r2/harris_laplace.py", "r2/a1_experiment.py",
        "r2/results/r24/r24_points.npz", "anh/r2_a3_original.png", "anh/r2_a3_scaled_3x.png",
    } <= set(hashes)
    for name, expected in hashes.items():
        if name == "anh/r2_a3_scale_comparison.png":
            continue  # Rendered plots can differ by backend/font/platform.
        content = (ROOT / name).read_bytes()
        if Path(name).suffix in {".py", ".json"}:
            content = content.replace(b"\r\n", b"\n")
        assert hashlib.sha256(content).hexdigest() == expected, name
    for name in ("a1_repeatability.png", "a1_keypoints.png", "a1_comparison_n18.png", "a1_log_profiles.png"):
        image = cv2.imread(str(RESULTS / name), cv2.IMREAD_UNCHANGED)
        assert image is not None and min(image.shape[:2]) >= 500, name
    assert (RESULTS / "a1_scale_selection.csv").is_file()


def test_scale_selection_evidence_uses_actual_candidates_and_log_profiles(report, arrays):
    with (RESULTS / "a1_scale_selection.csv").open(newline="", encoding="utf-8") as handle:
        csv_rows = list(csv.DictReader(handle))
    assert len(csv_rows) == len(report["scale_selection"]) == 32
    candidates_by_image_scale = {}
    for row, csv_row in zip(report["scale_selection"], csv_rows):
        for key, value in row.items():
            assert (float(csv_row[key]) == value) if isinstance(value, (int, float)) else csv_row[key] == value
        side, sigma = row["image"].lower(), row["sigma"]
        assert row["n_levels"] == 18
        assert sigma == arrays["hl_n18_sigmas"][row["level_index"]]
        candidates = harris_classic(
            arrays["image_" + side], sigma_i=sigma, sigma_d=0.7 * sigma,
            k=0.04, thresh_rel=0.01,
        )
        candidates_by_image_scale[(side, sigma)] = candidates
        all_selected = arrays["hl_n18_" + side]
        retained = all_selected[all_selected[:, 2] == sigma]
        assert row["harris_candidates"] == len(candidates)
        assert row["hl_retained"] == len(retained)
        assert row["rejected"] == len(candidates) - len(retained)
        _assert_same_keypoints(
            candidates, retained[:, [0, 1, 3]], arrays["image_" + side],
            sigma_i=float(sigma), sigma_d=0.7 * float(sigma), subset=True,
        )
    for side in ("a", "b"):
        assert sum(row["hl_retained"] for row in report["scale_selection"] if row["image"].lower() == side) == len(arrays["hl_n18_" + side])
    sigmas = arrays["hl_n18_sigmas"]
    actual_logs = [log_normalized(arrays["image_a"], float(sigma)) for sigma in sigmas]
    assert set(report["selection_examples"]) == {"retained", "rejected"}
    for kind, example in report["selection_examples"].items():
        row, col, level = example["row"], example["col"], example["level_index"]
        profile = [response[row, col] for response in actual_logs]
        np.testing.assert_allclose(example["sigmas"], sigmas, rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(example["log_profile"], profile, rtol=1e-9, atol=1e-12)
        np.testing.assert_allclose(
            [example["log_prev"], example["log_current"], example["log_next"]],
            profile[level - 1:level + 2], rtol=1e-9, atol=1e-12,
        )
        strict = profile[level] > profile[level - 1] and profile[level] > profile[level + 1]
        assert example["strict_scale_maximum"] == strict == (kind == "retained")
        candidates = candidates_by_image_scale[("a", example["sigma"])]
        candidate = candidates[(candidates[:, 0] == row) & (candidates[:, 1] == col)]
        assert len(candidate) == 1
        np.testing.assert_allclose(candidate[0, 2], example["harris_response"], rtol=1e-9, atol=1e-12)
        selected = arrays["hl_n18_a"]
        selected_here = np.any(
            (selected[:, 0] == row) & (selected[:, 1] == col) & (selected[:, 2] == example["sigma"])
        )
        assert selected_here == (kind == "retained")


def test_runner_accepts_supplied_functions_and_passes_the_r3_interface(tmp_path):
    from r2.a1_experiment import run_experiment

    detector_calls, official_calls, pyramid_calls = [], [], []

    def supplied_harris(image, **parameters):
        assert parameters == {"sigma_i": 2.0, "sigma_d": 1.4, "k": 0.04, "thresh_rel": 0.01}
        result = harris_classic(image, **parameters)
        detector_calls.append(("harris", image.shape, result))
        return result

    def supplied_hl(image, sigmas, **parameters):
        assert parameters == {"k": 0.04, "thresh_rel": 0.01, "log_thresh": 0.0}
        result = harris_laplace(image, sigmas, **parameters)
        detector_calls.append(("hl", image.shape, result))
        return result

    def supplied_pyramid(**parameters):
        pyramid_calls.append(parameters)
        return scale_pyramid(**parameters)

    def supplied_repeatability(source, target, transform, target_shape, eps=3.0):
        assert source.shape[1] == target.shape[1] == 3
        assert transform(0, 0) == (1, 1)
        assert transform(0.5, 2.5) == (2.5, 8.5)
        assert target_shape == (384, 480) and eps == 3.0
        official_calls.append((source.copy(), target.copy()))
        return _scalar_measurement(source, target, target_shape, eps)[-1]

    actual = run_experiment(
        output_dir=tmp_path, levels=[10], repeatability_fn=supplied_repeatability,
        detector_harris=supplied_harris, detector_hl=supplied_hl, pyramid_fn=supplied_pyramid,
    )
    assert actual["status"] == "R3_MEASURED"
    assert pyramid_calls == [{"sigma0": 1.2, "xi": 1.2, "n_levels": 10}]
    assert [call[:2] for call in detector_calls] == [
        ("harris", (128, 160)), ("harris", (384, 480)), ("hl", (128, 160)), ("hl", (384, 480)),
    ]
    assert len(official_calls) == 2
    for call_index, source_index in enumerate((0, 2)):
        for side_index in (0, 1):
            detected = detector_calls[source_index + side_index][2]
            expected = detected[:, [0, 1, detected.shape[1] - 1]]
            np.testing.assert_allclose(official_calls[call_index][side_index], expected, rtol=1e-9, atol=1e-12)
    row = actual["rows"][0]
    for prefix in ("hl", "harris"):
        assert row[prefix + "_repeatability_official"] == row[prefix + "_repeatability_diagnostic"]
    assert json.loads((tmp_path / "a1_results.json").read_text(encoding="utf-8"))["rows"] == actual["rows"]


def test_new_notebook_cells_execute_and_reuse_existing_detectors(report):
    notebook = json.loads((ROOT / "bt1_TEN_NHOM.ipynb").read_text(encoding="utf-8"))
    cells = notebook["cells"]
    start = next(i for i, cell in enumerate(cells) if cell["id"] == "2354b9cc")
    stop = next(i for i, cell in enumerate(cells) if cell["id"] == "37d91ebb")
    new_cells = cells[start + 1:stop]
    code_cells = [cell for cell in new_cells if cell["cell_type"] == "code"]
    assert code_cells, "Cặp 1 must contain executed experimental code."
    assert not any("CHỜ R2 BÀN GIAO" in "".join(cell["source"]) for cell in new_cells)
    experiment_calls = set()
    for cell in code_cells:
        assert "".join(cell["source"]).strip(), "Experimental code cells must not be empty."
        tree = ast.parse("".join(cell["source"]))
        experiment_calls.update(
            node.func.id for node in ast.walk(tree)
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
        )
        assert not any(
            isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] in {"r1", "r2"}
            or isinstance(node, ast.Import) and any(alias.name.split(".")[0] in {"r1", "r2"} for alias in node.names)
            for node in ast.walk(tree)
        ), "The submission notebook must use its existing functions without repository-only imports."
    assert {"harris_classic", "harris_laplace", "scale_pyramid", "_r24_measure"} <= experiment_calls
    assert all(cell["outputs"] for cell in code_cells)
    assert not any(output["output_type"] == "error" for cell in code_cells for output in cell["outputs"])
    assert any("image/png" in output.get("data", {}) for cell in code_cells for output in cell["outputs"])
    output_text = "\n".join(
        "".join(output.get("text", [])) + "\n" + "\n".join(
            "".join(value) if isinstance(value, list) else value
            for key, value in output.get("data", {}).items() if key in {"text/plain", "text/html"}
        )
        for cell in code_cells for output in cell["outputs"]
    )
    assert "n_levels" in output_text
    assert "0.750000" in output_text and "0.787879" in output_text
    html_outputs = [
        output["data"]["text/html"]
        for cell in code_cells for output in cell["outputs"]
        if "text/html" in output.get("data", {})
    ]
    assert len(html_outputs) == 1

    class TableRows(HTMLParser):
        def __init__(self):
            super().__init__()
            self.rows = []
            self.row = []
            self.cell = None

        def handle_starttag(self, tag, attrs):
            if tag == "tr":
                self.row = []
            elif tag in {"td", "th"}:
                self.cell = []

        def handle_data(self, data):
            if self.cell is not None:
                self.cell.append(data)

        def handle_endtag(self, tag):
            if tag in {"td", "th"}:
                self.row.append("".join(self.cell).strip())
                self.cell = None
            elif tag == "tr":
                self.rows.append(self.row)

    table = TableRows()
    raw_html = html_outputs[0]
    table.feed("".join(raw_html) if isinstance(raw_html, list) else raw_html)
    mapping = {
        "n_levels": "n_levels", "sigma_max": "sigma_max",
        "hl_a": "hl_points_a", "hl_b": "hl_points_b", "hl_valid": "hl_eligible",
        "hl_matched": "hl_matched", "hl_repeatability": "hl_repeatability_diagnostic",
        "harris_repeatability": "harris_repeatability_diagnostic",
    }
    assert table.rows[0] == list(mapping)
    assert len(table.rows[1:]) == len(report["rows"]) == 23
    for displayed_row, saved_row in zip(table.rows[1:], report["rows"]):
        assert len(displayed_row) == len(mapping)
        for displayed, canonical_key in zip(displayed_row, mapping.values()):
            expected = saved_row[canonical_key]
            if isinstance(expected, int):
                assert int(displayed) == expected
            else:
                # The human-facing HTML uses six decimals; JSON/CSV retain precision.
                assert float(displayed) == pytest.approx(expected, abs=5e-7, rel=0)
    definitions = []
    for cell in cells:
        if cell["cell_type"] == "code":
            definitions.extend(
                node.name for node in ast.walk(ast.parse("".join(cell["source"])))
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
            )
    for name in ("harris_classic", "harris_laplace", "scale_pyramid", "log_normalized"):
        assert definitions.count(name) == 1, f"Duplicate or missing detector definition: {name}"
