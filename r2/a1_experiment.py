"""R2.5/R2.6: sweep the delivered Harris-Laplace detector without changing it.

Run from the repository root with ``python -m r2.a1_experiment``.
The notebook can supply its existing functions through ``run_experiment``;
this module contains orchestration, diagnostics and plots, not another detector.
All scores remain provisional until an explicit R3.1 function is supplied.
"""

import argparse
import csv
import hashlib
import importlib
import json
import os
from numbers import Integral
from pathlib import Path
import platform

import cv2
import numpy as np
import scipy

from r1.r1_harris import harris_classic
from r2.scale_verification import EPS, FACTOR, _diagnostic_matches, _source_image, _transform
from r2.harris_laplace import harris_laplace, log_normalized, scale_pyramid


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = ROOT / "r2/results/a1"
REFERENCE_LEVELS = 18
SIGMA0 = 1.2
XI = 1.2
PARAMS = {"k": 0.04, "thresh_rel": 0.01}


def _sha256(path):
    content = path.read_bytes()
    if path.suffix in {".py", ".json"}:
        content = content.replace(b"\r\n", b"\n")
    return hashlib.sha256(content).hexdigest()


def _write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _load_inputs():
    """Use the archived float arrays; verify PNGs, never re-save them."""
    archive = ROOT / "r2/results/r24/r24_points.npz"
    with np.load(archive, allow_pickle=False) as data:
        image_a = data["image_a"].copy()
        image_b = data["image_b"].copy()
        reference = {
            "harris_a": data["harris_a"].copy(),
            "harris_b": data["harris_b"].copy(),
            "hl_a": data["harris_laplace_a"].copy(),
            "hl_b": data["harris_laplace_b"].copy(),
        }
    if image_a.dtype != np.float64 or image_b.dtype != np.float64:
        raise ValueError("R2.4 archived images must be exact float64 inputs")
    np.testing.assert_array_equal(image_a, _source_image())
    expected_b = cv2.resize(
        image_a, None, fx=FACTOR, fy=FACTOR, interpolation=cv2.INTER_LINEAR,
    )
    np.testing.assert_array_equal(image_b, expected_b)
    for name, image in (("r2_a3_original.png", image_a), ("r2_a3_scaled_3x.png", image_b)):
        path = ROOT / "anh" / name
        png = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
        if png is None or png.dtype != np.uint16:
            raise ValueError(f"Expected archived 16-bit input PNG: {path}")
        np.testing.assert_array_equal(png, np.rint(image * 65535).astype(np.uint16))
    image_a.setflags(write=False)
    image_b.setflags(write=False)
    return image_a, image_b, reference


def _measure(points_a, points_b, shape_b, repeatability_fn):
    summary, distances, eligible = _diagnostic_matches(points_a, points_b, shape_b, eps=EPS)
    if repeatability_fn is not None:
        # Drop only sigma from an (N,4) array; preserve the response column.
        measured_a = points_a[:, [0, 1, points_a.shape[1] - 1]]
        measured_b = points_b[:, [0, 1, points_b.shape[1] - 1]]
        score = float(repeatability_fn(measured_a, measured_b, _transform, shape_b, eps=EPS))
        if not np.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("R3.1 repeatability must return a finite score in [0,1]")
        summary["official_r3_repeatability"] = score
    return summary, distances, eligible


def _metric_fields(prefix, summary):
    return {
        f"{prefix}_points_a": summary["points_a"],
        f"{prefix}_points_b": summary["points_b"],
        f"{prefix}_eligible": summary["eligible_source_points"],
        f"{prefix}_matched": summary["matched_source_points"],
        f"{prefix}_repeatability_diagnostic": summary["diagnostic_repeatability"],
        f"{prefix}_repeatability_official": summary["official_r3_repeatability"],
        f"{prefix}_unique_locations_a": summary["unique_locations_a"],
        f"{prefix}_unique_locations_b": summary["unique_locations_b"],
    }


def _selection_diagnostics(image_a, image_b, sigmas, hl_a, hl_b, detector_harris, log_fn):
    """Count delivered per-scale Harris candidates, then inspect actual LoG values."""
    rows = []
    candidates_a = {}
    for image_name, image, selected in (("A", image_a, hl_a), ("B", image_b, hl_b)):
        for level in range(1, len(sigmas) - 1):
            sigma = float(sigmas[level])
            candidates = detector_harris(image, sigma_i=sigma, sigma_d=0.7 * sigma, **PARAMS)
            retained = selected[selected[:, 2] == sigma]
            candidate_coords = set(map(tuple, candidates[:, :2]))
            if not set(map(tuple, retained[:, :2])).issubset(candidate_coords):
                raise AssertionError("HL retained coordinates must belong to per-scale Harris candidates")
            rows.append({
                "image": image_name, "n_levels": len(sigmas), "level_index": level,
                "sigma": sigma, "harris_candidates": len(candidates),
                "hl_retained": len(retained), "rejected": len(candidates) - len(retained),
            })
            if image_name == "A":
                candidates_a[level] = candidates
        if sum(row["hl_retained"] for row in rows if row["image"] == image_name) != len(selected):
            raise AssertionError("Per-scale retained counts must equal the full HL count")

    logs = [log_fn(image_a, float(sigma)) for sigma in sigmas]
    for level, candidates in candidates_a.items():
        kept = hl_a[hl_a[:, 2] == sigmas[level]]
        expected = []
        for point in candidates:
            row, col = map(int, point[:2])
            if (logs[level][row, col] > logs[level - 1][row, col]
                    and logs[level][row, col] > logs[level + 1][row, col]
                    and logs[level][row, col] > 0):
                expected.append((row, col))
        if set(expected) != set(map(tuple, kept[:, :2])):
            raise AssertionError("Delivered HL selection must equal strict LoG maxima among candidates")

    examples = {}
    if len(hl_a):
        kept_point = hl_a[0]  # Highest actual retained Harris response; no manual coordinate tuning.
        preferred_level = int(np.flatnonzero(sigmas == kept_point[2])[0])
        for level in [preferred_level] + [i for i in candidates_a if i != preferred_level]:
            retained_coords = set(map(tuple, hl_a[hl_a[:, 2] == sigmas[level], :2]))
            rejected = [p for p in candidates_a[level] if tuple(p[:2]) not in retained_coords]
            if rejected:
                examples["rejected"] = (level, rejected[0])
                break
        examples["retained"] = (preferred_level, kept_point[[0, 1, 3]])
    elif candidates_a:
        for level, candidates in candidates_a.items():
            if len(candidates):
                examples["rejected"] = (level, candidates[0])
                break
    details = {}
    for name, (level, point) in examples.items():
        row, col = map(int, point[:2])
        profile = [float(log[row, col]) for log in logs]
        details[name] = {
            "image": "A", "row": row, "col": col, "level_index": level,
            "sigma": float(sigmas[level]), "harris_response": float(point[2]),
            "log_prev": profile[level - 1], "log_current": profile[level],
            "log_next": profile[level + 1], "sigmas": sigmas.tolist(),
            "log_profile": profile,
            "strict_scale_maximum": bool(profile[level] > profile[level - 1]
                                         and profile[level] > profile[level + 1]),
            "selection_rule": "strongest retained point; strongest rejected candidate at its level if available",
        }
    return rows, details


def _make_plots(output, rows, arrays, baseline, examples, official):
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/cv45-a1-matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Circle

    status = "R3.1 supplied" if official else "Diagnostic scores; official R3.1 pending"
    artifacts = {}
    levels = np.array([row["n_levels"] for row in rows])
    scores = np.array([row["hl_repeatability_diagnostic"] for row in rows])
    has_denominator = np.array([row["hl_eligible"] > 0 for row in rows])
    fig, ax = plt.subplots(figsize=(10, 5.6), layout="constrained")
    ax.plot(levels, np.where(has_denominator, scores, np.nan), "o-", label="Harris-Laplace (diagnostic)")
    ax.axhline(baseline["diagnostic_repeatability"], color="tab:orange", linestyle="--",
               label="Fixed Harris baseline (diagnostic)")
    if np.any(~has_denominator):
        ax.scatter(levels[~has_denominator], np.zeros((~has_denominator).sum()),
                   facecolors="none", edgecolors="tab:blue", s=65,
                   label="No eligible A points: undefined (stored convention: 0)")
    if official:
        ax.plot(levels, [row["hl_repeatability_official"] for row in rows], ":", color="tab:green",
                label="Harris-Laplace (R3.1)")
        ax.axhline(baseline["official_r3_repeatability"], color="tab:red", linestyle=":",
                   label="Fixed Harris baseline (R3.1)")
    ax.set(title=f"A1: directed repeatability under 3x resize\n{status}",
           xlabel="n_levels (sigma0=1.2, xi=1.2)", ylabel="Matched / eligible A points",
           ylim=(-0.055, 1.055), xticks=levels[::2])
    ax.grid(alpha=0.25)
    ax.legend(loc="lower right", fontsize=8)
    name = "a1_repeatability.png"
    fig.savefig(output / name, dpi=160)
    plt.close(fig)
    artifacts["repeatability_plot"] = name

    fig, ax = plt.subplots(figsize=(10, 5.6), layout="constrained")
    for image, color in (("a", "tab:blue"), ("b", "tab:green")):
        ax.plot(levels, [row[f"hl_points_{image}"] for row in rows], "o-", color=color,
                label=f"Harris-Laplace in {image.upper()}")
        ax.axhline(baseline[f"points_{image}"], color=color, linestyle="--",
                   label=f"Fixed Harris in {image.upper()}")
    ax.set(title="A1: detected keypoints as the scale pyramid expands\nA: 128 x 160; B: 384 x 480 (3x)",
           xlabel="n_levels (sigma0=1.2, xi=1.2)", ylabel="Detected keypoints (including distinct scales)",
           xticks=levels[::2])
    ax.grid(alpha=0.25)
    ax.legend()
    name = "a1_keypoints.png"
    fig.savefig(output / name, dpi=160)
    plt.close(fig)
    artifacts["keypoint_plot"] = name

    if "hl_n18_a" in arrays:
        fig, axes = plt.subplots(2, 2, figsize=(12, 9), layout="constrained")
        for row_index, detector in enumerate(("harris", "hl_n18")):
            for col_index, image_name in enumerate(("a", "b")):
                ax = axes[row_index, col_index]
                image = arrays[f"image_{image_name}"]
                points = arrays[f"{detector}_{image_name}"]
                ax.imshow(image, cmap="gray", vmin=0, vmax=1)
                ax.scatter(points[:, 1], points[:, 0], s=18, c="tab:red", marker="+")
                if row_index:
                    for point in points:
                        ax.add_patch(Circle((point[1], point[0]), np.sqrt(2) * point[2],
                                            fill=False, color="tab:cyan", linewidth=0.65, alpha=0.7))
                name = "Harris" if not row_index else "Harris-Laplace (n_levels=18)"
                ax.set(title=f"{name} in {image_name.upper()}: {len(points)} points",
                       xlabel="col (px)", ylabel="row (px)")
        axes[1, 1].legend(handles=[Line2D([], [], color="tab:red", marker="+", linestyle="None",
                                        label="Position"),
                                  Line2D([], [], color="tab:cyan", label="Radius sqrt(2) x sigma")],
                          loc="lower right", fontsize=8)
        fig.suptitle("A1: fixed reference n_levels=18 from R2.4 (not selected for best score)")
        name = "a1_comparison_n18.png"
        fig.savefig(output / name, dpi=160)
        plt.close(fig)
        artifacts["comparison_plot"] = name

    if examples:
        fig, ax = plt.subplots(figsize=(10, 5.6), layout="constrained")
        for name, detail in examples.items():
            label = f"{name}: ({detail['row']}, {detail['col']}), tested sigma={detail['sigma']:.3g}"
            (line,) = ax.plot(detail["sigmas"], detail["log_profile"], "o-", label=label)
            ax.scatter([detail["sigma"]], [detail["log_current"]], s=150,
                       facecolors="none", edgecolors=line.get_color(), linewidths=2)
        ax.set(title="A1: normalized LoG at actual Harris candidates in A (n_levels=18)\n"
                     "A strict scale maximum is required at the tested candidate scale",
               xlabel="sigma (logarithmic axis)", ylabel="sigma^2 x abs(Lxx + Lyy)", xscale="log")
        ax.grid(alpha=0.25)
        ax.legend(fontsize=8)
        name = "a1_log_profiles.png"
        fig.savefig(output / name, dpi=160)
        plt.close(fig)
        artifacts["log_profile_plot"] = name
    return artifacts, matplotlib.__version__


def run_experiment(output_dir=DEFAULT_OUTPUT, levels=range(3, 26), repeatability_fn=None,
                   detector_hl=harris_laplace, detector_harris=harris_classic,
                   pyramid_fn=scale_pyramid, log_fn=log_normalized):
    """Run each real detector configuration and write an auditable A1 delivery.

    ``repeatability_fn`` is opt-in; no R3 module name is guessed. The stored
    diagnostic follows R2.4, including the empty-denominator convention 0.
    Plots distinguish that convention from a defined measurement.
    """
    levels = list(levels)
    if not levels or any(isinstance(n, (bool, np.bool_)) or not isinstance(n, Integral) or n < 3
                         for n in levels):
        raise ValueError("levels must contain integers >= 3")
    levels = [int(n) for n in levels]
    if len(set(levels)) != len(levels) or levels != sorted(levels):
        raise ValueError("levels must be unique and increasing")
    for fn in (detector_hl, detector_harris, pyramid_fn, log_fn):
        if not callable(fn):
            raise TypeError("detector, pyramid and LoG arguments must be callable")
    if repeatability_fn is not None and not callable(repeatability_fn):
        raise TypeError("repeatability_fn must be callable or None")
    output = Path(output_dir).resolve()
    for protected in (ROOT / "anh", ROOT / "r2/results/r24"):
        if output == protected or output.is_relative_to(protected):
            raise ValueError("A1 output must not overwrite input images or R2.4 artifacts")
    image_a, image_b, reference = _load_inputs()
    protected_paths = (
        "r1/r1_harris.py", "r2/harris_laplace.py", "r2/scale_verification.py",
        "r2/a1_experiment.py", "r2/results/r24/r24_points.npz",
        "r2/results/r24/r24_results.json", "r2/results/r24/r24_scale_comparison.png",
        "anh/r2_a3_original.png", "anh/r2_a3_scaled_3x.png", "anh/r2_a3_scale_comparison.png",
    )
    source_hashes = {path: _sha256(ROOT / path) for path in protected_paths}
    harris_a = detector_harris(image_a, sigma_i=2.0, sigma_d=1.4, **PARAMS)
    harris_b = detector_harris(image_b, sigma_i=2.0, sigma_d=1.4, **PARAMS)
    baseline, distances, eligible = _measure(harris_a, harris_b, image_b.shape, repeatability_fn)
    arrays = {"image_a": image_a, "image_b": image_b, "harris_a": harris_a,
              "harris_b": harris_b, "harris_distances": distances, "harris_eligible": eligible}
    rows = []
    for n_levels in levels:
        sigmas = pyramid_fn(sigma0=SIGMA0, xi=XI, n_levels=n_levels)
        points_a = detector_hl(image_a, sigmas, log_thresh=0.0, **PARAMS)
        points_b = detector_hl(image_b, sigmas, log_thresh=0.0, **PARAMS)
        summary, distances, eligible = _measure(points_a, points_b, image_b.shape, repeatability_fn)
        row = {
            "n_levels": n_levels, "sigma0": SIGMA0, "xi": XI,
            "sigma_min": float(sigmas[0]), "sigma_max": float(sigmas[-1]),
            "sigma_selectable_min": float(sigmas[1]), "sigma_selectable_max": float(sigmas[-2]),
            **PARAMS, "log_thresh": 0.0, "eps": EPS,
            **_metric_fields("hl", summary), **_metric_fields("harris", baseline),
        }
        rows.append(row)
        prefix = f"hl_n{n_levels}"
        arrays.update({f"{prefix}_a": points_a, f"{prefix}_b": points_b,
                       f"{prefix}_sigmas": sigmas, f"{prefix}_distances": distances,
                       f"{prefix}_eligible": eligible})

    selection_rows, examples = [], {}
    if REFERENCE_LEVELS in levels:
        selection_rows, examples = _selection_diagnostics(
            image_a, image_b, arrays["hl_n18_sigmas"], arrays["hl_n18_a"], arrays["hl_n18_b"],
            detector_harris, log_fn,
        )
    output.mkdir(parents=True, exist_ok=True)
    _write_csv(output / "a1_results.csv", rows)
    np.savez_compressed(output / "a1_points.npz", **arrays)
    if selection_rows:
        _write_csv(output / "a1_scale_selection.csv", selection_rows)
    artifacts, matplotlib_version = _make_plots(
        output, rows, arrays, baseline, examples, repeatability_fn is not None,
    )
    artifacts.update({"results_csv": "a1_results.csv", "points_archive": "a1_points.npz",
                      "results_json": "a1_results.json"})
    if selection_rows:
        artifacts["scale_selection_csv"] = "a1_scale_selection.csv"
    report = {
        "status": "R3_MEASURED" if repeatability_fn is not None else "PROVISIONAL_AWAITING_R3_1",
        "config": {
            "levels": levels, "sigma0": SIGMA0, "xi": XI, **PARAMS, "log_thresh": 0.0,
            "eps_px_in_b": EPS, "harris_sigma_i": 2.0, "harris_sigma_d": 1.4,
            "scale_factor": FACTOR, "reference_n_levels": REFERENCE_LEVELS,
            "threshold_policy": "per-level max(R), preserving delivered R2.1-R2.4 implementation",
            "threshold_documentation_conflict": "docs/INTERFACE.md item 5 and R1_BLOCKERS.md say global; "
                "README and delivered R2 implementation/tests/results use per-level. No algorithm changed here.",
        },
        "metric": {
            "definition": "Directed A->B: matched eligible source points / eligible source points",
            "transform_row_col": "(3*(row+0.5)-0.5, 3*(col+0.5)-0.5)",
            "visibility": "0 <= projected row <= H_B-1 and 0 <= projected col <= W_B-1",
            "matching": "Nearest Euclidean B coordinate <= 3 px in B; many-to-one; no sigma matching",
            "empty_denominator": "stored score 0 by interface convention; not a defined observed repeatability",
            "duplicate_scale_locations": "Each (row,col,sigma) is a keypoint; same location at different sigmas counts separately",
            "official": "Explicit supplied R3.1 function" if repeatability_fn is not None else "Pending R3.1; all repeatability values are diagnostic",
        },
        "provenance": {
            "input_archive": "r2/results/r24/r24_points.npz",
            "input_pngs": ["anh/r2_a3_original.png", "anh/r2_a3_scaled_3x.png"],
            "shape_a": list(image_a.shape), "shape_b": list(image_b.shape),
            "input_dtype": "float64", "detector_input": "Exact archived float64 arrays, not quantized PNG pixels",
            "input_verification": {"source_image_exact": True, "cv2_linear_resize_exact": True,
                                   "png_16bit_quantization_exact": True},
            "source_sha256": source_hashes,
            "versions": {"python": platform.python_version(), "numpy": np.__version__,
                         "scipy": scipy.__version__, "opencv": cv2.__version__,
                         "matplotlib": matplotlib_version},
            "callables": {name: f"{getattr(fn, '__module__', 'unknown')}.{getattr(fn, '__qualname__', type(fn).__name__)}"
                          for name, fn in (("harris", detector_harris), ("harris_laplace", detector_hl),
                                           ("pyramid", pyramid_fn), ("log", log_fn),
                                           ("repeatability", repeatability_fn)) if fn is not None},
            "r24_reference_check": {
                "harris_a_exact": bool(np.array_equal(harris_a, reference["harris_a"])),
                "harris_b_exact": bool(np.array_equal(harris_b, reference["harris_b"])),
                "hl_n18_a_exact": bool(np.array_equal(arrays["hl_n18_a"], reference["hl_a"]))
                    if REFERENCE_LEVELS in levels else None,
                "hl_n18_b_exact": bool(np.array_equal(arrays["hl_n18_b"], reference["hl_b"]))
                    if REFERENCE_LEVELS in levels else None,
            },
        },
        "baseline": baseline, "rows": rows, "scale_selection": selection_rows,
        "selection_examples": examples, "artifacts": artifacts,
        "limitations": [
            "One synthetic image pair, one resize factor and one directional position-only metric",
            "Changing n_levels changes the maximum/selectable sigma with fixed sigma0 and xi",
            "Endpoints are excluded, so a scale becomes selectable only when its upper neighbor is present",
            "More detected points do not imply greater repeatability; a zero denominator is undefined",
            "Large sigmas can respond to whole objects or boundaries, not only the original small corners",
        ],
    }
    # Check that analysis did not modify inputs, previous deliverables or source modules.
    for path, digest in source_hashes.items():
        if _sha256(ROOT / path) != digest:
            raise AssertionError(f"Source or R2.4 artifact changed during A1 run: {path}")
    (output / "a1_results.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8",
    )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--repeatability-module", help="Explicit module exposing the delivered R3 repeatability")
    args = parser.parse_args()
    official = None
    if args.repeatability_module:
        official = getattr(importlib.import_module(args.repeatability_module), "repeatability")
    report = run_experiment(output_dir=args.output_dir, repeatability_fn=official)
    print(f"Status: {report['status']}; output: {args.output_dir}")
    print("n_levels, HL A/B, matched/eligible, HL diagnostic, fixed Harris diagnostic")
    for row in report["rows"]:
        print(f"{row['n_levels']:2d}: {row['hl_points_a']:3d}/{row['hl_points_b']:3d}, "
              f"{row['hl_matched']:3d}/{row['hl_eligible']:3d}, "
              f"{row['hl_repeatability_diagnostic']:.6f}, {row['harris_repeatability_diagnostic']:.6f}")


if __name__ == "__main__":
    main()
