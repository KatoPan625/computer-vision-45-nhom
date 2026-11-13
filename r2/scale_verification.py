"""Kiểm chứng tỉ lệ R2.4/A3 có thể tái lập; số đo chẩn đoán chưa thay thế R3.1.

Chạy từ thư mục gốc dự án:
    .venv/bin/python -m r2.scale_verification
Truyền --repeatability-module <module> sau khi R3 bàn giao phần cài đặt.
"""

import argparse
import hashlib
import importlib
import json
import os
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter

from r1.r1_harris import harris_classic
from r2.harris_laplace import harris_laplace, scale_pyramid


FACTOR = 3
EPS = 3.0


def _source_image():
    image = np.full((128, 160), 0.1, dtype=np.float64)
    for row, col, height, width, value in (
        (12, 15, 8, 8, 0.9),
        (45, 35, 14, 14, 0.7),
        (80, 15, 26, 26, 0.6),
        (25, 90, 22, 34, 0.85),
    ):
        image[row:row + height, col:col + width] = value
    return gaussian_filter(image, sigma=1.0, mode="reflect")


def _transform(row, col):
    return FACTOR * (row + 0.5) - 0.5, FACTOR * (col + 0.5) - 0.5


def _diagnostic_matches(points_a, points_b, target_shape, eps=EPS):
    projected = np.array([_transform(row, col) for row, col in points_a[:, :2]])
    projected = projected.reshape(-1, 2)
    height, width = target_shape
    eligible = (
        (projected[:, 0] >= 0) & (projected[:, 0] <= height - 1)
        & (projected[:, 1] >= 0) & (projected[:, 1] <= width - 1)
    )
    projected = projected[eligible]
    distances = np.full(len(projected), np.inf, dtype=np.float64)
    if len(projected) and len(points_b):
        displacement = projected[:, None, :] - points_b[None, :, :2]
        distances = np.sqrt(np.sum(displacement**2, axis=2)).min(axis=1)
    matched = distances <= eps
    count = len(projected)
    return {
        "diagnostic_repeatability": float(matched.mean()) if count else 0.0,
        "eligible_source_points": count,
        "matched_source_points": int(matched.sum()),
        "points_a": len(points_a),
        "points_b": len(points_b),
        "unique_locations_a": len(np.unique(points_a[:, :2], axis=0)),
        "unique_locations_b": len(np.unique(points_b[:, :2], axis=0)),
        "median_nearest_distance_px": (
            float(np.median(distances)) if count and np.isfinite(distances).all() else None
        ),
        "official_r3_repeatability": None,
    }, distances, eligible


def _verify_diagnostic():
    source = np.array([[0, 0, 1], [2, 3, 1], [100, 100, 1]], dtype=np.float64)
    target = np.array([[1, 1, 1], [10, 10, 1]], dtype=np.float64)
    summary, distances, _ = _diagnostic_matches(source, target, (20, 20))
    assert summary["eligible_source_points"] == 2
    assert summary["matched_source_points"] == 2
    np.testing.assert_allclose(distances, [0, 3], rtol=0, atol=0)
    summary, _, _ = _diagnostic_matches(source, target[:1], (20, 20))
    assert summary["diagnostic_repeatability"] == 0.5
    summary, _, _ = _diagnostic_matches(source[:0], target, (20, 20))
    assert summary["diagnostic_repeatability"] == 0
    summary, _, _ = _diagnostic_matches(source[:1], target[:0], (20, 20))
    assert summary["diagnostic_repeatability"] == 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("r2/results/r24"))
    parser.add_argument("--repeatability-module")
    args = parser.parse_args()
    _verify_diagnostic()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)

    image_a = _source_image()
    image_b = cv2.resize(image_a, None, fx=FACTOR, fy=FACTOR, interpolation=cv2.INTER_LINEAR)
    sigmas = scale_pyramid(sigma0=1.2, xi=1.2, n_levels=18)
    params = {"k": 0.04, "thresh_rel": 0.01}
    points = {
        "harris": (harris_classic(image_a, **params), harris_classic(image_b, **params)),
        "harris_laplace": (
            harris_laplace(image_a, sigmas, **params),
            harris_laplace(image_b, sigmas, **params),
        ),
    }
    official = None
    if args.repeatability_module:
        official = getattr(importlib.import_module(args.repeatability_module), "repeatability")
        if not callable(official):
            raise TypeError("R3 repeatability must be callable")

    results = {}
    arrays = {"image_a": image_a, "image_b": image_b, "sigmas": sigmas}
    for name, (points_a, points_b) in points.items():
        summary, distances, eligible = _diagnostic_matches(points_a, points_b, image_b.shape)
        if official is not None:
            score_a = points_a[:, [0, 1, points_a.shape[1] - 1]]
            score_b = points_b[:, [0, 1, points_b.shape[1] - 1]]
            score = float(official(score_a, score_b, _transform, image_b.shape, eps=EPS))
            if not np.isfinite(score) or not 0 <= score <= 1:
                raise ValueError("R3 repeatability must be finite and in [0,1]")
            summary["official_r3_repeatability"] = score
        results[name] = summary
        arrays[name + "_a"] = points_a
        arrays[name + "_b"] = points_b
        arrays[name + "_distances"] = distances
        arrays[name + "_eligible"] = eligible
    np.savez_compressed(output / "r24_points.npz", **arrays)

    root = Path(__file__).resolve().parents[1]
    image_paths = {
        "original": root / "anh/r2_a3_original.png",
        "scaled_3x": root / "anh/r2_a3_scaled_3x.png",
        "comparison": root / "anh/r2_a3_scale_comparison.png",
    }
    image_paths["original"].parent.mkdir(parents=True, exist_ok=True)
    for name, image in (("original", image_a), ("scaled_3x", image_b)):
        png_image = np.rint(image * 65535).astype(np.uint16)
        if not cv2.imwrite(str(image_paths[name]), png_image):
            raise OSError(f"Không lưu được ảnh: {image_paths[name]}")
    report = {
        "status": "R3_MEASURED" if official else "PROVISIONAL_AWAITING_R3_1",
        "image": "Fixed four rectangles on a gray background, Gaussian sigma=1.0",
        "shape_a": list(image_a.shape),
        "shape_b": list(image_b.shape),
        "image_files": {name: path.relative_to(root).as_posix() for name, path in image_paths.items()},
        "png_encoding": "16-bit grayscale; detection and scoring still use original float64 arrays",
        "resize": "cv2.INTER_LINEAR, factor=3",
        "transform_row_col": "(3*(row+0.5)-0.5, 3*(col+0.5)-0.5)",
        "metric": "Directed A->B: fraction of visible projected source points within eps of any B point",
        "matching": "Euclidean distance <= eps; many-to-one; positions only, no sigma matching",
        "eps_px_in_b": EPS,
        "harris_parameters": {"sigma_i": 2.0, "sigma_d": 1.4, **params},
        "harris_laplace_parameters": {"sigmas": sigmas.tolist(), "log_thresh": 0.0, **params},
        "scale_range_note": "One fixed shared scale sequence for both images; no parameter sweep",
        "repeatability_module": args.repeatability_module,
        "implementation_sha256": {
            name: hashlib.sha256((root / name).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for name in ("r1/r1_harris.py", "r2/harris_laplace.py")
        },
        "results": results,
    }
    (output / "r24_results.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8",
    )

    os.environ.setdefault("MPLCONFIGDIR", "/tmp/cv45-r24-matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    figure, axes = plt.subplots(2, 2, figsize=(12, 9), layout="constrained")
    for row, (name, pair) in enumerate(points.items()):
        summary = results[name]
        for col, (image, detected) in enumerate(zip((image_a, image_b), pair)):
            axis = axes[row, col]
            axis.imshow(image, cmap="gray", vmin=0, vmax=1)
            axis.scatter(detected[:, 1], detected[:, 0], s=25, facecolors="none", edgecolors="tab:red")
            axis.set_title(f"{name}: {'A' if col == 0 else 'B (3x)'} — {len(detected)} points")
            axis.set_xlabel("col (px)")
            axis.set_ylabel("row (px)")
        score = summary["diagnostic_repeatability"]
        annotation = (
            f"Diagnostic A→B: {summary['matched_source_points']}/{summary['eligible_source_points']} = {score:.4f}\n"
            f"eps={EPS:g} px in B; R3.1 not substituted"
        )
        if summary["official_r3_repeatability"] is not None:
            annotation = (
                f"R3.1 A→B: {summary['official_r3_repeatability']:.4f}\n"
                f"Independent diagnostic: {score:.4f}; eps={EPS:g} px in B"
            )
        axes[row, 1].text(
            0.02, 0.02, annotation,
            transform=axes[row, 1].transAxes, fontsize=9,
            bbox={"facecolor": "white", "alpha": 0.9, "edgecolor": "none"},
        )
    figure.suptitle("R2.4 / A3 — fixed 3x scale check\nDiagnostic scores only; official R3.1 pending" if not official
                     else "R2.4 / A3 — fixed 3x scale check (R3.1 measured)", fontsize=14)
    figure.savefig(image_paths["comparison"], dpi=160)
    figure.savefig(output / "r24_scale_comparison.png", dpi=160)
    plt.close(figure)
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
