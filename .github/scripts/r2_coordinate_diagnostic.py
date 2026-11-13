"""Read-only diagnostics; no detector or archived data is changed."""
from pathlib import Path
import hashlib
import io
import json
import locale
import platform
import sys
import contextlib

import cv2
import numpy as np
import scipy
from scipy.ndimage._filters import _gaussian_kernel1d

from r1.r1_harris import gaussian_blur, harris_response, nms_2d
from r2.harris_laplace import harris_laplace, log_normalized, scale_pyramid

root = Path.cwd()
output = Path(sys.argv[1] if len(sys.argv) > 1 else 'coordinate-diagnostics')
output.mkdir(parents=True, exist_ok=True)
with np.load(root / 'r2/results/r24/r24_points.npz', allow_pickle=False) as saved:
    image = saved['image_b'].copy()
    archived = saved['harris_laplace_b'].copy()
sigmas = scale_pyramid(1.2, 1.2, 18)
level = 11
sigma = float(sigmas[level])
sigma_d = 0.7 * sigma
blur = gaussian_blur(image, sigma_d)
ly, lx = np.gradient(blur)
xx, xy, yy = lx * lx, lx * ly, ly * ly
sxx, sxy, syy = (gaussian_blur(values, sigma) for values in (xx, xy, yy))
mxx, mxy, myy = (sigma_d ** 2 * values for values in (sxx, sxy, syy))
response = harris_response(image, sigma_i=sigma, sigma_d=sigma_d, k=0.04)
nms = nms_2d(response)
logs = [log_normalized(image, float(sigmas[i])) for i in (level - 1, level, level + 1)]
actual = harris_laplace(image, sigmas)
patch = np.s_[43:53, 52:62]
arrays = dict(image=image, sigmas=sigmas, response=response, nms=nms,
              log_prev=logs[0], log_current=logs[1], log_next=logs[2],
              actual_points=actual, archived_points=archived,
              kernel_d=_gaussian_kernel1d(sigma_d, 0, int(4 * sigma_d + 0.5)),
              kernel_i=_gaussian_kernel1d(sigma, 0, int(4 * sigma + 0.5)))
for name, values in dict(blur_d=blur, lx=lx, ly=ly, xx=xx, xy=xy, yy=yy,
                         smoothed_xx=sxx, smoothed_xy=sxy, smoothed_yy=syy,
                         mxx=mxx, mxy=mxy, myy=myy).items():
    arrays[name + '_patch'] = values[patch]
np.savez_compressed(output / 'maps.npz', **arrays)
summary = dict(platform=platform.platform(), python=sys.version,
               default_encoding=locale.getencoding(), numpy=np.__version__, scipy=scipy.__version__,
               opencv=cv2.__version__, sigma=sigma, sigma_hex=sigma.hex(), sigma_d_hex=sigma_d.hex(),
               image_sha256=hashlib.sha256(image.tobytes()).hexdigest(), points=[])
for row, col in [(47, 57), (48, 56), (47, 56), (48, 57)]:
    value = float(response[row, col])
    blockers = []
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == dc == 0:
                continue
            neighbor = float(response[row + dr, col + dc])
            passes = value > neighbor if (dr, dc) < (0, 0) else value >= neighbor
            if not passes:
                blockers.append(dict(coordinate=[row + dr, col + dc], value=neighbor,
                                     hex=neighbor.hex(), delta=value - neighbor))
    summary['points'].append(dict(coordinate=[row, col], response=value, hex=value.hex(),
        nms=bool(nms[row, col]), blockers=blockers,
        log_values=[float(a[row, col]) for a in logs],
        log_peak=bool(logs[1][row, col] > logs[0][row, col] and logs[1][row, col] > logs[2][row, col]),
        selected=bool(np.any(np.all(actual[:, :3] == [row, col, sigma], axis=1)))))
summary['actual_only_xy'] = sorted(set(map(tuple, actual[:, :2])) - set(map(tuple, archived[:, :2])))
summary['archive_only_xy'] = sorted(set(map(tuple, archived[:, :2])) - set(map(tuple, actual[:, :2])))
summary['source_hashes'] = {str(p): hashlib.sha256(p.read_bytes().replace(b'\r\n', b'\n')).hexdigest()
                            for p in [Path('r1/r1_harris.py'), Path('r2/harris_laplace.py')]}
(output / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
config = io.StringIO()
with contextlib.redirect_stdout(config):
    np.show_config()
    scipy.show_config()
(output / 'build-config.txt').write_text(config.getvalue(), encoding='utf-8')
print(json.dumps(summary, indent=2))
