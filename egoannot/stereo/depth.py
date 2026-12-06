"""Stage 4, Stereo depth: semi-global block matching on the rectified eyes.

SGBM's disp12MaxDiff runs a left-right consistency check, so pixels the two eyes disagree on are left
empty instead of guessed. SGBM+WLS (opencv-contrib) fills and smooths along image edges and gives a
confidence map. Depth is used for measurement (contact, one-eye hands) at full depth_width; only a small
preview is stored.
"""
from __future__ import annotations

import cv2
import numpy as np

from .calib import Rectifier


class DepthEngine:
    def __init__(self, engine: str, rect: Rectifier, num_disparities: int, block_size: int) -> None:
        self.engine, self.rect = engine, rect
        nd = max(16, int(np.ceil(num_disparities / 16)) * 16)
        bs = block_size | 1
        self.sgbm = cv2.StereoSGBM_create(minDisparity=0, numDisparities=nd, blockSize=bs,
                                          P1=8 * bs * bs, P2=32 * bs * bs, disp12MaxDiff=1, uniquenessRatio=10,
                                          speckleWindowSize=100, speckleRange=2, preFilterCap=31,
                                          mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)
        self.wls = self.right = None
        if engine == "sgbm_wls":
            if not hasattr(cv2, "ximgproc"):
                raise RuntimeError("SGBM+WLS needs opencv-contrib-python")
            self.right = cv2.ximgproc.createRightMatcher(self.sgbm)
            self.wls = cv2.ximgproc.createDisparityWLSFilter(self.sgbm)
            self.wls.setLambda(8000.0)
            self.wls.setSigmaColor(1.5)
        self.min_disp = 1.0

    def compute(self, rl: np.ndarray, rr: np.ndarray) -> tuple[np.ndarray, float]:
        """Rectified BGR pair -> (depth in metres, NaN where unknown; share of pixels with depth)."""
        gl = cv2.cvtColor(rl, cv2.COLOR_BGR2GRAY) if rl.ndim == 3 else rl
        gr = cv2.cvtColor(rr, cv2.COLOR_BGR2GRAY) if rr.ndim == 3 else rr
        dl = self.sgbm.compute(gl, gr)
        if self.wls is not None:
            dr = self.right.compute(gr, gl)
            disp = self.wls.filter(dl, gl, disparity_map_right=dr).astype(np.float32) / 16.0
            conf = self.wls.getConfidenceMap()
            disp[conf < 100] = 0
        else:
            disp = dl.astype(np.float32) / 16.0
        valid = disp > self.min_disp
        depth = np.full(disp.shape, np.nan, np.float32)
        depth[valid] = self.rect.f * self.rect.baseline_m / disp[valid]
        return depth, float(valid.mean())


def preview(depth: np.ndarray, width: int = 320) -> np.ndarray:
    """uint16 millimetres, 0 = unknown, at `width`."""
    h, w = depth.shape
    small = cv2.resize(np.nan_to_num(depth, nan=0.0), (width, int(round(h * width / w))), interpolation=cv2.INTER_NEAREST)
    return np.clip(small * 1000.0, 0, 65535).astype(np.uint16)


def colorize(mm: np.ndarray, near: float = 200, far: float = 1500) -> np.ndarray:
    """Depth preview -> BGR image for display (near = light, far = dark, unknown = black)."""
    x = np.clip((far - mm.astype(np.float32)) / (far - near), 0, 1)
    img = cv2.applyColorMap((x * 255).astype(np.uint8), cv2.COLORMAP_BONE)
    img[mm == 0] = 0
    return img


def surface_gap_mm(depth: np.ndarray, rect: Rectifier, tips: np.ndarray, hand: np.ndarray,
                   r_in: float = 6, r_out: float = 18) -> float:
    """How far (mm) the nearest fingertip is in front of the surface around it, along the line of sight.
    tips: (k,3) fingertip points, hand: (21,3) the whole hand, both in the rectified left frame (metres).
    The hand itself is masked out so the 'surface' is what is behind or beside it. NaN if unknown."""
    h, w = depth.shape
    uv_hand = rect.project(hand)
    ok = ~np.isnan(uv_hand).any(1)
    if ok.sum() < 3:
        return float("nan")
    mask = np.zeros((h, w), np.uint8)
    hull = cv2.convexHull(uv_hand[ok].astype(np.float32)).astype(np.int32)
    cv2.fillConvexPoly(mask, hull, 1)
    mask = cv2.dilate(mask, np.ones((7, 7), np.uint8))
    best = float("nan")
    for X in tips:
        if np.isnan(X).any():
            continue
        u, v = rect.project(X[None])[0]
        if not (0 <= u < w and 0 <= v < h):
            continue
        y0, y1 = int(max(0, v - r_out)), int(min(h, v + r_out + 1))
        x0, x1 = int(max(0, u - r_out)), int(min(w, u + r_out + 1))
        yy, xx = np.mgrid[y0:y1, x0:x1]
        rr = np.hypot(xx - u, yy - v)
        ring = (rr >= r_in) & (rr <= r_out) & (mask[y0:y1, x0:x1] == 0)
        vals = depth[y0:y1, x0:x1][ring]
        vals = vals[~np.isnan(vals)]
        if len(vals) < 8:
            continue
        # the ring can still catch the hand's own edge or the object it holds (both nearer than the
        # surface), so the surface is taken from the farther part of the ring
        gap = (float(np.percentile(vals, 75)) - float(X[2])) * 1000.0
        best = gap if np.isnan(best) else min(best, gap)
    return best
