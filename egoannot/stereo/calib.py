"""Stage 3, Calibration check: choose the calibration, rectify, and measure whether it fits this unit.

Source order: a per-unit calibration.json beside the take > calibration embedded in the MP4 > the bundled
reference (batch) calibration for the hardware version. A reference calibration is the model's average,
not this unit: Panoculon quotes a 0.45 deg median relative rotation between units, and 0.1 deg moves the
image about 1 px. So it is always checked here on the take itself.

Check (Panoculon's method and thresholds): match features between the rectified eyes; a correct
calibration puts each match on the same row. Median vertical offset at full resolution:
OK <= 1.5 px, CHECK <= 3 px, RECALIBRATE above. On CHECK/RECALIBRATE only pitch and roll of the
right eye are refined from the vertical offsets (intrinsics and baseline stay fixed, as Panoculon advises).
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .trinet import (FormatError, StereoCalibration, hardware_version, mp4_calibration, mp4_tmf, parse_calibration,
                     read_vts, reference_calibration)

OK_PX, CHECK_PX = 1.5, 3.0


@dataclass
class Rectifier:
    size: tuple[int, int]
    K: tuple[np.ndarray, np.ndarray]
    D: tuple[np.ndarray, np.ndarray]
    R1: np.ndarray
    R2: np.ndarray
    P1: np.ndarray
    P2: np.ndarray
    Q: np.ndarray
    maps: tuple

    @property
    def f(self) -> float:
        return float(self.P1[0, 0])

    @property
    def baseline_m(self) -> float:
        return float(-self.P2[0, 3] / self.P2[0, 0])

    @property
    def c(self) -> tuple[float, float]:
        return float(self.P1[0, 2]), float(self.P1[1, 2])

    def rectify(self, left: np.ndarray, right: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        (a1, b1), (a2, b2) = self.maps
        return cv2.remap(left, a1, b1, cv2.INTER_LINEAR), cv2.remap(right, a2, b2, cv2.INTER_LINEAR)

    def points(self, pts_px: np.ndarray, eye: int) -> np.ndarray:
        """Raw (distorted) pixel points at working size -> rectified pixel points."""
        p = np.asarray(pts_px, np.float64).reshape(-1, 1, 2)
        K, D = self.K[eye], self.D[eye]
        R, P = (self.R1, self.P1) if eye == 0 else (self.R2, self.P2)
        return cv2.fisheye.undistortPoints(p, K, D, R=R, P=P).reshape(-1, 2)

    def raw_points(self, rect_px: np.ndarray, eye: int = 0) -> np.ndarray:
        """Rectified pixel points -> raw (distorted) pixel points at working size (for drawing on the video)."""
        p = np.asarray(rect_px, np.float64).reshape(-1, 2)
        P = self.P1 if eye == 0 else self.P2
        R = self.R1 if eye == 0 else self.R2
        x = (p[:, 0] - P[0, 2]) / P[0, 0]   # a ray; P2's translation column does not apply to rays
        y = (p[:, 1] - P[1, 2]) / P[1, 1]
        rays = R.T @ np.stack([x, y, np.ones_like(x)])
        z = np.where(np.abs(rays[2]) < 1e-9, 1e-9, rays[2])
        n = np.stack([rays[0] / z, rays[1] / z], 1).reshape(-1, 1, 2)
        return cv2.fisheye.distortPoints(n, self.K[eye], self.D[eye]).reshape(-1, 2)

    def triangulate(self, xl: np.ndarray, yl: np.ndarray, xr: np.ndarray) -> np.ndarray:
        """Rectified left (x, y) and right x -> 3D points in the rectified left-camera frame, metres."""
        d = xl - xr
        z = np.where(d > 0.1, self.f * self.baseline_m / np.where(d > 0.1, d, 1.0), np.nan)
        cx, cy = self.c
        return np.stack([(xl - cx) * z / self.f, (yl - cy) * z / self.f, z], -1)

    def project(self, X: np.ndarray) -> np.ndarray:
        cx, cy = self.c
        z = np.where(np.abs(X[..., 2]) < 1e-9, np.nan, X[..., 2])
        return np.stack([X[..., 0] * self.f / z + cx, X[..., 1] * self.f / z + cy], -1)


def make_rectifier(cal: StereoCalibration, width: int, R: np.ndarray | None = None, maps: bool = True) -> Rectifier:
    (K1, K2), size = cal.scaled(width)
    Rm = cal.R if R is None else R
    R1, R2, P1, P2, Q = cv2.fisheye.stereoRectify(K1, cal.D[0], K2, cal.D[1], size, Rm, cal.T.reshape(3, 1),
                                                  flags=cv2.CALIB_ZERO_DISPARITY, newImageSize=size, balance=0.0, fov_scale=1.0)
    mp = ()
    if maps:
        m1 = cv2.fisheye.initUndistortRectifyMap(K1, cal.D[0], R1, P1, size, cv2.CV_16SC2)
        m2 = cv2.fisheye.initUndistortRectifyMap(K2, cal.D[1], R2, P2, size, cv2.CV_16SC2)
        mp = (m1, m2)
    return Rectifier(size, (K1, K2), cal.D, R1, R2, P1, P2, Q, mp)


def load_calibration(files: dict[str, str], params=None) -> tuple[StereoCalibration, list[str]]:
    """The calibration to use for a take, and notes on how it was chosen."""
    notes: list[str] = []
    cal = None
    if files.get("calibration"):
        try:
            cal = parse_calibration(json.loads(Path(files["calibration"]).read_text(encoding="utf-8")), "unit")
            notes.append("per-unit calibration.json beside the take")
        except (OSError, ValueError, KeyError, FormatError) as e:
            notes.append(f"calibration.json beside the take could not be used: {e}")
    tmf = mp4_tmf(files["video_L"]) if files.get("video_L") else {}
    if cal is None and files.get("video_L"):
        try:
            emb = mp4_calibration(files["video_L"])
            if emb is not None:
                cal = parse_calibration(emb, "embedded")
                notes.append("this unit's calibration, stored by the camera in the video file")
        except (ValueError, KeyError, FormatError) as e:
            notes.append(f"calibration in the video file could not be used: {e}")
    if cal is None:
        vts = read_vts(files["vts_L"]) if files.get("vts_L") else None
        hw = hardware_version(tmf, vts)
        cal = reference_calibration(hw)
        if cal is None:
            raise FormatError(f"no calibration for this take (hardware {hw or 'unknown'}): put the unit's calibration.json "
                              "beside it (Panoculon's get_calibration.py reads it from the camera)")
        notes.append(f"reference calibration for {hw} (the model's average, not this unit)")
    if not cal.hardware_version:
        cal.hardware_version = hardware_version(tmf, read_vts(files["vts_L"]) if files.get("vts_L") else None)
        cal.hardware = cal.hardware or {"V5": "Trinet Pro Stereo", "V6": "Trinet Pro Stereo GS"}.get(cal.hardware_version, "")
    if params is not None:
        if params.baseline_mm:
            cal.T = cal.T / max(np.linalg.norm(cal.T), 1e-9) * params.baseline_mm / 1000.0
            notes.append(f"baseline overridden to {params.baseline_mm:g} mm")
        if params.focal_px:
            for K in cal.K:
                K[0, 0] = K[1, 1] = params.focal_px * cal.size[0] / 1920.0
            notes.append(f"focal length overridden to {params.focal_px:g} px")
        if params.exposure_offset_us is not None:
            cal.timeshift_s = params.exposure_offset_us / 1e6
            notes.append(f"camera-IMU time shift overridden to {params.exposure_offset_us:g} us")
    return cal, notes


def match_rows(rl: np.ndarray, rr: np.ndarray, max_disp: int, n: int = 1500) -> tuple[np.ndarray, np.ndarray]:
    """Feature matches between rectified eyes, as (left pts, right pts). Loose filter: the check itself
    measures the vertical offset, so matches are only required to be on nearly the same row."""
    gl = cv2.cvtColor(rl, cv2.COLOR_BGR2GRAY) if rl.ndim == 3 else rl
    gr = cv2.cvtColor(rr, cv2.COLOR_BGR2GRAY) if rr.ndim == 3 else rr
    orb = cv2.ORB_create(n)
    kl, dl = orb.detectAndCompute(gl, None)
    kr, dr = orb.detectAndCompute(gr, None)
    if dl is None or dr is None or len(kl) < 8 or len(kr) < 8:
        return np.zeros((0, 2)), np.zeros((0, 2))
    m = [x for x in cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(dl, dr) if x.distance < 48]
    if len(m) < 12:
        return np.zeros((0, 2)), np.zeros((0, 2))
    pl = np.array([kl[x.queryIdx].pt for x in m]).reshape(-1, 2)
    pr = np.array([kr[x.trainIdx].pt for x in m]).reshape(-1, 2)
    dx, dy = pl[:, 0] - pr[:, 0], pl[:, 1] - pr[:, 1]
    # loose position filter (a badly fitting calibration can leave matches tens of pixels off their row),
    # then epipolar geometry decides which matches are real
    keep = (np.abs(dy) < 0.15 * gl.shape[0]) & (dx > -0.02 * gl.shape[1]) & (dx < max_disp * 1.5)
    pl, pr = pl[keep], pr[keep]
    if len(pl) >= 15:
        _, inl = cv2.findFundamentalMat(pl, pr, cv2.FM_RANSAC, 1.5, 0.99)
        if inl is not None:
            pl, pr = pl[inl.ravel() == 1], pr[inl.ravel() == 1]
    if len(pl):  # ORB positions are whole pixels; refine both ends so the offset is measured below a pixel
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.01)
        pl = cv2.cornerSubPix(gl, pl.astype(np.float32).reshape(-1, 1, 2).copy(), (4, 4), (-1, -1), crit).reshape(-1, 2).astype(float)
        pr = cv2.cornerSubPix(gr, pr.astype(np.float32).reshape(-1, 1, 2).copy(), (4, 4), (-1, -1), crit).reshape(-1, 2).astype(float)
        ok = np.abs((pl[:, 1] - pr[:, 1])) < 0.15 * gl.shape[0]
        pl, pr = pl[ok], pr[ok]
    return pl, pr


def vertical_offset(rect: Rectifier, frames: list[tuple[np.ndarray, np.ndarray]], max_disp: int,
                    full_width: int) -> dict:
    dys, raw_l, raw_r = [], [], []
    for left, right in frames:
        rl, rr = rect.rectify(left, right)
        pl, pr = match_rows(rl, rr, max_disp)
        if len(pl) < 12:
            continue
        dys.append(pl[:, 1] - pr[:, 1])
        # keep the raw positions of the matches, for refining the rotation without re-rectifying images
        (a1, b1), (a2, b2) = rect.maps
        raw_l.append(_inverse_map(a1, pl))
        raw_r.append(_inverse_map(a2, pr))
    if not dys:
        return {"verdict": "INCONCLUSIVE", "median_px": None, "matches": 0, "pairs_used": 0}
    dy = np.concatenate(dys) * full_width / rect.size[0]
    med = float(np.median(np.abs(dy)))
    verdict = "OK" if med <= OK_PX else ("CHECK" if med <= CHECK_PX else "RECALIBRATE")
    if len(dy) < 50:
        verdict = "INCONCLUSIVE"
    return {"verdict": verdict, "median_px": round(med, 3), "mean_signed_px": round(float(np.mean(dy)), 3),
            "matches": int(len(dy)), "pairs_used": len(dys),
            "_raw": (np.concatenate(raw_l), np.concatenate(raw_r))}


def _inverse_map(m16: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """Raw pixel of each rectified point, read from the CV_16SC2 rectification map."""
    h, w = m16.shape[:2]
    xi = np.clip(np.round(pts[:, 0]).astype(int), 0, w - 1)
    yi = np.clip(np.round(pts[:, 1]).astype(int), 0, h - 1)
    return m16[yi, xi].astype(float)


def _rot(axis: str, deg: float) -> np.ndarray:
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def refine_pitch_roll(cal: StereoCalibration, width: int, raw_l: np.ndarray, raw_r: np.ndarray,
                      full_width: int) -> tuple[np.ndarray, dict]:
    """Small pitch/roll correction of the right eye that puts the matches on the same rows."""
    def cost(p: float, r: float) -> float:
        R = _rot("x", p) @ _rot("z", r) @ cal.R
        rect = make_rectifier(cal, width, R, maps=False)
        yl = rect.points(raw_l, 0)[:, 1]
        yr = rect.points(raw_r, 1)[:, 1]
        return float(np.median(np.abs(yl - yr)))

    if len(raw_l) > 2000:   # plenty for a two-number fit, and keeps the search quick
        pick = np.random.default_rng(0).choice(len(raw_l), 2000, replace=False)
        raw_l, raw_r = raw_l[pick], raw_r[pick]
    best = (cost(0.0, 0.0), 0.0, 0.0)
    # wide first: an optical centre ~50 px off (seen on a real V5 unit vs the reference) acts like ~5 deg of pitch
    for span, step in ((8.0, 0.5), (0.6, 0.1), (0.12, 0.02)):
        c0p, c0r = best[1], best[2]
        for p in np.arange(c0p - span, c0p + span + 1e-9, step):
            for r in np.arange(c0r - span, c0r + span + 1e-9, step):
                c = cost(float(p), float(r))
                if c < best[0]:
                    best = (c, float(p), float(r))
    R = _rot("x", best[1]) @ _rot("z", best[2]) @ cal.R
    return R, {"pitch_deg": round(best[1], 3), "roll_deg": round(best[2], 3),
               "median_px_after": round(best[0] * full_width / width, 3)}


def sample_pairs(files: dict[str, str], sync, lo: int, hi: int, n: int, width: int, span_s: float = 60.0) -> list[tuple[np.ndarray, np.ndarray]]:
    """`n` frame pairs spread over the first `span_s` seconds of pairs [lo, hi), read in one forward pass."""
    from .frames import iter_pairs
    hi = min(hi, lo + int(span_s * sync.fps))
    if hi <= lo:
        return []
    every = max(1, (hi - lo) // max(1, n))
    return [(l, r) for _, l, r, a in iter_pairs(files, sync.iL, sync.iR, lo, hi, width, every) if a and l is not None and r is not None][:n]


def run_calib(files: dict[str, str], out: Path, params, sync, progress=None, n_pairs: int = 30) -> dict:
    cal, notes = load_calibration(files, params)
    full_w = cal.size[0]
    width = full_w   # measured at full resolution: Panoculon's pixel thresholds are full-resolution pixels
    rect = make_rectifier(cal, width)
    lo = np.searchsorted(sync.t, params.start_s)
    hi = len(sync.t) if params.max_seconds <= 0 else np.searchsorted(sync.t, params.start_s + params.max_seconds)
    if progress:
        progress("Reading frame pairs for the check", 0, 3)
    frames = sample_pairs(files, sync, int(lo), int(hi), n_pairs, width)
    if progress:
        progress("Measuring how well the eyes line up", 1, 3)
    check = vertical_offset(rect, frames, params.num_disparities * full_w // params.depth_width, full_w)
    raw = check.pop("_raw", None)
    result = {"source": cal.source, "hardware": cal.hardware, "hardware_version": cal.hardware_version, "notes": notes,
              "baseline_mm": round(cal.baseline_m * 1000, 2), "focal_px": round(float(cal.K[0][0, 0]), 2),
              "timeshift_us": round(cal.timeshift_s * 1e6, 1), "before": check, "refined": None, "verdict": check["verdict"]}
    if check["verdict"] in ("CHECK", "RECALIBRATE") and raw is not None:
        if progress:
            progress("Refining pitch and roll from the matches", 2, 3)
        R0 = cal.R.copy()
        R, ref = refine_pitch_roll(cal, width, raw[0], raw[1], full_w)
        cal.R = R
        after = vertical_offset(make_rectifier(cal, width), frames, params.num_disparities * full_w // params.depth_width, full_w)
        after.pop("_raw", None)
        ref["after"] = after
        if after["median_px"] is not None and check["median_px"] is not None and after["median_px"] <= 0.85 * check["median_px"]:
            result["refined"] = ref
            result["verdict"] = after["verdict"]
            notes.append(f"right-eye rotation refined by pitch {ref['pitch_deg']:+.2f} deg, roll {ref['roll_deg']:+.2f} deg")
        else:
            cal.R = R0   # refining did not clearly help: keep the calibration as it was
            notes.append(f"refining pitch/roll did not help ({after['median_px']} px after): calibration kept as is")
    data = cal.to_json()
    if result["refined"]:
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = cal.R, cal.T
        data["T_cam1_cam0"] = T.tolist()
    data["robophi"].update({"check": result})
    out.mkdir(parents=True, exist_ok=True)
    (out / "calibration_used.json").write_text(json.dumps(data, indent=1), encoding="utf-8")
    if progress:
        progress("Calibration checked", 3, 3)
    return result


def load_used(out: Path) -> StereoCalibration:
    data = json.loads((out / "calibration_used.json").read_text(encoding="utf-8"))
    r = data.get("robophi", {})
    cal = parse_calibration(data, r.get("source", "unit"))
    cal.timeshift_s = float(r.get("timeshift_s", cal.timeshift_s))
    return cal
