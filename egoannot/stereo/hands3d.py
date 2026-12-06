"""Stage 5, 3D Pose: hands found in each eye, matched across the eyes, triangulated to metres.

A hand counts as seen in 3D only if both eyes found it on the same rows (after rectification) at a
plausible distance. That rejects most false hands, which rarely appear consistently in both eyes. The
palm's distance comes from the eyes (median over five palm joints); each finger joint's depth relative to
the palm comes from MediaPipe's metric hand model, because per-joint disparity is too noisy for finger
lengths ("per_point" keeps raw per-joint triangulation). When only one eye sees a hand, its distance comes
from the depth map and the hand is flagged "mono". Afterwards each hand's bone lengths are compared with
the take's own median: real bones do not change length, so a frame where they do is a bad match.
"""
from __future__ import annotations

import numpy as np

from ..schema import SIDES
from .calib import Rectifier

NONE, STEREO, MONO, REJECTED = 0, 1, 2, 3
RECOVERED = {"cross_eye": 1, "temporal": 2}   # how a hand the tracker missed was found (finder.py)
PALM = [0, 5, 9, 13, 17]
TIPS = [4, 8, 12, 16, 20]
BONES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (0, 9), (9, 10), (10, 11), (11, 12),
         (0, 13), (13, 14), (14, 15), (15, 16), (0, 17), (17, 18), (18, 19), (19, 20)]


def _rect_pts(rect: Rectifier, kp_norm: np.ndarray, eye: int) -> np.ndarray:
    w, h = rect.size
    return rect.points(kp_norm * np.array([w, h]), eye)


def match_eyes(rect: Rectifier, left: list[dict], right: list[dict], max_row_err: float,
               zmin: float, zmax: float) -> list[tuple[dict, dict | None, np.ndarray | None, float]]:
    """Pair each left-eye hand with a right-eye hand on the same rows. Returns (left det, right det or None,
    3D points (21,3) or None, median row error). Hands seen only by the right eye come back as (None, det, ...)."""
    cand = []
    pl = [_rect_pts(rect, d["kp"], 0) for d in left]
    pr = [_rect_pts(rect, d["kp"], 1) for d in right]
    for i, a in enumerate(pl):
        for j, b in enumerate(pr):
            row = float(np.median(np.abs(a[:, 1] - b[:, 1])))
            disp = float(np.median(a[:, 0] - b[:, 0]))
            if row > max_row_err or disp <= 0.5:
                continue
            z = rect.f * rect.baseline_m / disp
            if not (zmin <= z <= zmax):
                continue
            cost = row + (0.0 if left[i]["side"] == right[j]["side"] else 2.0)
            cand.append((cost, i, j, row))
    used_l, used_r, out = set(), set(), []
    for cost, i, j, row in sorted(cand):
        if i in used_l or j in used_r:
            continue
        used_l.add(i)
        used_r.add(j)
        a, b = pl[i], pr[j]
        X = rect.triangulate(a[:, 0], (a[:, 1] + b[:, 1]) / 2, b[:, 0])
        bad = (np.abs(a[:, 1] - b[:, 1]) > 1.5 * max_row_err) | ~((X[:, 2] >= zmin * 0.7) & (X[:, 2] <= zmax * 1.3))
        X[bad] = np.nan
        out.append((left[i], right[j], X, row))
    out += [(left[i], None, None, float("nan")) for i in range(len(left)) if i not in used_l]
    out += [(None, right[j], None, float("nan")) for j in range(len(right)) if j not in used_r]
    return out


def relative_depth(*dets: dict | None) -> np.ndarray | None:
    """Each joint's depth relative to the palm (metres, + = farther), from MediaPipe's metric hand model
    (world landmarks), averaged over the eyes that saw the hand. None if no eye gave a model."""
    zs = []
    for d in dets:
        k3 = d.get("kp3d") if d else None
        if k3 is not None and np.isfinite(k3).all():
            zs.append(k3[:, 2] - k3[PALM, 2].mean())
    return np.mean(zs, axis=0) if zs else None


def place(rect: Rectifier, pts: np.ndarray, z_palm: float, rel: np.ndarray | None) -> np.ndarray:
    """Rectified pixel points (one eye's rays) at the palm's distance, each joint offset by its relative depth."""
    z = z_palm + (rel if rel is not None else 0.0)
    cx, cy = rect.c
    return np.stack([(pts[:, 0] - cx) * z / rect.f, (pts[:, 1] - cy) * z / rect.f, np.broadcast_to(z, (21,))], -1).astype(float)


def mono_points(rect: Rectifier, kp_norm: np.ndarray, eye: int, depth: np.ndarray | None,
                depth_rect: Rectifier | None, zmin: float, zmax: float, rel: np.ndarray | None = None) -> np.ndarray | None:
    """3D points for a hand only one eye saw. Left eye: the palm's distance is read from the depth map.
    Right eye: the depth map is in the left eye's view, so the palm is found in it by searching its row for
    the disparity that is consistent with itself (where the left eye would see the same palm)."""
    if depth is None or depth_rect is None:
        return None
    h, w = depth.shape
    p = _rect_pts(depth_rect, kp_norm, eye)
    zs = []
    if eye == 0:
        for u, v in p[PALM]:
            if 0 <= u < w and 0 <= v < h:
                patch = depth[max(0, int(v) - 3):int(v) + 4, max(0, int(u) - 3):int(u) + 4]
                vals = patch[~np.isnan(patch)]
                if len(vals):
                    zs.append(float(np.median(vals)))
    else:
        fb = depth_rect.f * depth_rect.baseline_m
        dmin, dmax = fb / zmax, fb / zmin
        ds = np.arange(max(1.0, dmin), dmax, 0.5)
        for u, v in p[PALM]:
            vi = int(round(v))
            if not (0 <= vi < h):
                continue
            ul = np.round(u + ds).astype(int)
            ok = (ul >= 0) & (ul < w)
            if not ok.any():
                continue
            zrow = depth[vi, ul[ok]]
            disp = np.where(np.isfinite(zrow), fb / np.where(np.isfinite(zrow), zrow, 1.0), np.nan)
            err = np.abs(disp - ds[ok])
            if np.isfinite(err).any() and np.nanmin(err) < 1.5:
                zs.append(float(fb / ds[ok][int(np.nanargmin(err))]))
    if len(zs) < 2:
        return None
    z = float(np.median(zs))
    if not (zmin <= z <= zmax):
        return None
    X = place(rect, _rect_pts(rect, kp_norm, eye), z, rel)
    if eye == 1:
        X[:, 0] += rect.baseline_m   # the right eye's rectified frame sits one baseline to the right of the left's
    return X


def bone_lengths(X: np.ndarray) -> np.ndarray:
    """(..., 21, 3) -> (..., 20) bone lengths in metres."""
    a = np.array([b[0] for b in BONES])
    b = np.array([b[1] for b in BONES])
    return np.linalg.norm(X[..., b, :] - X[..., a, :], axis=-1)


def bone_check(X: np.ndarray, mode: np.ndarray, tolerance: float) -> tuple[np.ndarray, dict]:
    """Reject stereo frames whose bone lengths disagree with the take's median for that hand."""
    L = bone_lengths(X)
    st = mode == STEREO
    stats = {"frames_checked": int(st.sum()), "bone_rejected_frames": 0, "median_bones_mm": None, "hand_length_mm": None}
    if st.sum() < 5:
        return mode, stats
    med = np.nanmedian(L[st], axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        dev = np.nanmedian(np.abs(L / med - 1.0), axis=1)
    reject = st & (dev > tolerance)
    # a one-eye hand's distance comes from the depth map; read off the wrong surface it scales every bone
    # by the same wrong factor, so the same test catches it (and most false one-eye hands)
    mono_reject = (mode == MONO) & ~(dev <= tolerance)
    mode = mode.copy()
    mode[reject | mono_reject] = REJECTED
    stats["mono_checked"] = int((mode == MONO).sum() + mono_reject.sum())
    stats["mono_rejected_frames"] = int(mono_reject.sum())
    ok = mode == STEREO
    # wrist to middle fingertip along the bones (a straight line shrinks whenever the fingers bend)
    hand_len = float(med[8] + med[9] + med[10] + med[11])
    stats.update({"bone_rejected_frames": int(reject.sum()), "median_bones_mm": np.round(med * 1000, 1).tolist(),
                  "hand_length_mm": round(hand_len * 1000, 1) if np.isfinite(hand_len) else None,
                  "bone_spread": round(float(np.nanmedian(dev[ok])), 3) if ok.any() else None})
    return mode, stats


class HandCollector:
    """Accumulates per-frame results of the perception pass into arrays (one row per analysed frame)."""

    def __init__(self) -> None:
        self.t: list[float] = []
        self.k: list[int] = []
        self.rows: dict[str, list] = {f"{f}_{s}": [] for s in SIDES for f in ("kpL", "kpR", "conf", "X", "mode", "row", "gap", "rec")}

    def add(self, t: float, k: int, per_side: dict[str, dict]) -> None:
        self.t.append(t)
        self.k.append(k)
        for s in SIDES:
            d = per_side.get(s, {})
            self.rows[f"kpL_{s}"].append(d.get("kpL", np.full((21, 2), np.nan)))
            self.rows[f"kpR_{s}"].append(d.get("kpR", np.full((21, 2), np.nan)))
            self.rows[f"conf_{s}"].append(d.get("conf", 0.0))
            self.rows[f"X_{s}"].append(d.get("X", np.full((21, 3), np.nan)))
            self.rows[f"mode_{s}"].append(d.get("mode", NONE))
            self.rows[f"row_{s}"].append(d.get("row", np.nan))
            self.rows[f"gap_{s}"].append(d.get("gap", np.nan))
            self.rows[f"rec_{s}"].append(d.get("recovered", 0))

    def arrays(self) -> dict[str, np.ndarray]:
        out = {"t": np.asarray(self.t, float), "k": np.asarray(self.k, np.int64)}
        for key, v in self.rows.items():
            dtype = np.int8 if key.startswith(("mode", "rec")) else np.float32
            out[key] = np.asarray(v, dtype) if v else np.zeros((0,), dtype)
        return out


def frame_result(rect: Rectifier, left: list[dict], right: list[dict], params, depth: np.ndarray | None,
                 depth_rect: Rectifier | None) -> dict[str, dict]:
    """One analysed frame: per side, 2D in each eye (normalised raw-image coords), 3D, mode, row error."""
    res: dict[str, dict] = {}
    for dl, dr, X, row in match_eyes(rect, left, right, params.max_row_err_px, params.min_depth_m, params.max_depth_m):
        side = (dl or dr)["side"]
        if side in res and res[side].get("mode") == STEREO:
            continue
        item: dict = {"conf": float((dl or dr)["conf"])}
        how = (dl or {}).get("recovered") or (dr or {}).get("recovered")
        if how:
            item["recovered"] = RECOVERED[how]
        if dl is not None:
            item["kpL"] = dl["kp"]
        if dr is not None:
            item["kpR"] = dr["kp"]
        rel = relative_depth(dl, dr)
        if X is not None and np.isfinite(X[PALM]).all(1).sum() >= 3:
            if params.hand_depth == "anchored" and rel is not None:
                # per-joint disparity is too noisy for finger lengths (1 px ~ 14 mm at half a metre); the palm's
                # median over five joints is steady, and the fingers' depth relative to it comes from the hand model
                z_palm = float(np.nanmedian(X[PALM, 2]))
                X = place(rect, _rect_pts(rect, dl["kp"], 0), z_palm, rel)
            item.update(X=X, mode=STEREO, row=row)
        else:
            eye, det = (0, dl) if dl is not None else (1, dr)
            Xm = mono_points(rect, det["kp"], eye, depth, depth_rect, params.min_depth_m, params.max_depth_m, rel)
            item.update(X=Xm if Xm is not None else np.full((21, 3), np.nan), mode=MONO if Xm is not None else NONE)
        if item.get("mode", NONE) == NONE and side in res:
            continue
        res[side] = item
    return res
