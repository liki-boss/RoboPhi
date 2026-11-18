"""Visual SLAM: where the head-mounted camera went, and a sparse 3D map of what it saw.

Monocular, keyframe-based, CPU only, written on OpenCV and NumPy (no GPL or non-commercial code):
  * corners are tracked frame to frame with optical flow; the wearer's hands and forearms, which
    move independently of the scene, are masked out using the hand tracks the pipeline already has
  * the first two views with enough parallax start a map (essential matrix + triangulation)
  * every later frame is located against the map (PnP with RANSAC)
  * keyframes add new map points and run a local bundle adjustment over the last few keyframes
  * when tracking is lost (dark footage, the camera whipping round), a new map segment starts

A single camera cannot see scale, so each segment's map is in its own units. Where the hands are
tracked, MediaPipe's metric hand size gives a rough metric scale: the hand's distance from the
camera (from its size in pixels) is compared with the depth of the map points around it. That
estimate is reported with its spread and flagged as an estimate.
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from .config import SlamConfig
from .progress import Progress, report
from .schema import SIDES, ClipMeta, HandTracks
from .video import iter_frames

LOST, TRACKED, KEYFRAME = 0, 1, 2
PALM_BONES = [(0, 5), (0, 9), (0, 13), (0, 17), (5, 17)]


# ---------------------------------------------------------------- camera

def load_intrinsics(meta: ClipMeta, width: int, cfg: SlamConfig) -> tuple[np.ndarray, str]:
    """Camera matrix for frames resized to `width`. Read from a JSON file if there is one
    ("auto" looks for camera_intrinsics.json beside the video), otherwise guessed."""
    path = cfg.intrinsics_path
    cand = Path(meta.path).parent / "camera_intrinsics.json" if path in ("", "auto") else Path(path)
    if cand.exists():
        d = json.loads(cand.read_text(encoding="utf-8"))
        fl, pp = d.get("focal_length", {}), d.get("principal_point", {})
        fx = fl.get("fx", d.get("fx"))
        fy = fl.get("fy", d.get("fy", fx))
        cx, cy = pp.get("cx", d.get("cx")), pp.get("cy", d.get("cy"))
        w0 = d.get("image_width", d.get("width", meta.width))
        if None not in (fx, fy, cx, cy):
            s = width / float(w0)
            return np.array([[fx * s, 0, cx * s], [0, fy * s, cy * s], [0, 0, 1.0]]), f"read from {cand.name}"
    h = width * meta.height / meta.width
    f = cfg.focal_guess * width
    return np.array([[f, 0, width / 2], [0, f, h / 2], [0, 0, 1.0]]), "guessed"


def project(K: np.ndarray, R: np.ndarray, t: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """World points (N,3) -> pixels (N,2) and depth (N,) for a world-to-camera pose."""
    Pc = X @ R.T + t
    z = Pc[:, 2]
    uv = (Pc[:, :2] / np.where(np.abs(z) < 1e-9, 1e-9, z)[:, None]) * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
    return uv, z


def _skew(v: np.ndarray) -> np.ndarray:
    """(N,3) -> (N,3,3) cross-product matrices."""
    z = np.zeros(len(v))
    return np.stack([np.stack([z, -v[:, 2], v[:, 1]], 1), np.stack([v[:, 2], z, -v[:, 0]], 1),
                     np.stack([-v[:, 1], v[:, 0], z], 1)], 1)


# ---------------------------------------------------------------- bundle adjustment

def bundle_adjust(K: np.ndarray, Rs: np.ndarray, ts: np.ndarray, X: np.ndarray, cam: np.ndarray, pt: np.ndarray,
                  uv: np.ndarray, fixed: np.ndarray, iters: int = 10, huber_px: float = 2.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Levenberg-Marquardt over camera poses (world-to-camera) and points, with a Huber loss.

    Every observation involves one camera and one point, so the camera block of the normal
    equations is block diagonal and the points can be eliminated with the Schur complement.
    `fixed` marks cameras held still (they fix the map's position, rotation and scale).
    Returns updated (Rs, ts, X, final RMS reprojection error in pixels).
    """
    Rs, ts, X = Rs.copy(), ts.copy(), X.copy()
    free = np.flatnonzero(~fixed)
    slot = np.full(len(Rs), -1)
    slot[free] = np.arange(len(free))
    F, P = len(free), len(X)
    fx, fy = K[0, 0], K[1, 1]

    def residuals(Rs, ts, X):
        Pc = np.einsum("nij,nj->ni", Rs[cam], X[pt]) + ts[cam]
        z = np.where(np.abs(Pc[:, 2]) < 1e-6, 1e-6, Pc[:, 2])
        proj = np.stack([fx * Pc[:, 0] / z + K[0, 2], fy * Pc[:, 1] / z + K[1, 2]], 1)
        return proj - uv, Pc, z

    def cost(r):
        e = np.linalg.norm(r, axis=1)
        return float(np.sum(np.where(e <= huber_px, 0.5 * e ** 2, huber_px * (e - 0.5 * huber_px))))

    r, Pc, z = residuals(Rs, ts, X)
    c0, lam = cost(r), 1e-3
    for _ in range(iters):
        e = np.linalg.norm(r, axis=1)
        w = np.where(e <= huber_px, 1.0, huber_px / np.maximum(e, 1e-9))
        J1 = np.zeros((len(r), 2, 3))
        J1[:, 0, 0], J1[:, 0, 2] = fx / z, -fx * Pc[:, 0] / z ** 2
        J1[:, 1, 1], J1[:, 1, 2] = fy / z, -fy * Pc[:, 1] / z ** 2
        Jc = np.concatenate([J1 @ -_skew(Pc), J1], axis=2)          # (n,2,6): rotation, translation
        Jp = J1 @ Rs[cam]                                             # (n,2,3)
        wr = w[:, None] * r
        Hpp = np.zeros((P, 3, 3))
        np.add.at(Hpp, pt, np.einsum("n,nki,nkj->nij", w, Jp, Jp))
        gp = np.zeros((P, 3))
        np.add.at(gp, pt, np.einsum("nki,nk->ni", Jp, wr))
        m = slot[cam] >= 0
        Hcc = np.zeros((F, 6, 6))
        gc = np.zeros((F, 6))
        Hcp = np.zeros((F, P, 6, 3))
        if F:
            np.add.at(Hcc, slot[cam[m]], np.einsum("n,nki,nkj->nij", w[m], Jc[m], Jc[m]))
            np.add.at(gc, slot[cam[m]], np.einsum("nki,nk->ni", Jc[m], wr[m]))
            np.add.at(Hcp, (slot[cam[m]], pt[m]), np.einsum("n,nki,nkj->nij", w[m], Jc[m], Jp[m]))
        while True:
            Hpp_d = Hpp + lam * (np.einsum("pii->pi", Hpp)[:, :, None] * np.eye(3) + 1e-9 * np.eye(3))
            Hpp_inv = np.linalg.inv(Hpp_d)
            if F:
                Hcc_d = Hcc + lam * (np.einsum("fii->fi", Hcc)[:, :, None] * np.eye(6) + 1e-9 * np.eye(6))
                T = np.einsum("fpij,pjk->fpik", Hcp, Hpp_inv)                 # Hcp Hpp^-1
                S = -np.einsum("fpik,gpjk->fgij", T, Hcp)                     # - Hcp Hpp^-1 Hpc
                S[np.arange(F), np.arange(F)] += Hcc_d
                rhs = -gc + np.einsum("fpij,pj->fi", T, gp)
                dc = np.linalg.solve(S.transpose(0, 2, 1, 3).reshape(6 * F, 6 * F), rhs.reshape(-1)).reshape(F, 6)
                dp = np.einsum("pij,pj->pi", Hpp_inv, -gp - np.einsum("fpij,fi->pj", Hcp, dc))
            else:
                dc = np.zeros((0, 6))
                dp = np.einsum("pij,pj->pi", Hpp_inv, -gp)
            Rn, tn = Rs.copy(), ts.copy()
            for k, f in enumerate(free):
                dR = cv2.Rodrigues(dc[k, :3])[0]
                Rn[f], tn[f] = dR @ Rs[f], dR @ ts[f] + dc[k, 3:]
            Xn = X + dp
            rn, Pcn, zn = residuals(Rn, tn, Xn)
            cn = cost(rn)
            if cn < c0:
                Rs, ts, X, r, Pc, z = Rn, tn, Xn, rn, Pcn, zn
                improvement, c0, lam = (c0 - cn) / max(c0, 1e-12), cn, max(lam / 10, 1e-7)
                break
            lam *= 10
            if lam > 1e6:
                improvement = 0.0
                break
        if improvement < 1e-6:
            break
    return Rs, ts, X, float(np.sqrt(np.mean(np.sum(r ** 2, 1)))) if len(r) else 0.0


# ---------------------------------------------------------------- hands

def hand_mask(shape: tuple[int, int], hands: list[np.ndarray], margin: float) -> np.ndarray:
    """255 where scene features may be tracked, 0 over the wearer's hands and forearms."""
    h, w = shape
    m = np.full((h, w), 255, np.uint8)
    for kp in hands:
        p = kp * [w, h]
        c = p.mean(axis=0)
        hull = cv2.convexHull((c + (p - c) * margin).astype(np.float32)).astype(np.int32)
        cv2.fillConvexPoly(m, hull, 0)
        # the forearm continues from the wrist, away from the knuckles
        size = float(np.linalg.norm(p[9] - p[0]))
        if size > 1:
            d = (p[0] - p[9]) / size
            end = p[0] + d * size * 4
            cv2.line(m, tuple(np.rint(p[0]).astype(int)), tuple(np.rint(end).astype(int)), 0,
                     max(2, int(np.linalg.norm(p[5] - p[17]) * 1.4)))
    return m


def hand_distance(kp: np.ndarray, kp3d: np.ndarray, K: np.ndarray, width: int, height: int) -> float:
    """Distance (metres) from the camera to a hand, from MediaPipe's metric hand size and the
    hand's size in pixels. The least foreshortened palm bone gives the closest, most reliable value."""
    px = kp * [width, height]
    best = np.inf
    for a, b in PALM_BONES:
        L_m, L_px = float(np.linalg.norm(kp3d[a] - kp3d[b])), float(np.linalg.norm(px[a] - px[b]))
        if L_m > 0.01 and L_px > 3:
            best = min(best, K[0, 0] * L_m / L_px)
    return best


# ---------------------------------------------------------------- the tracker

class _Slam:
    def __init__(self, K: np.ndarray, size: tuple[int, int], cfg: SlamConfig):
        self.K, self.cfg = K, cfg
        self.w, self.h = size
        self.rows_t: list[float] = []
        self.rows_frame: list[int] = []
        self.R: list = []          # per row: world-to-camera rotation or None
        self.t: list = []
        self.status: list[int] = []
        self.seg_of_row: list[int] = []
        self.row_obs: list[tuple[np.ndarray, np.ndarray]] = []   # per row: (track ids, pixels)
        self.tracks: dict[int, dict] = {}
        self.next_id = 0
        self.ids = np.zeros(0, int)
        self.pts = np.zeros((0, 2), np.float32)
        self.X: list[np.ndarray] = []
        self.col: list[np.ndarray] = []
        self.alive: list[bool] = []
        self.pseg: list[int] = []
        self.kfs: list[dict] = []
        self.seg, self.state, self.ref, self.lost_run = 0, "init", None, 0
        self.seg_tracks: dict[int, list[int]] = {}
        self.prev = None

    # ---- features
    def _track(self, gray: np.ndarray, mask: np.ndarray) -> None:
        if self.prev is not None and len(self.ids):
            p0 = self.pts.reshape(-1, 1, 2)
            lk = dict(winSize=(21, 21), maxLevel=3, criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01))
            p1, st, _ = cv2.calcOpticalFlowPyrLK(self.prev, gray, p0, None, **lk)
            p0b, st2, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev, p1, None, **lk)
            fb = np.linalg.norm((p0 - p0b).reshape(-1, 2), axis=1)
            p1 = p1.reshape(-1, 2)
            ok = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < 1.0)
            ok &= (p1[:, 0] >= 2) & (p1[:, 0] < self.w - 2) & (p1[:, 1] >= 2) & (p1[:, 1] < self.h - 2)
            xi, yi = np.clip(p1[:, 0].astype(int), 0, self.w - 1), np.clip(p1[:, 1].astype(int), 0, self.h - 1)
            ok &= mask[yi, xi] > 0  # a corner that slid onto a hand is no longer a scene point
            self.ids, self.pts = self.ids[ok], p1[ok].astype(np.float32)
        else:
            self.ids, self.pts = np.zeros(0, int), np.zeros((0, 2), np.float32)
        if len(self.ids) < self.cfg.min_features:
            free = mask.copy()
            for x, y in self.pts:
                cv2.circle(free, (int(x), int(y)), 9, 0, -1)
            new = cv2.goodFeaturesToTrack(gray, maxCorners=self.cfg.max_features - len(self.ids),
                                          qualityLevel=0.01, minDistance=9, mask=free, blockSize=7)
            if new is not None:
                new = new.reshape(-1, 2).astype(np.float32)
                nid = np.arange(self.next_id, self.next_id + len(new))
                self.next_id += len(new)
                for i in nid:
                    self.tracks[int(i)] = {"kf": {}, "pt": -1}
                self.ids, self.pts = np.concatenate([self.ids, nid]), np.vstack([self.pts, new])
        self.prev = gray

    # ---- geometry helpers
    def _center(self, R, t):
        return -R.T @ t

    def _ray(self, R, uv):
        d = np.linalg.inv(self.K) @ np.array([uv[0], uv[1], 1.0])
        d = R.T @ d
        return d / np.linalg.norm(d)

    def _triangulate(self, R1, t1, uv1, R2, t2, uv2):
        P1 = self.K @ np.hstack([R1, t1[:, None]])
        P2 = self.K @ np.hstack([R2, t2[:, None]])
        Xh = cv2.triangulatePoints(P1, P2, uv1.T.astype(np.float64), uv2.T.astype(np.float64))
        X = (Xh[:3] / np.where(np.abs(Xh[3]) < 1e-12, 1e-12, Xh[3])).T
        u1, z1 = project(self.K, R1, t1, X)
        u2, z2 = project(self.K, R2, t2, X)
        err = np.maximum(np.linalg.norm(u1 - uv1, axis=1), np.linalg.norm(u2 - uv2, axis=1))
        return X, (z1 > 0) & (z2 > 0) & (err < self.cfg.max_reproj_px)

    def _add_point(self, X, color, track_id):
        self.X.append(X)
        self.col.append(color)
        self.alive.append(True)
        self.pseg.append(self.seg)
        self.tracks[track_id]["pt"] = len(self.X) - 1
        self.seg_tracks.setdefault(self.seg, []).append(track_id)

    # ---- map start
    def _try_init(self, row: int, frame: np.ndarray) -> bool:
        cfg = self.cfg
        if self.ref is None or len(self.ids) < cfg.min_init_points:
            self.ref = (row, dict(zip(self.ids.tolist(), self.pts)))
            return False
        ref_row, ref_obs = self.ref
        keep = [k for k, i in enumerate(self.ids) if int(i) in ref_obs]
        if len(keep) < cfg.min_init_points or row - ref_row > cfg.max_init_frames:
            self.ref = (row, dict(zip(self.ids.tolist(), self.pts)))
            return False
        ids = self.ids[keep]
        p2 = self.pts[keep].astype(np.float64)
        p1 = np.array([ref_obs[int(i)] for i in ids], np.float64)
        if np.median(np.linalg.norm(p2 - p1, axis=1)) < cfg.init_parallax_px:
            return False
        E, m = cv2.findEssentialMat(p1, p2, self.K, method=cv2.RANSAC, prob=0.999, threshold=1.0)
        if E is None or E.shape[0] < 3:
            return False
        _, R, t, m2 = cv2.recoverPose(E[:3], p1, p2, self.K, mask=m)
        inl = m2.ravel() > 0
        t = t.ravel()
        I, z0 = np.eye(3), np.zeros(3)
        X, good = self._triangulate(I, z0, p1, R, t, p2)
        c2 = self._center(R, t)
        ang = np.degrees(np.arccos(np.clip(np.sum(
            (X / np.linalg.norm(X, axis=1, keepdims=True)) * ((X - c2) / np.linalg.norm(X - c2, axis=1, keepdims=True)), 1), -1, 1)))
        good &= inl & (ang > cfg.min_angle_deg)
        if good.sum() < cfg.min_init_points or good.sum() < 0.5 * inl.sum():
            return False
        if cfg.min_init_angle_deg and np.median(ang[inl]) < cfg.min_init_angle_deg:
            return False  # the views differ mostly by turning, which cannot place points reliably
        s = float(np.median(X[good, 2]))  # median depth becomes one map unit
        t, X = t / s, X / s
        kf0 = self._new_kf(ref_row, I, z0)
        kf1 = self._new_kf(row, R, t)
        for k, i in enumerate(ids):
            tr = self.tracks[int(i)]
            tr["kf"][kf0], tr["kf"][kf1] = tuple(p1[k]), tuple(p2[k])
            if good[k]:
                x, y = np.clip(p2[k].astype(int), 0, [self.w - 1, self.h - 1])
                self._add_point(X[k], frame[y, x][::-1].copy(), int(i))
        for r_, (R_, t_) in ((ref_row, (I, z0)), (row, (R, t))):
            self.R[r_], self.t[r_], self.status[r_], self.seg_of_row[r_] = R_, t_, KEYFRAME, self.seg
        for r_ in range(ref_row + 1, row):  # the frames in between can now be located too
            self._locate(r_, *self.row_obs[r_], guess=None, mark=True)
        self._bundle()
        return True

    def _new_kf(self, row, R, t):
        self.kfs.append({"row": row, "R": R, "t": t, "seg": self.seg})
        return len(self.kfs) - 1

    # ---- tracking
    def _locate(self, row, ids, pts, guess, mark=False):
        obj, img, which = [], [], []
        for k, i in enumerate(ids):
            p = self.tracks[int(i)]["pt"]
            if p >= 0 and self.alive[p] and self.pseg[p] == self.seg:
                obj.append(self.X[p])
                img.append(pts[k])
                which.append(int(i))
        if len(obj) < self.cfg.min_tracked:
            return None
        obj, img = np.array(obj, np.float64), np.array(img, np.float64)
        if guess is not None:
            rvec, tvec = cv2.Rodrigues(guess[0])[0], guess[1].reshape(3, 1).copy()
            ok, rvec, tvec, inl = cv2.solvePnPRansac(obj, img, self.K, None, rvec, tvec, useExtrinsicGuess=True,
                                                     iterationsCount=100, reprojectionError=2.0, confidence=0.99)
        else:
            ok, rvec, tvec, inl = cv2.solvePnPRansac(obj, img, self.K, None, iterationsCount=100,
                                                     reprojectionError=2.0, confidence=0.99)
        if not ok or inl is None or len(inl) < self.cfg.min_tracked:
            return None
        inl = inl.ravel()
        rvec, tvec = cv2.solvePnPRefineLM(obj[inl], img[inl], self.K, None, rvec, tvec)
        R, t = cv2.Rodrigues(rvec)[0], tvec.ravel()
        if mark:
            self.R[row], self.t[row], self.status[row], self.seg_of_row[row] = R, t, TRACKED, self.seg
        outl = np.setdiff1d(np.arange(len(which)), inl)
        return R, t, [which[k] for k in outl], len(inl)

    def _predict(self, row):
        prev = [r for r in range(row - 1, max(-1, row - 4), -1) if self.status[r] != LOST and self.seg_of_row[r] == self.seg]
        if not prev:
            return None
        R1, t1 = self.R[prev[0]], self.t[prev[0]]
        if len(prev) > 1:  # constant velocity: repeat the last frame-to-frame motion
            R0, t0 = self.R[prev[1]], self.t[prev[1]]
            dR = R1 @ R0.T
            dt = t1 - dR @ t0
            return dR @ R1, dR @ t1 + dt
        return R1, t1

    def _step(self, row: int, frame: np.ndarray) -> None:
        cfg = self.cfg
        guess = self._predict(row)
        got = self._locate(row, self.ids, self.pts, guess, mark=True)
        if got is None:
            self.lost_run += 1
            if self.lost_run >= cfg.max_lost_frames:  # start a new map
                self.seg += 1
                self.state, self.ref, self.lost_run = "init", None, 0
                for i in self.ids:
                    self.tracks[int(i)]["pt"] = -1
            return
        self.lost_run = 0
        R, t, outliers, n_in = got
        for i in outliers:
            self.tracks[i]["pt"] = -1
        last = self.kfs[-1]
        since = row - last["row"]
        moved = [np.linalg.norm(self.pts[k] - np.array(self.tracks[int(i)]["kf"][len(self.kfs) - 1]))
                 for k, i in enumerate(self.ids) if len(self.kfs) - 1 in self.tracks[int(i)]["kf"]]
        parallax = float(np.median(moved)) if moved else 0.0
        if since >= cfg.kf_max_frames or n_in < cfg.kf_track_ratio * last.get("n", n_in) or parallax > cfg.kf_parallax_px:
            self._keyframe(row, R, t, frame, n_in)

    def _keyframe(self, row, R, t, frame, n_in):
        k = self._new_kf(row, R, t)
        self.kfs[k]["n"] = n_in
        self.status[row] = KEYFRAME
        C = self._center(R, t)
        for idx, i in enumerate(self.ids):
            tr = self.tracks[int(i)]
            uv = self.pts[idx].astype(np.float64)
            tr["kf"][k] = tuple(uv)
            if tr["pt"] >= 0:
                continue
            best, best_ang = None, self.cfg.min_angle_deg
            r2 = self._ray(R, uv)
            for j, uv1 in tr["kf"].items():
                if j == k or self.kfs[j]["seg"] != self.seg:
                    continue
                ang = np.degrees(np.arccos(np.clip(r2 @ self._ray(self.kfs[j]["R"], np.array(uv1)), -1, 1)))
                if ang > best_ang:
                    best, best_ang = j, ang
            if best is None:
                continue
            kb = self.kfs[best]
            X, ok = self._triangulate(kb["R"], kb["t"], np.array([tr["kf"][best]]), R, t, uv[None])
            if ok[0] and np.linalg.norm(X[0] - C) < self.cfg.max_point_distance:
                x, y = np.clip(uv.astype(int), 0, [self.w - 1, self.h - 1])
                self._add_point(X[0], frame[y, x][::-1].copy(), int(i))
        self._bundle()

    def _bundle(self):
        seg_kfs = [j for j in range(len(self.kfs)) if self.kfs[j]["seg"] == self.seg]
        win = seg_kfs[-self.cfg.ba_window:]
        if len(win) < 3:
            return
        pos = {j: n for n, j in enumerate(win)}
        cam, pt, uv, pts_used = [], [], [], {}
        for i in self.seg_tracks.get(self.seg, []):
            tr = self.tracks[i]
            p = tr["pt"]
            if p < 0 or not self.alive[p]:
                continue
            seen = [(pos[j], o) for j, o in tr["kf"].items() if j in pos]
            if len(seen) < 2:
                continue
            q = pts_used.setdefault(p, len(pts_used))
            for c, o in seen:
                cam.append(c)
                pt.append(q)
                uv.append(o)
        if len(pts_used) < 10:
            return
        order = sorted(pts_used, key=pts_used.get)
        Rs = np.array([self.kfs[j]["R"] for j in win])
        ts = np.array([self.kfs[j]["t"] for j in win])
        X = np.array([self.X[p] for p in order])
        fixed = np.zeros(len(win), bool)
        fixed[:2] = True  # two still cameras fix position, rotation and scale
        Rs, ts, X, _ = bundle_adjust(self.K, Rs, ts, X, np.array(cam), np.array(pt), np.array(uv, float), fixed,
                                     iters=self.cfg.ba_iters)
        for n, j in enumerate(win):
            self.kfs[j]["R"], self.kfs[j]["t"] = Rs[n], ts[n]
            self.R[self.kfs[j]["row"]], self.t[self.kfs[j]["row"]] = Rs[n], ts[n]
        cam, pt, uv = np.array(cam), np.array(pt), np.array(uv, float)
        proj, z = project(self.K, np.eye(3), np.zeros(3), np.einsum("nij,nj->ni", Rs[cam], X[pt]) + ts[cam])
        bad_obs = (np.linalg.norm(proj - uv, axis=1) > self.cfg.cull_px) | (z <= 0)
        bad = set(np.unique(pt[bad_obs]).tolist())
        for q, p in enumerate(order):
            self.X[p] = X[q]
            if q in bad:
                self.alive[p] = False

    # ---- main loop
    def feed(self, t_s: float, frame_idx: int, frame: np.ndarray, mask: np.ndarray) -> None:
        row = len(self.rows_t)
        self.rows_t.append(t_s)
        self.rows_frame.append(frame_idx)
        self.R.append(None)
        self.t.append(None)
        self.status.append(LOST)
        self.seg_of_row.append(-1)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        self._track(gray, mask)
        self.row_obs.append((self.ids.copy(), self.pts.copy()))
        if self.state == "init":
            if self._try_init(row, frame):
                self.state = "track"
        else:
            self._step(row, frame)


# ---------------------------------------------------------------- public entry points

def run_slam(meta: ClipMeta, tracks: HandTracks | None, cfg: SlamConfig, progress: Progress = None) -> dict:
    """Run SLAM over a clip. Returns a dict of arrays and stats (see save_slam for the layout)."""
    width = cfg.width
    K, k_src = load_intrinsics(meta, width, cfg)
    sm = meta.model_copy(update={"analysis_fps": min(cfg.fps, meta.fps)})
    height = max(2, int(round(width * meta.height / meta.width / 2)) * 2)
    s = _Slam(K, (width, height), cfg)
    ht = tracks.t if tracks is not None and len(tracks.t) else None
    expected = max(1, int(meta.n_frames * sm.analysis_fps / meta.fps))
    for t_s, frame in iter_frames(sm, width):
        report(progress, "Mapping the scene (SLAM)", len(s.rows_t), expected)
        hands = []
        if ht is not None:
            i = int(np.argmin(np.abs(ht - t_s)))
            hands = [tracks.kp[sd][i] for sd in SIDES if not np.isnan(tracks.kp[sd][i][0, 0])]
        mask = hand_mask((height, width), hands, cfg.hand_margin)
        s.feed(t_s, int(round(t_s * meta.fps)), frame, mask)

    n = len(s.rows_t)
    pose = np.full((n, 4, 4), np.nan)
    for r in range(n):
        if s.status[r] != LOST and s.R[r] is not None:
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = s.R[r].T, -s.R[r].T @ s.t[r]  # camera-to-world
            pose[r] = T
    alive = np.array(s.alive, bool) if s.alive else np.zeros(0, bool)
    X = np.array(s.X).reshape(-1, 3)[alive] if len(s.X) else np.zeros((0, 3))
    col = np.array(s.col, np.uint8).reshape(-1, 3)[alive] if len(s.col) else np.zeros((0, 3), np.uint8)
    pseg = np.array(s.pseg, int)[alive] if len(s.pseg) else np.zeros(0, int)
    status = np.array(s.status, np.int8)
    seg = np.array(s.seg_of_row, int)

    # reprojection error over every keyframe observation of a surviving point
    errs = []
    for tr in s.tracks.values():
        p = tr["pt"]
        if p < 0 or not s.alive[p]:
            continue
        for j, o in tr["kf"].items():
            kf = s.kfs[j]
            if kf["seg"] == s.pseg[p]:
                uv, z = project(K, kf["R"], kf["t"], s.X[p][None])
                if z[0] > 0:
                    errs.append(float(np.linalg.norm(uv[0] - np.array(o))))

    out = {"t": np.array(s.rows_t), "frame": np.array(s.rows_frame, int), "pose": pose, "status": status, "segment": seg,
           "points": X, "colors": col, "point_segment": pseg, "K": K,
           "keyframe_rows": np.array([k["row"] for k in s.kfs], int)}
    out.update(_hands_in_world(s, tracks, K, width, height, cfg, out))
    segs, counts = np.unique(seg[seg >= 0], return_counts=True)
    out["stats"] = {
        "frames": n, "fps": sm.analysis_fps, "tracked_frac": round(float(np.mean(status != LOST)), 3) if n else 0.0,
        "keyframes": len(s.kfs), "map_points": int(len(X)), "segments": int(len(segs)),
        "largest_segment_frac": round(float(counts.max() / n), 3) if len(counts) else 0.0,
        "reprojection_rmse_px": round(float(np.sqrt(np.mean(np.square(errs)))), 3) if errs else None,
        "reprojection_median_px": round(float(np.median(errs)), 3) if errs else None,
        "reprojection_p90_px": round(float(np.percentile(errs, 90)), 3) if errs else None,
        "intrinsics": k_src, "units": out.pop("units"), "scale": out.pop("scale_stats"),
    }
    scaled = bool(out.pop("_scale", None))
    out["stats"]["notes"] = [
        "metric scale is an estimate from the wearer's hand size; 'scale' gives its spread per segment" if scaled else
        "map units are relative: one unit is the median scene depth when each segment started"]
    return out


def _hands_in_world(s: _Slam, tracks: HandTracks | None, K, width, height, cfg: SlamConfig, out: dict) -> dict:
    """Wrist positions in each segment's map, and a metric scale per segment from the hands."""
    n = len(s.rows_t)
    wrist = {sd: np.full((n, 3), np.nan) for sd in SIDES}
    res = {f"{sd}_wrist_world": wrist[sd] for sd in SIDES}
    scale: dict[int, dict] = {}
    if tracks is None or not len(tracks.t):
        res.update(units="map", scale_stats={}, _scale={})
        return res
    Kinv = np.linalg.inv(K)
    samples: dict[int, list[float]] = {}
    hand_cam: dict[tuple[int, str], np.ndarray] = {}
    Xall = np.array(s.X).reshape(-1, 3)
    alive = np.array(s.alive, bool)
    pseg = np.array(s.pseg, int)
    for r in range(n):
        if s.status[r] == LOST:
            continue
        i = int(np.argmin(np.abs(tracks.t - s.rows_t[r])))
        R, t = s.R[r], s.t[r]
        sel = alive & (pseg == s.seg_of_row[r])
        uv, z = project(K, R, t, Xall[sel]) if sel.any() else (np.zeros((0, 2)), np.zeros(0))
        for sd in SIDES:
            kp = tracks.kp[sd][i]
            k3 = tracks.kp3d[sd][i] if tracks.kp3d.get(sd) is not None else None
            if np.isnan(kp[0, 0]) or k3 is None or np.isnan(k3).any() or tracks.interp[sd][i]:
                continue
            d_m = hand_distance(kp, k3, K, width, height)
            if not np.isfinite(d_m):
                continue
            px = kp * [width, height]
            ray = Kinv @ np.array([px[0, 0], px[0, 1], 1.0])
            hand_cam[(r, sd)] = ray / np.linalg.norm(ray) * d_m          # wrist, camera frame, metres
            if cfg.scale_from_hands and len(z):
                c = px[[0, 5, 9, 13, 17]].mean(axis=0)
                rad = 1.5 * float(np.linalg.norm(px[9] - px[0]))
                near = (np.linalg.norm(uv - c, axis=1) < rad) & (z > 0)
                if near.sum() >= 5:
                    samples.setdefault(s.seg_of_row[r], []).append(float(np.median(z[near])) / d_m)
    for g, v in samples.items():
        v = np.array(v)
        if len(v) >= cfg.min_scale_samples:
            q1, med, q3 = np.percentile(v, [25, 50, 75])
            if (q3 - q1) / med <= cfg.max_scale_spread:  # too inconsistent otherwise: leave the segment in map units
                scale[g] = {"units_per_metre": round(float(med), 4), "metres_per_unit": round(1 / float(med), 4),
                            "spread": round(float((q3 - q1) / med), 3), "samples": int(len(v))}
    for (r, sd), Xc in hand_cam.items():
        g = s.seg_of_row[r]
        if g in scale:  # into this segment's map, in metres
            Xm = Xc * scale[g]["units_per_metre"]
            w_ = s.R[r].T @ (Xm - s.t[r])
            wrist[sd][r] = w_ * scale[g]["metres_per_unit"]
    if scale:  # report positions in metres for segments with a scale; leave the rest in map units
        for r in range(n):
            g = s.seg_of_row[r]
            if s.status[r] != LOST and g in scale:
                out["pose"][r, :3, 3] *= scale[g]["metres_per_unit"]
        ps = out["point_segment"]
        for g, v in scale.items():
            out["points"][ps == g] *= v["metres_per_unit"]
    res.update(units="metres (estimated) where a segment has a scale, map units elsewhere" if scale else "map",
               scale_stats={str(k): v for k, v in scale.items()}, _scale=scale)
    return res


def save_slam(res: dict, clip_dir: Path, meta: ClipMeta) -> dict[str, Path]:
    """Write slam.npz (everything), trajectory.txt (TUM format) and map.ply (coloured points)."""
    clip_dir.mkdir(parents=True, exist_ok=True)
    arrays = {k: v for k, v in res.items() if isinstance(v, np.ndarray)}
    np.savez_compressed(clip_dir / "slam.npz", **arrays, stats=json.dumps(res["stats"]))
    lines = ["# camera trajectory, TUM format: time_s x y z qx qy qz qw (camera to world)",
             f"# clip {meta.clip_id}; units: {res['stats']['units']}; a new '# segment' line starts a separate map"]
    last = None
    for r in range(len(res["t"])):
        if res["status"][r] == LOST:
            continue
        if res["segment"][r] != last:
            last = res["segment"][r]
            lines.append(f"# segment {last}")
        T = res["pose"][r]
        q = _quat(T[:3, :3])
        lines.append(f"{res['t'][r]:.4f} {T[0, 3]:.5f} {T[1, 3]:.5f} {T[2, 3]:.5f} {q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}")
    (clip_dir / "trajectory.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    P, C = res["points"], res["colors"]
    head = ["ply", "format ascii 1.0", f"comment Robo Phi sparse map of {meta.clip_id}; segment in the 'segment' property",
            f"element vertex {len(P)}", "property float x", "property float y", "property float z",
            "property uchar red", "property uchar green", "property uchar blue", "property int segment", "end_header"]
    body = [f"{p[0]:.5f} {p[1]:.5f} {p[2]:.5f} {c[0]} {c[1]} {c[2]} {g}" for p, c, g in zip(P, C, res["point_segment"])]
    (clip_dir / "map.ply").write_text("\n".join(head + body) + "\n", encoding="utf-8")
    return {"npz": clip_dir / "slam.npz", "trajectory": clip_dir / "trajectory.txt", "map": clip_dir / "map.ply"}


def load_slam(clip_dir: Path) -> dict | None:
    p = Path(clip_dir) / "slam.npz"
    if not p.exists():
        return None
    with np.load(p, allow_pickle=False) as z:
        out = {k: z[k] for k in z.files if k != "stats"}
        out["stats"] = json.loads(str(z["stats"]))
    return out


def _quat(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> quaternion (qx, qy, qz, qw)."""
    tr = np.trace(R)
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        return np.array([(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s])
    i = int(np.argmax(np.diag(R)))
    j, k = (i + 1) % 3, (i + 2) % 3
    s = np.sqrt(1.0 + R[i, i] - R[j, j] - R[k, k]) * 2
    q = np.zeros(4)
    q[i], q[j], q[k] = 0.25 * s, (R[j, i] + R[i, j]) / s, (R[k, i] + R[i, k]) / s
    q[3] = (R[k, j] - R[j, k]) / s
    return q


def align_sim3(est: np.ndarray, gt: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Umeyama: scale, rotation, translation that best map est (N,3) onto gt (N,3)."""
    me, mg = est.mean(0), gt.mean(0)
    E, G = est - me, gt - mg
    U, D, Vt = np.linalg.svd(G.T @ E / len(est))
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    s = float(np.trace(np.diag(D) @ S) / (E ** 2).sum(1).mean())
    return s, R, mg - s * R @ me
