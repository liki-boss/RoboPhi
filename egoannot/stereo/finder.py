"""Finding hands in both eyes, with the second eye used to find what the first pass missed.

One pass of the hand tracker per eye (the two eyes run at the same time). The tracker's threshold is lower
than the single-camera pipeline's (hand_min_conf), because here a weak detection has to survive a test a
false hand rarely passes: the other eye must see the same hand on the same rows at a plausible distance
(and, for one-eye hands, the bone check after the pass). Then two recoveries, both only kept if the eyes agree:

  cross-eye   one eye found a hand, the other did not: the other eye is searched again in a crop around where
              that hand has to be (same rows, shifted by the disparity its distance allows). A crop makes the
              hand several times larger for the detector, which is what it misses most (glare, the frame edge).
  temporal    neither eye found a hand that both saw within the last second: both eyes are searched in a crop
              around where it was; it is kept only if the two crops agree in 3D.
"""
from __future__ import annotations

from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from ..hands import MediaPipeBackend
from .calib import Rectifier
from .hands3d import MONO, PALM, STEREO, _rect_pts, frame_result


class HandFinder:
    def __init__(self, hands_cfg, params, rect: Rectifier, pool: ThreadPoolExecutor | None = None) -> None:
        cfg = hands_cfg.model_copy(update={"min_confidence": float(params.hand_min_conf)})
        self.cfg, self.p, self.rect = cfg, params, rect
        self.bl, self.br = MediaPipeBackend(cfg), MediaPipeBackend(cfg)
        self.pool = pool
        self._own_pool = pool is None
        if self._own_pool:
            self.pool = ThreadPoolExecutor(1)
        self.crop = None
        if params.recover_hands and cfg.model_path:
            import mediapipe as mp
            v = mp.tasks.vision
            self._mp = mp
            self.crop = v.HandLandmarker.create_from_options(v.HandLandmarkerOptions(
                base_options=mp.tasks.BaseOptions(model_asset_path=cfg.model_path), running_mode=v.RunningMode.IMAGE,
                num_hands=2, min_hand_detection_confidence=cfg.min_confidence, min_hand_presence_confidence=cfg.min_confidence))
        self.last: dict[str, tuple[float, np.ndarray | None, np.ndarray | None]] = {}
        self.stats: Counter = Counter()

    # ------------------------------------------------------------ passes
    def detect(self, t: float, left: np.ndarray, right: np.ndarray) -> tuple[list[dict], list[dict]]:
        """Both eyes' tracker pass, at the same time."""
        fl = self.pool.submit(self.bl.process, t, left)
        dr = self.br.process(t, right)
        return fl.result(), dr

    def resolve(self, t: float, left: np.ndarray, right: np.ndarray, dl: list[dict], dr: list[dict],
                depth: np.ndarray | None, drect: Rectifier | None) -> dict[str, dict]:
        """Match the eyes, recover what one or both missed, and return frame_result's per-side dict."""
        res = frame_result(self.rect, dl, dr, self.p, depth, drect)
        if self.crop is not None:
            dl, dr, changed = self._recover(t, left, right, dl, dr, res)
            if changed:
                res = frame_result(self.rect, dl, dr, self.p, depth, drect)
        for s, it in res.items():
            if it.get("mode") == STEREO:
                self.last[s] = (t, it.get("kpL"), it.get("kpR"))
        return res

    def frame(self, t: float, left: np.ndarray, right: np.ndarray, depth: np.ndarray | None,
              drect: Rectifier | None) -> dict[str, dict]:
        dl, dr = self.detect(t, left, right)
        return self.resolve(t, left, right, dl, dr, depth, drect)

    def close(self) -> None:
        self.bl.close()
        self.br.close()
        if self.crop is not None:
            self.crop.close()
        if self._own_pool:
            self.pool.shutdown()

    # ------------------------------------------------------------ recovery
    def _recover(self, t, left, right, dl, dr, res) -> tuple[list[dict], list[dict], bool]:
        dl, dr, changed = list(dl), list(dr), False
        imgs = (left, right)
        for s, it in res.items():
            if it.get("mode") == STEREO:
                continue
            has_l, has_r = "kpL" in it, "kpR" in it
            if has_l == has_r:
                continue
            eye = 0 if has_l else 1
            det = next((d for d in (dl if eye == 0 else dr) if d["side"] == s), None)
            if det is None:
                continue
            z = float(np.nanmedian(it["X"][PALM, 2])) if it.get("mode") == MONO else None
            self.stats["cross_eye_tried"] += 1
            g = self._cross_eye(imgs[1 - eye], det, eye, z)
            if g is not None:
                self.stats["cross_eye_found"] += 1
                if eye == 0:
                    dr = [x for x in dr if x["side"] != s] + [g]
                else:
                    dl = [x for x in dl if x["side"] != s] + [g]
                changed = True
        for s in ("left", "right"):
            if s in res or s not in self.last or t - self.last[s][0] > 1.0:
                continue
            _, kl, kr = self.last[s]
            if kl is None or kr is None:
                continue
            self.stats["temporal_tried"] += 1
            gl, gr = self._around(left, kl, s), self._around(right, kr, s)
            if gl is None or gr is None:
                continue
            m = frame_result(self.rect, [gl], [gr], self.p, None, None)
            if m.get(s, {}).get("mode") == STEREO:
                self.stats["temporal_found"] += 1
                dl = [x for x in dl if x["side"] != s] + [gl]
                dr = [x for x in dr if x["side"] != s] + [gr]
                changed = True
        return dl, dr, changed

    def _detect_crop(self, img: np.ndarray, box: tuple[float, float, float, float]) -> list[dict]:
        W, H = self.rect.size
        cx, cy, size = box[0], box[1], box[2]
        x0, y0 = int(max(0, cx - size / 2)), int(max(0, cy - size / 2))
        x1, y1 = int(min(W, cx + size / 2)), int(min(H, cy + size / 2))
        if x1 - x0 < 48 or y1 - y0 < 48:
            return []
        crop = np.ascontiguousarray(img[y0:y1, x0:x1, ::-1])
        r = self.crop.detect(self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=crop))
        out = []
        for lm, hd, wl in zip(r.hand_landmarks, r.handedness, r.hand_world_landmarks or [None] * len(r.hand_landmarks)):
            out.append({"conf": float(hd[0].score),
                        "kp": np.array([[(q.x * (x1 - x0) + x0) / W, (q.y * (y1 - y0) + y0) / H] for q in lm]),
                        "kp3d": np.array([[q.x, q.y, q.z] for q in wl]) if wl else None})
        return out

    def _cross_eye(self, img: np.ndarray, det: dict, eye: int, z: float | None) -> dict | None:
        """Search the other eye for a hand one eye found, where stereo says it must be."""
        rect, p = self.rect, self.p
        fb = rect.f * rect.baseline_m
        pa = _rect_pts(rect, det["kp"], eye)
        other = 1 - eye
        sign = -1.0 if eye == 0 else 1.0      # the right eye sees a point further left
        ds = [fb / z * 0.8, fb / z * 1.25] if z is not None and np.isfinite(z) and z > 0 else [fb / p.max_depth_m, fb / p.min_depth_m * 0.5]
        pts = np.concatenate([pa + np.array([sign * d, 0.0]) for d in ds])
        raw = rect.raw_points(pts, other)
        if not np.isfinite(raw).all():
            return None
        (x0, y0), (x1, y1) = raw.min(0), raw.max(0)
        best = None
        for c in self._detect_crop(img, ((x0 + x1) / 2, (y0 + y1) / 2, max(160.0, 1.5 * max(x1 - x0, y1 - y0)))):
            pb = _rect_pts(rect, c["kp"], other)
            row = float(np.median(np.abs(pa[:, 1] - pb[:, 1])))
            disp = float(np.median((pa[:, 0] - pb[:, 0]) * (1 if eye == 0 else -1)))
            if row > p.max_row_err_px or disp <= 0.5 or not (p.min_depth_m <= fb / disp <= p.max_depth_m):
                continue
            if best is None or row < best[0]:
                best = (row, {**c, "side": det["side"], "recovered": "cross_eye"})
        return best[1] if best else None

    def _around(self, img: np.ndarray, kp: np.ndarray, side: str) -> dict | None:
        """The detection nearest to where a hand last was, in a crop around that place."""
        W, H = self.rect.size
        raw = kp * np.array([W, H])
        (x0, y0), (x1, y1) = np.nanmin(raw, 0), np.nanmax(raw, 0)
        best = None
        for c in self._detect_crop(img, ((x0 + x1) / 2, (y0 + y1) / 2, max(160.0, 2.0 * max(x1 - x0, y1 - y0)))):
            d = float(np.linalg.norm(np.nanmean(c["kp"], 0) - np.nanmean(kp, 0)))
            if best is None or d < best[0]:
                best = (d, {**c, "side": side, "recovered": "temporal"})
        return best[1] if best else None
