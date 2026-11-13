"""L2 hand tracking. Backends are swappable; everything downstream only sees HandTracks.

Default backend is MediaPipe Hands: Apache-2.0, runs on CPU, safe to ship commercially.
The stronger research models (WiLoR, HaWoR, HaMeR) all depend on MANO, whose licence is
non-commercial, so they are supported through the `precomputed` backend rather than bundled.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

import numpy as np

from .config import HandsConfig
from .schema import SIDES, ClipMeta, HandTracks


class HandBackend(Protocol):
    name: str

    def process(self, t_s: float, frame_bgr: np.ndarray) -> list[dict]:
        """Return detections: {"side", "conf", "kp" (21,2) normalised, "kp3d" (21,3) | None}."""
        ...

    def close(self) -> None: ...


def resolve_sides(dets: list[dict]) -> list[dict]:
    """Keep at most one detection per side.

    Two detections with the same label is a classifier error; in a head-mounted view the
    wearer's left hand is the one further left in the image, so fall back to that prior.
    """
    dets = sorted(dets, key=lambda d: -d["conf"])[:2]
    if len(dets) == 2 and dets[0]["side"] == dets[1]["side"]:
        a, b = sorted(dets, key=lambda d: float(np.nanmean(d["kp"][:, 0])))
        a["side"], b["side"] = "left", "right"
    return dets


def view_boxes(width: int, height: int, views: str) -> list[tuple[int, int, int, int]]:
    """Pixel boxes (x0, y0, x1, y1) the tracker is run on. Tiles are the two overlapping squares at
    either end of the frame's long side; a nearly square frame has no useful tiles."""
    full = [(0, 0, width, height)]
    long, short = max(width, height), min(width, height)
    if views == "full" or long < 1.2 * short:
        return full
    if width >= height:
        tiles = [(0, 0, short, short), (width - short, 0, width, short)]
    else:
        tiles = [(0, 0, short, short), (0, height - short, short, height)]
    return tiles + full if views == "tiles+full" else tiles


def merge_views(dets: list[dict], aspect: float, merge_dist: float) -> list[dict]:
    """Detections of one hand seen in several views collapse to the most confident one."""
    scale = np.array([aspect, 1.0])
    keep: list[dict] = []
    for d in sorted(dets, key=lambda d: -d["conf"]):
        if all(np.linalg.norm((d["kp"][0] - k["kp"][0]) * scale) > merge_dist for k in keep):
            keep.append(d)
    return keep


class MediaPipeBackend:
    def __init__(self, cfg: HandsConfig) -> None:
        import mediapipe as mp  # optional dependency

        self._mp = mp
        self._cfg = cfg
        self._swap = cfg.swap_handedness
        self._trackers: list = []  # one per view, made on the first frame (each keeps its own tracking state)
        if cfg.model_path:
            self._legacy = None
            self._tasks = self._new_tracker()
            self.name = "mediapipe-hand-landmarker" + ("" if cfg.views == "full" else f"+{cfg.views}")
        else:
            if not hasattr(mp, "solutions"):
                raise RuntimeError(
                    "this MediaPipe build has no bundled hand model; set hands.model_path to a "
                    "hand_landmarker.task file (see README, 'Hand model')")
            self._legacy = mp.solutions.hands.Hands(
                static_image_mode=False, max_num_hands=2, model_complexity=1,
                min_detection_confidence=cfg.min_confidence, min_tracking_confidence=cfg.min_confidence)
            self._tasks = None
            self.name = "mediapipe-hands-legacy"

    def _new_tracker(self):
        vision = self._mp.tasks.vision
        c = self._cfg.min_confidence
        return vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=self._mp.tasks.BaseOptions(model_asset_path=self._cfg.model_path),
            running_mode=vision.RunningMode.VIDEO, num_hands=2, min_hand_detection_confidence=c,
            min_hand_presence_confidence=c, min_tracking_confidence=c))

    def _side(self, label: str) -> str:
        # MediaPipe labels handedness as if the image were a mirrored selfie.
        side = label.lower()
        if self._swap:
            side = "left" if side == "right" else "right"
        return side

    def process(self, t_s: float, frame_bgr: np.ndarray) -> list[dict]:
        rgb = np.ascontiguousarray(frame_bgr[:, :, ::-1])
        dets: list[dict] = []
        if self._legacy is not None:
            res = self._legacy.process(rgb)
            if res.multi_hand_landmarks:
                world = res.multi_hand_world_landmarks or [None] * len(res.multi_hand_landmarks)
                for lm, hd, wl in zip(res.multi_hand_landmarks, res.multi_handedness, world):
                    c = hd.classification[0]
                    dets.append({
                        "side": self._side(c.label), "conf": float(c.score),
                        "kp": np.array([[p.x, p.y] for p in lm.landmark]),
                        "kp3d": np.array([[p.x, p.y, p.z] for p in wl.landmark]) if wl else None,
                    })
        else:
            h, w = rgb.shape[:2]
            boxes = view_boxes(w, h, self._cfg.views)
            while len(self._trackers) < len(boxes):
                self._trackers.append(self._tasks if not self._trackers else self._new_tracker())
            for (x0, y0, x1, y1), tracker in zip(boxes, self._trackers):
                view = rgb if (x1 - x0, y1 - y0) == (w, h) else np.ascontiguousarray(rgb[y0:y1, x0:x1])
                image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=view)
                res = tracker.detect_for_video(image, int(round(t_s * 1000)))
                world = res.hand_world_landmarks or [None] * len(res.hand_landmarks)
                for lm, hd, wl in zip(res.hand_landmarks, res.handedness, world):
                    kp = np.array([[(p.x * (x1 - x0) + x0) / w, (p.y * (y1 - y0) + y0) / h] for p in lm])
                    dets.append({
                        "side": self._side(hd[0].category_name), "conf": float(hd[0].score), "kp": kp,
                        "kp3d": np.array([[p.x, p.y, p.z] for p in wl]) if wl else None,
                    })
            if len(boxes) > 1:
                dets = merge_views(dets, w / h, self._cfg.merge_dist)
        return resolve_sides(dets)

    def close(self) -> None:
        for h in {id(x): x for x in (self._legacy, self._tasks, *self._trackers) if x is not None}.values():
            h.close()


class PrecomputedBackend:
    """Hand keypoints computed elsewhere (a GPU job running WiLoR/HaWoR, or a vendor's labels).

    Accepts a parquet or JSON-lines file with one row per frame:
      clip_id, t_s, and per side either flat columns  left_keypoints_2d / left_confidence
      or a nested object  left: {keypoints_2d, confidence}  (the xPhi-Ego-100 layout).
    Keypoints may be pixels or normalised; pixels are detected and divided by frame size.
    """
    name = "precomputed"

    def __init__(self, cfg: HandsConfig, meta: ClipMeta) -> None:
        path = Path(cfg.precomputed_path)
        if not path.exists():
            raise FileNotFoundError(f"hands.precomputed_path not found: {path}")
        if path.suffix == ".parquet":
            import pandas as pd
            rows = pd.read_parquet(path).to_dict("records")
        else:
            rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        rows = [r for r in rows if r.get("clip_id", meta.clip_id) == meta.clip_id]
        if not rows:
            raise ValueError(f"no hand rows for clip_id={meta.clip_id} in {path}")
        self._t = np.array([float(r["t_s"]) if r.get("t_s") is not None else r["frame"] / meta.fps for r in rows])
        order = np.argsort(self._t)
        self._t, self._rows = self._t[order], [rows[i] for i in order]
        self._meta = meta
        self._tol = 0.5 / meta.analysis_fps

    def _det(self, row: dict, side: str) -> dict | None:
        nested = row.get(side) if isinstance(row.get(side), dict) else {}
        kp = row.get(f"{side}_keypoints_2d", nested.get("keypoints_2d"))
        conf = row.get(f"{side}_confidence", nested.get("confidence"))
        if kp is None or conf is None or float(conf) <= 0:
            return None
        kp = np.array([list(p) for p in kp], dtype=float).reshape(-1, 2)
        if kp.shape[0] != 21 or np.isnan(kp).all():
            return None
        if np.nanmax(kp) > 2.0:  # pixels
            kp = kp / np.array([self._meta.width, self._meta.height])
        kp3d = row.get(f"{side}_keypoints_3d", nested.get("keypoints_3d"))
        kp3d = np.array([list(p) for p in kp3d], dtype=float).reshape(21, 3) if kp3d is not None else None
        return {"side": side, "conf": float(conf), "kp": kp, "kp3d": kp3d}

    def process(self, t_s: float, frame_bgr: np.ndarray) -> list[dict]:
        i = int(np.clip(np.searchsorted(self._t, t_s), 1, len(self._t) - 1)) if len(self._t) > 1 else 0
        if len(self._t) > 1 and abs(self._t[i - 1] - t_s) < abs(self._t[i] - t_s):
            i -= 1
        if abs(self._t[i] - t_s) > self._tol:
            return []
        return [d for d in (self._det(self._rows[i], s) for s in SIDES) if d is not None]

    def close(self) -> None:
        pass


def make_backend(cfg: HandsConfig, meta: ClipMeta) -> HandBackend:
    if cfg.backend == "mediapipe":
        return MediaPipeBackend(cfg)
    if cfg.backend == "precomputed":
        return PrecomputedBackend(cfg, meta)
    raise ValueError(f"unknown hands.backend: {cfg.backend}")


def link_tracklets(t: np.ndarray, per_frame: list[list[dict]], cfg: HandsConfig, aspect: float = 16 / 9) -> list[dict]:
    """Chain detections of the same physical hand across frames by position.

    The tracker's left/right label for one hand can flip from frame to frame. Position does not:
    a hand is where it just was. Each chain ("tracklet") then takes the side most of its
    detections voted for, weighted by their confidence, so one flipped frame no longer cuts a
    hole in one hand's track and starts a fragment in the other's.
    Returns tracklets as {"items": [(frame index, detection)], "side": "left" | "right", "margin": float}.
    """
    scale = np.array([aspect, 1.0])
    done: list[dict] = []
    live: list[dict] = []
    for i, dets in enumerate(per_frame):
        dets = [d for d in dets if d["conf"] >= cfg.min_confidence and not (
            cfg.min_hand_area_frac > 0 and float(np.ptp(d["kp"][:, 0]) * np.ptp(d["kp"][:, 1])) < cfg.min_hand_area_frac)]
        still = []
        for tr in live:  # a tracklet ends once it has gone unseen for longer than a fillable gap
            (still if t[i] - t[tr["items"][-1][0]] <= cfg.max_gap_s + 1e-9 else done).append(tr)
        live = still
        pairs = []
        for a, tr in enumerate(live):
            j, last = tr["items"][-1]
            reach = cfg.link_speed * (t[i] - t[j]) + 0.05
            for b, d in enumerate(dets):
                dist = float(np.linalg.norm((d["kp"][0] - last["kp"][0]) * scale))
                if dist <= reach:
                    pairs.append((dist, a, b))
        used_a, used_b = set(), set()
        for dist, a, b in sorted(pairs):
            if a in used_a or b in used_b:
                continue
            used_a.add(a)
            used_b.add(b)
            live[a]["items"].append((i, dets[b]))
        live += [{"items": [(i, d)]} for b, d in enumerate(dets) if b not in used_b]
    done += live
    for tr in done:
        vote = sum(d["conf"] if d["side"] == "right" else -d["conf"] for _, d in tr["items"])
        tr["side"] = "right" if vote > 0 else "left"
        tr["margin"] = abs(vote) / len(tr["items"])
    # two tracklets in view together cannot be the same hand: the less certain one takes the other side
    done.sort(key=lambda tr: -tr["margin"])
    for k, tr in enumerate(done):
        frames = {i for i, _ in tr["items"]}
        for other in done[:k]:
            if other["side"] == tr["side"] and len(frames & {i for i, _ in other["items"]}) > len(frames) / 2:
                tr["side"] = "left" if tr["side"] == "right" else "right"
                break
    return done


def build_tracks(t: np.ndarray, per_frame: list[list[dict]], cfg: HandsConfig, aspect: float = 16 / 9) -> HandTracks:
    """Assemble detections into tracks, drop flicker, fill short gaps (flagged as interpolated)."""
    tracks = HandTracks.empty(t)
    has3d = {s: False for s in SIDES}
    k3 = {s: np.full((len(t), 21, 3), np.nan) for s in SIDES}
    for tr in link_tracklets(t, per_frame, cfg, aspect):
        s = tr["side"]
        for i, d in tr["items"]:
            if d["conf"] <= tracks.conf[s][i]:
                continue  # a more confident detection already holds this side on this frame
            tracks.kp[s][i] = d["kp"]
            tracks.conf[s][i] = d["conf"]
            if d.get("kp3d") is not None:
                k3[s][i] = d["kp3d"]
                has3d[s] = True
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.1
    min_run = max(1, int(round(cfg.min_track_s / dt)))
    max_gap = int(round(cfg.max_gap_s / dt))
    for s in SIDES:
        vis = tracks.visible(s)
        # fill short gaps first so a one-frame miss does not split a real track
        for a, b in _runs(~vis):
            if a > 0 and b < len(t) and (b - a) <= max_gap:
                w = (np.arange(a, b) - (a - 1)) / (b - a + 1)
                tracks.kp[s][a:b] = tracks.kp[s][a - 1] + w[:, None, None] * (tracks.kp[s][b] - tracks.kp[s][a - 1])
                k3[s][a:b] = k3[s][a - 1] + w[:, None, None] * (k3[s][b] - k3[s][a - 1])
                tracks.conf[s][a:b] = np.minimum(tracks.conf[s][a - 1], tracks.conf[s][b])
                tracks.interp[s][a:b] = True
        vis = tracks.visible(s)
        for a, b in _runs(vis):
            if (b - a) < min_run:
                tracks.kp[s][a:b] = np.nan
                k3[s][a:b] = np.nan
                tracks.conf[s][a:b] = 0.0
                tracks.interp[s][a:b] = False
        tracks.kp3d[s] = k3[s] if has3d[s] else None
    return tracks


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """[start, end) index ranges where mask is True."""
    if len(mask) == 0:
        return []
    d = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    return list(zip(np.flatnonzero(d == 1).tolist(), np.flatnonzero(d == -1).tolist()))
