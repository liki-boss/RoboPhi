"""Stages 4 and 5 share one pass over the video: per analysed pair it computes depth, finds and
triangulates hands, finds faces to blur, and writes the studio's proxy videos along the way. The monitor
still shows depth and hands as separate stages.

Speed: the next frames are decoded on their own thread while the current pair is worked on, and per pair
the two eyes' hand trackers, the depth match and the face detectors run at the same time (params.workers).
Faces in the proxies: every analysed pair is searched in both eyes; a proxy frame between two analysed pairs
is searched again only if a face was found in that eye at either end (faces were in ~7% of pairs on Sample 7)."""
from __future__ import annotations

import json
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from ..privacy import FaceDetector, FaceTrack, _off_hands, blur
from ..render import _writer
from ..schema import SIDES
from .calib import make_rectifier, match_rows
from .depth import DepthEngine, preview, surface_gap_mm
from .frames import iter_pairs
from .finder import HandFinder
from .hands3d import MONO, NONE, REJECTED, STEREO, TIPS, HandCollector, bone_check

PROXY_FPS = 15.0
PROXY_WIDTH = 640
CV_THREADS = 2       # measured on Sample 7 (8 logical cores): 270 ms/pair at 2 against 303 at OpenCV's default


def pair_range(sync, start_s: float, end_s: float) -> tuple[int, int]:
    return int(np.searchsorted(sync.t, start_s - 1e-6)), int(np.searchsorted(sync.t, end_s - 1e-6))


class _OneFrame:
    """The minimal hand-track shape privacy._off_hands reads, for one frame."""

    def __init__(self, t: float, kp: dict[str, np.ndarray]) -> None:
        self.t = np.array([t])
        self.kp = {s: kp[s][None] for s in SIDES}


def prefetch(gen, depth: int = 6):
    """Run a generator on its own thread, `depth` items ahead (decoding releases the GIL)."""
    q: queue.Queue = queue.Queue(maxsize=depth)
    done = object()
    stop = threading.Event()

    def work():
        try:
            for item in gen:
                while not stop.is_set():
                    try:
                        q.put(item, timeout=0.2)
                        break
                    except queue.Full:
                        continue
                if stop.is_set():
                    break
        except BaseException as e:   # surfaced on the consumer's thread
            q.put(e)
        finally:
            gen.close()
            q.put(done)

    th = threading.Thread(target=work, daemon=True)
    th.start()
    try:
        while True:
            item = q.get()
            if item is done:
                return
            if isinstance(item, BaseException):
                raise item
            yield item
    finally:
        stop.set()
        while th.is_alive():
            try:
                q.get_nowait()
            except queue.Empty:
                th.join(0.05)


def _small(img: np.ndarray) -> np.ndarray:
    if img.shape[1] == PROXY_WIDTH:
        return img
    return cv2.resize(img, (PROXY_WIDTH, int(round(img.shape[0] * PROXY_WIDTH / img.shape[1]))), interpolation=cv2.INTER_AREA)


class _Proxies:
    """Both eyes' proxy videos, faces burned in. Frames wait until the next analysed pair has been searched
    for faces; a waiting frame is searched itself only if that eye had a face at either end."""

    def __init__(self, out: Path, fps: float, codec: str) -> None:
        self.out, self.fps, self.codec = out, fps, codec
        self.writers: dict[str, object] = {}
        self.pending: list[tuple[float, dict]] = []
        self.had = {"L": True, "R": True}     # unknown before the first search: search
        self.det = {"L": FaceDetector(width=PROXY_WIDTH), "R": FaceDetector(width=PROXY_WIDTH)}
        self.t: list[float] = []
        self.searched = 0

    def add(self, t: float, frames: dict) -> None:
        self.pending.append((t, frames))

    def flush(self, boxes: dict | None, upto: float) -> None:
        """boxes: {eye: face boxes (fractions) of the analysed pair at time `upto`}, or None to search everything."""
        now = {e: (boxes is not None and len(boxes.get(e, [])) > 0) for e in ("L", "R")}
        keep = []
        for t, frames in self.pending:
            if t > upto + 1e-9:
                keep.append((t, frames))
                continue
            for eye, img in frames.items():
                if boxes is not None and abs(t - upto) < 1e-9:
                    b = boxes.get(eye, np.zeros((0, 4)))
                elif boxes is None or self.had[eye] or now[eye]:
                    b = self.det[eye].detect(img)[0]
                    self.searched += 1
                else:
                    b = np.zeros((0, 4))
                self._write(eye, blur(img, b) if len(b) else img)
            self.t.append(t)
        self.pending = keep
        if boxes is not None:
            self.had = now

    def _write(self, eye: str, img: np.ndarray) -> None:
        if eye not in self.writers:
            self.writers[eye] = _writer(self.out / f"proxy_{eye}.mp4", self.fps, (img.shape[1], img.shape[0]), self.codec)
        self.writers[eye].write(img)

    def close(self) -> None:
        for w in self.writers.values():
            w.release()


def run_perception(files: dict[str, str], out: Path, params, hands_cfg, sync, cal, start_s: float, end_s: float,
                   progress=None) -> dict:
    t_begin = time.time()
    rect = make_rectifier(cal, params.work_width, maps=False)
    use_depth = params.depth_engine != "off"
    drect = make_rectifier(cal, params.depth_width) if use_depth else None
    engine = DepthEngine(params.depth_engine, drect, params.num_disparities, params.block_size) if use_depth else None
    lo, hi = pair_range(sync, start_s, end_s)
    step = max(1, int(round(sync.fps / min(params.target_fps, sync.fps))))
    proxy_every = max(1, int(round(sync.fps / PROXY_FPS)))
    preview_every = max(1, int(round(min(params.target_fps, sync.fps) / max(params.depth_preview_fps, 1e-3))))
    total = max(1, (hi - lo + step - 1) // step)

    pool = ThreadPoolExecutor(max(2, int(params.workers)))
    cv_threads = cv2.getNumThreads()
    cv2.setNumThreads(CV_THREADS)   # the tasks already run side by side: OpenCV's own threads would fight them for cores
    finder = HandFinder(hands_cfg, params, rect, pool)
    faces = FaceDetector()
    faces_r = FaceDetector(width=PROXY_WIDTH)
    proxies = _Proxies(out, sync.fps / proxy_every, params.video_codec)
    coll = HandCollector()
    f_t, f_frame, f_boxes, f_scores = [], [], [], []
    d_t, d_prev, d_valid, d_median = [], [], [], []
    full_depth: list[np.ndarray] = []
    last_right = None
    drift_t, drift_px = [], []
    drift_every = max(1, int(round(10.0 * min(params.target_fps, sync.fps))))   # about every 10 s
    n = 0

    def depth_job(left, right, measure_drift):
        dw = params.depth_width
        ls = cv2.resize(left, (dw, int(round(left.shape[0] * dw / left.shape[1]))), interpolation=cv2.INTER_AREA)
        rs = cv2.resize(right, (dw, int(round(right.shape[0] * dw / right.shape[1]))), interpolation=cv2.INTER_AREA)
        rl, rr = drect.rectify(ls, rs)
        depth, valid = engine.compute(rl, rr)
        drift = None
        if measure_drift:
            # the eyes can shift as the camera heats up: keep measuring the vertical offset through the take
            pl, pr = match_rows(rl, rr, params.num_disparities)
            if len(pl) >= 30:
                drift = float(np.median(np.abs(pl[:, 1] - pr[:, 1]))) * cal.size[0] / dw
        return depth, valid, drift

    try:
        pairs = prefetch(iter_pairs(files, sync.iL, sync.iR, lo, hi, params.work_width, step, proxy_every))
        for k, left, right, analysed in pairs:
            t = float(sync.t[k])
            if left is not None and int(sync.iL[k]) % proxy_every == 0:
                # both eyes get a small proxy video for the studio (the 6 GB originals cannot be seeked quickly)
                if right is not None:
                    last_right = right
                frames = {"L": _small(left)}
                if last_right is not None:
                    frames["R"] = _small(last_right)
                proxies.add(t, frames)
            if not analysed or left is None or right is None:
                continue
            fut_depth = pool.submit(depth_job, left, right, n % drift_every == 0) if engine is not None else None
            fut_fl = pool.submit(faces.detect, left)
            fut_fr = pool.submit(faces_r.detect, right)
            dl, dr = finder.detect(t, left, right)
            depth = None
            if fut_depth is not None:
                depth, valid, drift = fut_depth.result()
                if drift is not None:
                    drift_t.append(t)
                    drift_px.append(drift)
                d_valid.append(valid)
                h, w = depth.shape
                centre = depth[h // 4: 3 * h // 4, w // 4: 3 * w // 4]
                d_median.append(float(np.nanmedian(centre)) if np.isfinite(centre).any() else np.nan)
                if n % preview_every == 0:
                    d_t.append(t)
                    d_prev.append(preview(depth))
                    if params.keep_full_depth:
                        full_depth.append(np.clip(np.nan_to_num(depth) * 1000, 0, 65535).astype(np.uint16))
            per_side = finder.resolve(t, left, right, dl, dr, depth, drect)
            if depth is not None:
                for s, item in per_side.items():
                    if item.get("mode") in (STEREO, MONO):
                        item["gap"] = surface_gap_mm(depth, drect, item["X"][[4, 8, 12]], item["X"])
            coll.add(t, k, per_side)
            raw_l, sc_l = fut_fl.result()
            raw_r, _ = fut_fr.result()
            proxies.flush({"L": raw_l, "R": raw_r}, t)
            kpL = {s: per_side.get(s, {}).get("kpL", np.full((21, 2), np.nan)) for s in SIDES}
            b, sc = _off_hands(raw_l, sc_l, _OneFrame(t, kpL), t)
            f_t.append(t)
            f_frame += [n] * len(b)
            f_boxes.append(b)
            f_scores.append(sc)
            n += 1
            if progress:
                progress(n, total)
        proxies.flush(None, float("inf"))
    finally:
        finder.close()
        proxies.close()
        pool.shutdown()
        cv2.setNumThreads(cv_threads)

    arr = coll.arrays()
    stats: dict = {"pairs_analysed": n, "step_frames": step, "seconds": round(time.time() - t_begin, 1), "hands": {},
                   "recovery": dict(finder.stats), "proxy_face_searches": proxies.searched}
    for s in SIDES:
        if not len(arr["t"]):
            break
        mode, bstats = bone_check(arr[f"X_{s}"], arr[f"mode_{s}"], params.bone_tolerance)
        arr[f"mode_{s}"] = mode
        arr[f"X_{s}"][mode == REJECTED] = np.nan
        seen = (~np.isnan(arr[f"kpL_{s}"][:, 0, 0])) | (~np.isnan(arr[f"kpR_{s}"][:, 0, 0]))
        stats["hands"][s] = {"seen": round(float(seen.mean()), 3), "left_eye": round(float((~np.isnan(arr[f"kpL_{s}"][:, 0, 0])).mean()), 3),
                             "right_eye": round(float((~np.isnan(arr[f"kpR_{s}"][:, 0, 0])).mean()), 3),
                             "stereo": round(float((mode == STEREO).mean()), 3), "mono": round(float((mode == MONO).mean()), 3),
                             "rejected": round(float((mode == REJECTED).mean()), 3),
                             "recovered": round(float((arr[f"rec_{s}"] > 0).mean()), 3),
                             "row_err_px": round(float(np.nanmedian(arr[f"row_{s}"])), 2) if np.isfinite(arr[f"row_{s}"]).any() else None,
                             **bstats}
    np.savez_compressed(out / "hands3d.npz", **arr, R1=rect.R1, P1=rect.P1, work_size=np.array(rect.size))
    track = FaceTrack(np.asarray(f_t, float), np.asarray(f_frame, int),
                      np.concatenate(f_boxes) if f_boxes else np.zeros((0, 4)),
                      np.concatenate(f_scores) if f_scores else np.zeros(0), faces.kind)
    track.save(out / "faces.npz", f"stereo|{start_s}|{end_s}|{params.target_fps}")
    if engine is not None:
        np.savez_compressed(out / "depth.npz", t=np.asarray(d_t, float), preview=np.asarray(d_prev, np.uint16) if d_prev else np.zeros((0, 1, 1), np.uint16),
                            t_all=arr["t"], valid=np.asarray(d_valid, np.float32), median_m=np.asarray(d_median, np.float32),
                            f=drect.f, baseline_m=drect.baseline_m, size=np.array(drect.size))
        if full_depth:
            np.savez_compressed(out / "depth_full.npz", t=arr["t"], depth_mm=np.asarray(full_depth))
        stats["depth"] = {"engine": params.depth_engine, "valid": round(float(np.mean(d_valid)), 3) if d_valid else 0.0,
                          "median_m": round(float(np.nanmedian(d_median)), 3) if np.isfinite(d_median).any() else None,
                          "previews": len(d_t)}
    else:
        stats["depth"] = {"engine": "off"}
    (out / "proxy.json").write_text(json.dumps({"fps": sync.fps / proxy_every, "t": [round(x, 4) for x in proxies.t],
                                                "width": PROXY_WIDTH, "codec": params.video_codec}), encoding="utf-8")
    stats["faces"] = int(sum(len(b) for b in f_boxes))
    stats["calib_drift"] = {"t": [round(x, 2) for x in drift_t], "median_px": [round(x, 2) for x in drift_px],
                            "max_px": round(max(drift_px), 2) if drift_px else None,
                            "note": f"vertical offset between the rectified eyes, measured at {params.depth_width} px and scaled to full resolution"}
    (out / "perception.json").write_text(json.dumps(stats, indent=1), encoding="utf-8")
    return stats


def load_hands(out: Path) -> dict[str, np.ndarray]:
    with np.load(out / "hands3d.npz", allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


__all__ = ["run_perception", "load_hands", "pair_range", "NONE", "STEREO", "MONO", "REJECTED", "TIPS"]
