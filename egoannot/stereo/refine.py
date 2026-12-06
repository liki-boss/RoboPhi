"""Re-measure the boundaries the router used, at the camera's full frame rate (both eyes, 3D), so each lands
on an exact frame.

Every hand event was found on the analysed frames (every `step`-th camera frame), so its true frame lies
between two analysed frames whose state is already known. Only the frames in that bracket are measured:
  contact start/end, hand enter    the step before the event          (the event frame is the first in the new state)
  hand exit                        the step after the event           (the event frame is the last one seen)
  motion start/stop, grasp/release one step either side (+2 frames)   (found on smoothed signals)
Brackets of nearby events share frames: each frame is measured once. A state edge is the first frame from
which the new state holds through the event frame; if the bracket disagrees with the event's own state, or
the edge would be the bracket's first frame (the edge is earlier than measured), the event keeps its
analysis-rate time ("kept"). A boundary moves at most max_shift_s.

Refiner runs this on its own thread, chunk by chunk, so the router can label the next chunk meanwhile. On the
same pass it outlines the object a hand holds (SAM 2.1) on the frames the router asks for, at full working
resolution (the proxies are too small for thin tools), so those frames cost no extra decoding.
"""
from __future__ import annotations

import queue
import threading
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np

from .calib import make_rectifier
from .depth import DepthEngine, surface_gap_mm
from .finder import HandFinder
from .hands3d import MONO, PALM, STEREO
from .kinematics import _smooth

CONTACT = ("contact_start", "contact_end")
WARM = 2   # frames read before a bracket that does not follow on from the last one
BRACKET = {"contact_start": (-1, 0, 0), "contact_end": (-1, 0, 0), "hand_enter": (-1, 0, 0), "hand_exit": (0, 1, 0),
           "motion_start": (-1, 1, 2), "motion_stop": (-1, 1, 2), "grasp": (-1, 1, 2), "release": (-1, 1, 2)}


def _settled(state: np.ndarray, target: bool) -> int | None:
    """First index from which `state` equals `target` through the end; None if the last sample is not target."""
    if not len(state) or bool(state[-1]) != target:
        return None
    i = len(state) - 1
    while i > 0 and bool(state[i - 1]) == target:
        i -= 1
    return i


def _measure(e: dict, t: np.ndarray, ap: list, palm: list, seen: list, params, gaps: list | None = None,
             w: np.ndarray | None = None) -> float | None:
    """The event's frame time from full-rate samples over its bracket (in time order), or None.
    w: the head's angular velocity per sample (rad/s, rectified frame), removed from hand speed as the gate does."""
    t = np.asarray(t, float)
    if len(t) < 2:
        return None
    k = e["kind"]
    if k in CONTACT and gaps is not None:
        g = np.asarray(gaps, float)
        on = np.where(np.isfinite(g), g < params.proximity_mm, False)
        i = _settled(on, k == "contact_start")
        return float(t[i]) if i else None
    if k == "hand_enter":
        i = _settled(np.asarray(seen, bool), True)
        return float(t[i]) if i else None
    if k == "hand_exit":
        i = _settled(~np.asarray(seen, bool), True)   # first frame from which the hand stays gone
        return float(t[i - 1]) if i else None          # the exit is the last frame it was seen
    if k in ("grasp", "release"):
        a = _smooth(np.asarray(ap, float), 5)
        if np.isfinite(a).sum() >= 3:
            d = np.gradient(a, t)
            if np.isfinite(d).sum() >= 3:
                return float(t[int(np.nanargmin(d) if k == "grasp" else np.nanargmax(d))])
        return None
    if k in ("motion_start", "motion_stop"):
        P = np.asarray(palm, float)
        if np.isfinite(P).all(1).sum() < 3:
            return None
        v = np.gradient(P, t, axis=0)
        if w is not None:
            v = v + np.cross(np.asarray(w, float), P)   # a point fixed in the world appears to move by -w x p as the head turns
        sp = _smooth(np.linalg.norm(v, axis=1) * 1000, 5)
        if k == "motion_start":
            hit = [i for i in range(1, len(sp)) if sp[i - 1] <= params.hand_move_mm_s < sp[i]]
        else:
            hit = [i for i in range(1, len(sp)) if sp[i - 1] >= params.hand_speed_drop_mm_s > sp[i]]
        if hit:
            return float(t[min(hit, key=lambda i: abs(t[i] - e["t_s"]))])
    return None


class Refiner:
    """Measures events at full frame rate in time order. submit() batches as chunks are labelled (it may run
    on its own thread, start()); finish() measures the rest and returns {event id: (time, "frame"|"kept")}."""

    def __init__(self, files: dict, sync, cal, params, hands_cfg, max_shift_s: float = 0.3,
                 head_w: tuple[np.ndarray, np.ndarray] | None = None) -> None:
        """head_w: (IMU times, angular velocity (n,3) in the rectified left frame), as kinematics.imu_signals gives."""
        self.files, self.sync, self.p, self.max_shift = files, sync, params, max_shift_s
        self.head_w = head_w
        self.rect = make_rectifier(cal, params.work_width, maps=False)
        self.engine = self.drect = None
        if params.depth_engine != "off":
            self.drect = make_rectifier(cal, params.depth_width)
            self.engine = DepthEngine(params.depth_engine, self.drect, params.num_disparities, params.block_size)
        self.hands_cfg = hands_cfg
        self.step = max(1, int(round(sync.fps / min(params.target_fps, sync.fps))))
        self.out: dict[str, tuple[float, str]] = {}
        self.cache: dict[int, dict] = {}
        self.pending: dict[str, dict] = {}
        self.frames_measured = 0
        self.objects: dict[str, dict] = {}            # key -> {"box", "score", "t", "hand"}
        self._obj_pending: list[tuple[float, str, str]] = []
        self._obj_req: dict[int, list[tuple[str, str]]] = {}
        self._segmenter = None
        self._readers = None
        self._pos = -1
        self._finder: HandFinder | None = None
        self._pool: ThreadPoolExecutor | None = None
        self._q: queue.Queue | None = None
        self._thread: threading.Thread | None = None
        self._error: BaseException | None = None

    # ------------------------------------------------------------ public
    def start(self) -> "Refiner":
        self._q = queue.Queue()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return self

    def submit(self, events: list[dict], hold_from: float = float("inf"), objects: list | None = None) -> None:
        """Queue events; those at or after hold_from wait for the next batch (a later chunk's brackets may
        reach back into the frames just before it). objects: (time, hand, key) frames to outline the held object on."""
        if self._q is not None:
            self._q.put((list(events), hold_from, list(objects or [])))
        else:
            self._batch(list(events), hold_from, list(objects or []))

    def finish(self) -> dict[str, tuple[float, str]]:
        if self._q is not None:
            self._q.put(None)
            self._thread.join()
            if self._error is not None:
                raise self._error
        else:
            self._batch([], float("inf"), [])
        self._close()
        return self.out

    # ------------------------------------------------------------ work
    def _loop(self) -> None:
        try:
            while True:
                item = self._q.get()
                if item is None:
                    self._batch([], float("inf"), [])
                    return
                self._batch(*item)
        except BaseException as e:     # re-raised by finish()
            self._error = e

    def _bracket(self, e: dict) -> tuple[int, int]:
        a, b, pad = BRACKET[e["kind"]]
        k = int(np.searchsorted(self.sync.t, e["t_s"] - 1e-6))
        return max(0, k + a * self.step - pad), min(len(self.sync.t) - 1, k + b * self.step + pad)

    def _batch(self, events: list[dict], hold_from: float, objects: list | None = None) -> None:
        for e in events:
            if e["id"] in self.out or e["id"] in self.pending:
                continue
            if e["kind"] in ("impact", "head_turn") or not e.get("hand") or e["kind"] not in BRACKET:
                continue
            if e["kind"] in CONTACT and self.engine is None:
                self.out[e["id"]] = (e["t_s"], "kept")   # no depth engine: measured at the analysis rate only
                continue
            self.pending[e["id"]] = e
        self._obj_pending += list(objects or [])
        obj_now = [o for o in self._obj_pending if o[0] < hold_from]
        self._obj_pending = [o for o in self._obj_pending if o[0] >= hold_from]
        now = sorted((e for e in self.pending.values() if e["t_s"] < hold_from), key=lambda e: e["t_s"])
        if not now and not obj_now:
            return
        need: dict[int, bool] = {}
        for t, side, key in obj_now:
            k = int(np.argmin(np.abs(self.sync.t - t)))
            while (k in self.cache or k <= self._pos or k in need) and k < len(self.sync.t) - 1 and self.sync.t[k] - t < 0.2:
                k += 1          # a frame already measured is no longer in memory: the next one is as good
            if k in self.cache or k <= self._pos:
                continue
            need.setdefault(k, False)
            self._obj_req.setdefault(k, []).append((side, key))
        for e in now:
            lo, hi = self._bracket(e)
            for k in range(max(0, lo - WARM), lo):     # after a jump the tracker needs a frame or two to find the hands again
                need.setdefault(k, False)
            for k in range(lo, hi + 1):
                need[k] = need.get(k, False) or e["kind"] in CONTACT
        self._measure_frames(sorted(need.items()))
        for e in now:
            del self.pending[e["id"]]
            self.out[e["id"]] = self._event(e)

    def _event(self, e: dict) -> tuple[float, str]:
        lo, hi = self._bracket(e)
        rows = [self.cache[k] for k in range(lo, hi + 1) if k in self.cache]
        if len(rows) < 2:
            return e["t_s"], "kept"
        side = e["hand"]
        t = np.array([r["t"] for r in rows])
        get = [r.get(side) or {} for r in rows]
        seen = [bool(g.get("seen")) for g in get]
        X = [g.get("X") for g in get]
        stereo = [g.get("mode") == STEREO for g in get]
        palm = [np.nanmean(x[PALM], 0) if (x is not None and st) else np.full(3, np.nan) for x, st in zip(X, stereo)]
        # aperture is thumb tip to index tip: right whenever the hand was placed in 3D, by both eyes or one
        ap = [np.linalg.norm(x[4] - x[8]) * 1000 if x is not None else np.nan for x in X]
        gaps = [g.get("gap", np.nan) if st else np.nan for g, st in zip(get, stereo)]
        w = None
        if self.head_w is not None and len(self.head_w[0]) > 10:
            ti, wi = self.head_w
            w = np.stack([np.interp(t, ti, wi[:, i]) for i in range(3)], 1)
        new = _measure(e, t, ap, palm, seen, self.p, gaps if e["kind"] in CONTACT else None, w)
        if new is not None and abs(new - e["t_s"]) <= self.max_shift:
            return new, "frame"
        return e["t_s"], "kept"

    def _open(self, k: int) -> None:
        from .frames import _Seq
        self._readers = (_Seq(self.files["video_L"], int(self.sync.iL[k])), _Seq(self.files["video_R"], int(self.sync.iR[k])))
        self._pool = ThreadPoolExecutor(max(2, int(self.p.workers)))
        from .perceive import CV_THREADS
        self._cv_threads = cv2.getNumThreads()
        cv2.setNumThreads(CV_THREADS)
        self._finder = HandFinder(self.hands_cfg, self.p, self.rect, self._pool)

    def _measure_frames(self, need: list[tuple[int, bool]]) -> None:
        from .frames import _resize
        from .perceive import prefetch
        todo = [(k, d) for k, d in need if k not in self.cache and k > self._pos]
        if not todo:
            return
        if self._readers is None:
            self._open(todo[0][0])
        L, R = self._readers
        sync, p = self.sync, self.p

        def frames():
            for k, d in todo:
                left, right = L.read(int(sync.iL[k]), True), R.read(int(sync.iR[k]), True)
                if left is None or right is None:
                    continue
                yield k, d, _resize(left, p.work_width), _resize(right, p.work_width)

        for k, with_depth, left, right in prefetch(frames()):
            t = float(sync.t[k])
            fut = self._pool.submit(self._depth, left, right) if (with_depth and self.engine is not None) else None
            dl, dr = self._finder.detect(t, left, right)
            depth = fut.result() if fut is not None else None
            res = self._finder.resolve(t, left, right, dl, dr, depth, self.drect)
            row: dict = {"t": t}
            for s, it in res.items():
                mode = it.get("mode")
                X = it.get("X") if mode in (STEREO, MONO) and it.get("X") is not None and np.isfinite(it["X"][PALM]).all(1).sum() >= 3 else None
                g = {"seen": True, "mode": mode, "X": X}
                if depth is not None and mode == STEREO and X is not None:
                    g["gap"] = surface_gap_mm(depth, self.drect, X[[4, 8, 12]], X)
                row[s] = g
            self.cache[k] = row
            self.frames_measured += 1
            for side, key in self._obj_req.pop(k, []):
                kp = (res.get(side) or {}).get("kpL")
                seg = self._held()
                if kp is None or seg is None:
                    continue
                got = seg.segment(left, kp)
                if got is not None:
                    self.objects[key] = {"box": got["box"], "score": got["score"], "t": round(t, 4), "hand": side}
        self._pos = max(self._pos, todo[-1][0])

    def _held(self):
        if self._segmenter is None:
            from .models import held_object, sam_available
            self._segmenter = held_object(".") if sam_available() else False
        return self._segmenter or None

    def _depth(self, left: np.ndarray, right: np.ndarray) -> np.ndarray:
        dw = self.p.depth_width
        ls = cv2.resize(left, (dw, int(round(left.shape[0] * dw / left.shape[1]))), interpolation=cv2.INTER_AREA)
        rs = cv2.resize(right, (dw, int(round(right.shape[0] * dw / right.shape[1]))), interpolation=cv2.INTER_AREA)
        return self.engine.compute(*self.drect.rectify(ls, rs))[0]

    def _close(self) -> None:
        if self._finder is not None:
            self._finder.close()
        if self._pool is not None:
            self._pool.shutdown()
        if self._readers is not None:
            for r in self._readers:
                r.close()
            cv2.setNumThreads(self._cv_threads)
        self._readers = self._finder = self._pool = None


def refine_events(events: list[dict], files: dict, sync, cal, params, hands_cfg, max_shift_s: float = 0.3) -> dict[str, tuple[float, str]]:
    """All at once, on this thread (Refiner without the overlap)."""
    r = Refiner(files, sync, cal, params, hands_cfg, max_shift_s)
    r.submit(events)
    return r.finish()
