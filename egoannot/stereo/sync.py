"""Stage 2, Sync Chunker: pair the eyes, line the IMU up with the frames, check the recording, cut chunks.

Panoculon's rules, followed here:
  - pair the eyes by .vts frame number, never by position in the video (one eye may start a frame early,
    and after a power cut the two files can differ by up to a second);
  - frame times come from the .vts (mid-exposure, camera clock), never from MP4 playback times;
  - IMU time = frame time + timeshift_cam_imu_s; IMU samples before the first frame are ignored.

The take's own timeline (used everywhere else) is t = left-video frame index / fps, the same clock
the single-camera pipeline uses, so step boundaries map to exact video frames.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .trinet import PHASE_UNLOCKED, Imu, Vts, read_imu, read_tel, read_vts


@dataclass
class Sync:
    fps: float
    iL: np.ndarray        # left video frame index of each pair
    iR: np.ndarray        # right video frame index of each pair
    t: np.ndarray         # take time of each pair (iL / fps)
    sof_ns: np.ndarray    # camera-clock time of each pair (left eye, mid-exposure)
    readout_us: np.ndarray
    n_left: int
    n_right: int

    def save(self, path: Path) -> None:
        np.savez_compressed(path, fps=self.fps, iL=self.iL, iR=self.iR, t=self.t, sof_ns=self.sof_ns,
                            readout_us=self.readout_us, n_left=self.n_left, n_right=self.n_right)

    @classmethod
    def load(cls, path: Path) -> "Sync":
        with np.load(path, allow_pickle=False) as z:
            return cls(float(z["fps"]), z["iL"], z["iR"], z["t"], z["sof_ns"], z["readout_us"], int(z["n_left"]), int(z["n_right"]))

    def cam_to_take(self, cam_ns: np.ndarray) -> np.ndarray:
        """Camera-clock nanoseconds -> take seconds, through the measured frame times (handles drops)."""
        rel = (self.sof_ns.astype(np.int64) - int(self.sof_ns[0])).astype(float)
        x = (np.asarray(cam_ns, dtype=np.int64) - int(self.sof_ns[0])).astype(float)
        out = np.interp(x, rel, self.t)
        # outside the frames, extrapolate at the nominal rate
        lo, hi = x < rel[0], x > rel[-1]
        out[lo] = self.t[0] + (x[lo] - rel[0]) / 1e9
        out[hi] = self.t[-1] + (x[hi] - rel[-1]) / 1e9
        return out


def video_frames(path: str) -> tuple[int, float, int, int]:
    cap = cv2.VideoCapture(path)
    try:
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        return n, float(cap.get(cv2.CAP_PROP_FPS) or 0), int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    finally:
        cap.release()


def pair_eyes(vl: Vts, vr: Vts, n_left: int, n_right: int) -> tuple[np.ndarray, np.ndarray, dict]:
    """Indices (into each eye's video) of frames present in both videos and both .vts files."""
    nl, nr = min(vl.n, n_left or vl.n), min(vr.n, n_right or vr.n)
    fl = vl.frames["frame_number"][:nl].astype(np.int64)
    fr = vr.frames["frame_number"][:nr].astype(np.int64)
    common, iL, iR = np.intersect1d(fl, fr, assume_unique=False, return_indices=True)
    order = np.argsort(iL)
    iL, iR = iL[order], iR[order]
    info = {"left_only": int(nl - len(iL)), "right_only": int(nr - len(iR)),
            "start_offset_frames": int(fl[0] - fr[0]) if nl and nr else 0,
            "vts_vs_video": {"left": [int(vl.n), int(n_left)], "right": [int(vr.n), int(n_right)]}}
    if len(iL):
        dsof = vl.frames["sof_ns"][iL].astype(np.int64) - vr.frames["sof_ns"][iR].astype(np.int64)
        info["eye_time_diff_us"] = {"median": round(float(np.median(dsof)) / 1e3, 2), "max_abs": round(float(np.abs(dsof).max()) / 1e3, 2)}
    return iL, iR, info


def _status(ok: bool, warn: bool = False) -> str:
    return "ok" if ok else ("warn" if warn else "bad")


def health(sync: Sync, vl: Vts, vr: Vts, imu: Imu | None, tel: np.ndarray | None, pair_info: dict,
           video_fps: tuple[float, float]) -> dict:
    """What a person should know about this recording before trusting it. Each check: status ok|warn|bad."""
    checks = []
    period = 1e9 / sync.fps
    for side, v in (("left", vl), ("right", vr)):
        fn = v.frames["frame_number"].astype(np.int64)
        gaps = np.diff(fn)
        missing = int(np.clip(gaps - 1, 0, None).sum())
        d = np.diff(v.frames["sof_ns"].astype(np.int64))
        late = int((d > 1.5 * period).sum())
        checks.append({"name": f"{side} eye frames", "status": _status(missing == 0 and late == 0, missing < 0.001 * v.n),
                       "detail": f"{v.n} frames at {v.fps:g} fps; {missing} missing frame numbers, {late} late frames "
                                 f"(timing {np.median(d) / 1e6:.2f} ms median, {d.min() / 1e6:.1f}-{d.max() / 1e6:.1f} ms)"})
    lo, ro = pair_info["left_only"], pair_info["right_only"]
    checks.append({"name": "eyes paired", "status": _status(lo + ro <= 2, lo + ro < 0.01 * len(sync.iL)),
                   "detail": f"{len(sync.iL)} pairs by frame number; {lo} left-only and {ro} right-only frames; "
                             f"start offset {pair_info['start_offset_frames']} frames"
                             + (f"; eyes {pair_info['eye_time_diff_us']['max_abs']:.0f} us apart at most" if "eye_time_diff_us" in pair_info else "")})
    for side, (nv, nf) in pair_info["vts_vs_video"].items():
        if nf and abs(nv - nf) > 2:
            checks.append({"name": f"{side} video vs timing file", "status": "warn",
                           "detail": f"{nf} video frames but {nv} timing entries (power cut or partial copy); only frames in both are used"})
    vf = [f for f in video_fps if f]
    if vf and any(abs(f - sync.fps) > 0.5 for f in vf):
        checks.append({"name": "video header fps", "status": "warn",
                       "detail": f"video says {', '.join(f'{f:.2f}' for f in vf)} fps, timing file says {sync.fps:g}"})
    if "flags" in vl.frames.dtype.names:
        unlocked = float((vl.frames["flags"] & PHASE_UNLOCKED != 0).mean())
        if vl.version >= 5 and unlocked > 0:
            checks.append({"name": "kit clock lock", "status": _status(unlocked < 0.01, unlocked < 0.1),
                           "detail": f"{unlocked:.1%} of frames before the kit clock locked"})
        ro_us = vl.field("readout_us")
        if ro_us.any():
            checks.append({"name": "shutter", "status": "ok",
                           "detail": f"rolling shutter, readout {np.median(ro_us) / 1e3:.2f} ms (row times corrected)"})
    if imu is not None and imu.n > 1:
        t = imu.t_ns.astype(np.int64)
        span = (t[-1] - t[0]) / 1e9
        rate = (imu.n - 1) / span if span > 0 else 0
        d = np.diff(t)
        nominal = 1e9 / (imu.rate_hz or rate or 400)
        gaps = int((d > 3 * nominal).sum())
        back = int((d <= 0).sum())
        pre = int((t < int(sync.sof_ns[0])).sum()) if len(sync.sof_ns) else 0
        checks.append({"name": "IMU", "status": _status(gaps == 0 and back == 0 and abs(rate - imu.rate_hz) < 0.05 * imu.rate_hz,
                                                        back == 0 and gaps < 10),
                       "detail": f"{imu.n} samples, {rate:.1f} Hz measured ({imu.rate_hz:g} in header), {gaps} gaps, "
                                 f"{back} out-of-order; {pre} samples before the first frame ignored"})
    if tel is not None and len(tel):
        temp = tel["temp_milli_c"] / 1000.0
        hot = tel["thermal_state"] > 0
        fps_drop = int((tel["fps"] < round(sync.fps) - 1).sum())
        checks.append({"name": "camera temperature", "status": _status(not hot.any() and fps_drop == 0, fps_drop == 0),
                       "detail": f"{temp.min():.0f}-{temp.max():.0f} C; thermal state raised for {int(hot.sum())} s"
                                 + (f" (from {int(np.argmax(hot))} s in)" if hot.any() else "")
                                 + (f"; frame rate dropped for {fps_drop} s" if fps_drop else "; frame rate held")})
    worst = "bad" if any(c["status"] == "bad" for c in checks) else ("warn" if any(c["status"] == "warn" for c in checks) else "ok")
    return {"status": worst, "checks": checks, "pairs": int(len(sync.iL)), "fps": sync.fps,
            "duration_s": round(float(sync.t[-1] - sync.t[0]) + 1 / sync.fps, 3) if len(sync.t) else 0.0}


def imu_on_take(imu: Imu, sync: Sync, timeshift_s: float, t0: float, t1: float, margin_s: float = 1.0) -> dict:
    """IMU samples between take times t0 and t1 (+margin), as take-time arrays. Samples before the first frame are dropped."""
    cam_ns = imu.t_ns.astype(np.int64) - int(round(timeshift_s * 1e9))  # t_cam = t_imu - timeshift
    keep = cam_ns >= int(sync.sof_ns[0])
    lo_ns = int(sync.sof_ns[np.searchsorted(sync.t, max(t0 - margin_s, sync.t[0]))])
    hi_i = min(len(sync.t) - 1, int(np.searchsorted(sync.t, t1 + margin_s)))
    keep &= (cam_ns >= lo_ns - int(margin_s * 1e9)) & (cam_ns <= int(sync.sof_ns[hi_i]) + int(margin_s * 1e9))
    idx = np.where(keep)[0]
    return {"t": sync.cam_to_take(cam_ns[idx]), "accel": imu.accel[idx].astype(np.float32),
            "gyro": imu.gyro[idx].astype(np.float32), "mag": imu.mag[idx].astype(np.float32),
            "temp": imu.temp_c[idx].astype(np.float32)}


def make_chunks(t0: float, t1: float, chunk_s: float) -> list[dict]:
    out, a, i = [], t0, 0
    while a < t1 - 1e-6:
        b = min(t1, a + chunk_s)
        if t1 - b < 0.25 * chunk_s:   # no tiny last chunk
            b = t1
        out.append({"id": i, "start_s": round(a, 3), "end_s": round(b, 3)})
        a, i = b, i + 1
    return out


def stand_in_vts(other: Vts | None, n_frames: int, fps: float) -> Vts:
    """Timing for an eye whose .vts is missing: the other eye's (pairing then falls back to video position),
    or, with no .vts at all, evenly spaced frames at the video's rate."""
    if other is not None:
        return Vts(other.version, other.fps, other.frames[:n_frames].copy(), dict(other.sync))
    fps = fps or 30.0
    frames = np.zeros(n_frames, dtype=[("frame_number", "<u4"), ("sof_ns", "<u8")])
    frames["frame_number"] = np.arange(n_frames)
    frames["sof_ns"] = (np.arange(n_frames) * 1e9 / fps).astype(np.uint64)
    return Vts(0, fps, frames)


def run_sync(files: dict[str, str], out: Path, start_s: float, max_seconds: float, chunk_s: float,
             timeshift_s: float, progress=None) -> dict:
    nl, fl, wl, hl = video_frames(files["video_L"])
    nr, fr, wr, hr = video_frames(files["video_R"])
    vl = read_vts(files["vts_L"]) if files.get("vts_L") else None
    vr = read_vts(files["vts_R"]) if files.get("vts_R") else None
    stand_in = [eye for eye, v in (("left", vl), ("right", vr)) if v is None]
    if vl is None:
        vl = stand_in_vts(vr, nl, fl)
    if vr is None:
        vr = stand_in_vts(vl, nr, fr)
    if progress:
        progress("Pairing the eyes", 1, 4)
    iL, iR, info = pair_eyes(vl, vr, nl, nr)
    if not len(iL):
        raise ValueError("no frame is present in both eyes")
    fps = vl.fps or fl or 30.0
    sync = Sync(fps, iL.astype(np.int64), iR.astype(np.int64), iL / fps, vl.frames["sof_ns"][iL].astype(np.uint64),
                vl.field("readout_us")[iL].astype(np.float32), nl, nr)
    imu = read_imu(files["imu"]) if files.get("imu") else None
    tel = read_tel(files["tel"]) if files.get("tel") else None
    if progress:
        progress("Checking the recording", 2, 4)
    h = health(sync, vl, vr, imu, tel, info, (fl, fr))
    if stand_in:
        h["checks"].insert(0, {"name": "timing files", "status": "warn",
                               "detail": f"no .vts for the {' and '.join(stand_in)} eye: "
                                         + ("eyes paired by position in the video" if len(stand_in) == 1 else "frame times from the video's frame rate")
                                         + "; a dropped frame in one eye would shift the pairing"})
        if h["status"] == "ok":
            h["status"] = "warn"
    if imu is None:
        h["checks"].append({"name": "IMU", "status": "warn", "detail": "no .imu file: no jolt or head-turn events, head motion not removed from hand speed"})
        if h["status"] == "ok":
            h["status"] = "warn"
    h["video"] = {"left": [wl, hl], "right": [wr, hr]}
    t_end = float(sync.t[-1])
    t0 = min(max(0.0, start_s), t_end)
    t1 = min(t_end, t0 + max_seconds) if max_seconds > 0 else t_end
    chunks = make_chunks(t0, t1, chunk_s)
    out.mkdir(parents=True, exist_ok=True)
    sync.save(out / "sync.npz")
    if imu is not None:
        if progress:
            progress("Lining up the IMU", 3, 4)
        d = imu_on_take(imu, sync, timeshift_s, t0, t1)
        np.savez_compressed(out / "imu.npz", **d, rate_hz=imu.rate_hz)
    if tel is not None:
        np.savez_compressed(out / "tel.npz", t=sync.cam_to_take(tel["t_ns"].astype(np.int64)),
                            temp_c=tel["temp_milli_c"] / 1000.0, fps=tel["fps"], thermal_state=tel["thermal_state"])
    (out / "health.json").write_text(json.dumps(h, indent=1), encoding="utf-8")
    (out / "chunks.json").write_text(json.dumps({"start_s": t0, "end_s": t1, "chunks": chunks}, indent=1), encoding="utf-8")
    if progress:
        progress("Chunks ready", 4, 4)
    return {"pairs": len(iL), "chunks": len(chunks), "start_s": t0, "end_s": t1, "health": h["status"]}
