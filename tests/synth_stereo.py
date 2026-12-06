"""A synthetic Trinet Stereo take: two fisheye eyes rendered from a textured scene with the V5 reference
calibration, plus real-format .vts / .imu / .tel files with known drops, offsets and an IMU timeshift.
No real footage is used."""
from __future__ import annotations

import struct
from pathlib import Path

import cv2
import numpy as np

from egoannot.stereo.trinet import reference_calibration

W, H = 960, 540
FPS = 30.0
T0_NS = 5_000_000_000            # camera clock of the first frame
TIMESHIFT_S = 0.0035


def texture(seed: int = 0, size: int = 1024) -> np.ndarray:
    rng = np.random.default_rng(seed)
    base = cv2.resize(rng.integers(0, 255, (size // 16, size // 16, 3), dtype=np.uint8), (size, size), interpolation=cv2.INTER_NEAREST)
    noise = rng.integers(0, 60, (size, size, 3), dtype=np.uint8)
    img = cv2.add(base, noise)
    for _ in range(300):
        c = tuple(int(v) for v in rng.integers(0, size, 2))
        cv2.circle(img, c, int(rng.integers(4, 18)), tuple(int(v) for v in rng.integers(0, 255, 3)), -1)
    return img


def render_eye(cal, eye: int, R_extra: np.ndarray | None = None, depth_m: float = 0.8, tex: np.ndarray | None = None) -> np.ndarray:
    """What one eye sees of a textured plane z = depth_m in front of the left camera (fisheye, at W x H)."""
    (K0, K1), _ = cal.scaled(W)
    K, D = (K0, K1)[eye], cal.D[eye]
    tex = texture() if tex is None else tex
    ys, xs = np.mgrid[0:H, 0:W].astype(np.float64)
    pts = np.stack([xs.ravel(), ys.ravel()], 1).reshape(-1, 1, 2)
    rays = cv2.fisheye.undistortPoints(pts, K, D).reshape(-1, 2)
    d = np.c_[rays, np.ones(len(rays))]
    if eye == 1:   # right-camera rays into the left camera frame: p0 = R^T (p1 - T)
        R = cal.R if R_extra is None else R_extra @ cal.R
        d = d @ R           # R^T applied to row vectors
        o = -cal.T @ R      # camera centre of cam1 in cam0 coordinates
    else:
        o = np.zeros(3)
    s = (depth_m - o[2]) / d[:, 2]
    P = o + d * s[:, None]
    u = ((P[:, 0] / 1.2 + 0.5) * (tex.shape[1] - 1)).reshape(H, W).astype(np.float32)
    v = ((P[:, 1] / 1.2 + 0.5) * (tex.shape[0] - 1)).reshape(H, W).astype(np.float32)
    return cv2.remap(tex, u, v, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)


def write_vts(path: Path, frame_numbers: list[int], fps: float = FPS, readout_us: int = 26490, t0_ns: int = T0_NS) -> None:
    head = b"TRIVTS01" + struct.pack("<II", 4, int(fps * 1000)) + b"\x00" * 16
    rows = []
    for k, fn in enumerate(frame_numbers):
        sof = t0_ns + int(round(fn * 1e9 / fps))
        rows.append(struct.pack("<IQIQIII", fn, sof, k, sof // 1000, 19990, 0b1111, readout_us))
    path.write_bytes(head + b"".join(rows))


def write_imu(path: Path, duration_s: float, rate: float = 400.0, spike_at_s: float | None = None,
              t0_ns: int = T0_NS, timeshift_s: float = TIMESHIFT_S, pre_s: float = 0.2) -> None:
    """IMU samples on the camera clock + timeshift (t_imu = t_cam + timeshift), gravity on -z; one spike."""
    head = b"TRIMU001" + struct.pack("<IIHHQQI", 5, int(rate), 2, 3, t0_ns, 0, 0b110) + b"\x11" * 16 + struct.pack("<q", 0)
    n = int((duration_s + pre_s) * rate)
    t_cam = t0_ns - int(pre_s * 1e9) + (np.arange(n) * 1e9 / rate).astype(np.int64)
    dt = np.dtype([("t", "<u8"), ("accel", "<f4", 3), ("gyro", "<f4", 3), ("mag", "<f4", 3), ("temp", "<f4"),
                   ("quat", "<f4", 4), ("lin", "<f4", 3), ("tail", "<f4")])
    a = np.zeros(n, dt)
    a["t"] = t_cam + int(round(timeshift_s * 1e9))
    a["accel"][:] = (0.0, 0.0, -9.81)
    a["temp"] = 40.0
    if spike_at_s is not None:
        i = int((spike_at_s + pre_s) * rate)
        a["accel"][i:i + 3, 2] += 20.0     # a 20 m/s^2 jolt at spike_at_s on the camera clock
    path.write_bytes(head + a.tobytes())


def write_tel(path: Path, duration_s: float, t0_ns: int = T0_NS) -> None:
    n = int(duration_s) + 1
    head = b"TRTEL01\x00" + struct.pack("<III", 1, 32, n) + b"\x00" * 4 + b"\x22" * 8
    rows = b"".join(struct.pack("<QiIIHBB", t0_ns + i * 1_000_000_000, 45000 + 100 * i, 1104000, 10240, 30, 0, 0) for i in range(n))
    path.write_bytes(head + rows)


def write_take(folder: Path, seconds: float = 3.0, drop: int | None = 40, right_extra_first: bool = True,
               spike_at_s: float | None = 1.5) -> dict:
    """A complete take folder. The left eye drops frame `drop`; the right eye starts one frame early."""
    folder.mkdir(parents=True, exist_ok=True)
    cal = reference_calibration("V5")
    tex = texture()
    left, right = render_eye(cal, 0, tex=tex), render_eye(cal, 1, tex=tex)
    n = int(seconds * FPS)
    fl = [i for i in range(1 if right_extra_first else 0, n) if i != drop]   # the right eye has frame 0, the left does not
    fr = list(range(n))
    for name, frames, img in (("take0001_L.mp4", fl, left), ("take0001_R.mp4", fr, right)):
        vw = cv2.VideoWriter(str(folder / name), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
        for fn in frames:
            f = img.copy()
            cv2.putText(f, str(fn), (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2)
            vw.write(f)
        vw.release()
    write_vts(folder / "take0001_L.vts", fl)
    write_vts(folder / "take0001_R.vts", fr)
    write_imu(folder / "take0001.imu", seconds, spike_at_s=spike_at_s)
    write_tel(folder / "take0001.tel", seconds)
    (folder / "info.json").write_text('{"task": "synthetic task"}', encoding="utf-8")
    return {"left_frames": fl, "right_frames": fr, "cal": cal}
