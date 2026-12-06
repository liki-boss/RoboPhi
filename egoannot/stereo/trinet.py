"""Readers for Panoculon Trinet recordings, written from Panoculon's published format spec
(Trinet-tools docs/data_formats.md, MIT; docs.panoculonlabs.com/data/file-formats).

  .vts  per-eye frame timestamps   magic TRIVTS01, 32-byte header, one entry per encoded frame
  .imu  motion samples             magic TRIMU001, 64-byte header, fixed-size samples to end of file
  .tel  1 Hz thermal telemetry     magic TRTEL01,  32-byte header, 24-byte records
  calibration.json                 trinet-stereo-calibration/1 (equidistant fisheye, T_cam1_cam0, T_cam0_imu)

All times are nanoseconds on the camera's monotonic clock (reset at power-on, not wall-clock).
"""
from __future__ import annotations

import json
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

CALIB_DIR = Path(__file__).parent / "calibrations"

# .vts entry flags (v4+)
MID_EXPOSURE, EXPOSURE_VALID, READOUT_VALID, FRAME_CENTERED, PHASE_UNLOCKED = 1, 2, 4, 8, 16

_VTS_FIELDS = {
    1: [("frame_number", "<u4"), ("sof_ns", "<u8")],
    2: [("frame_number", "<u4"), ("sof_ns", "<u8"), ("venc_seq", "<u4"), ("venc_pts_us", "<u8")],
}
_VTS_FIELDS[3] = _VTS_FIELDS[2]
_VTS_FIELDS[4] = _VTS_FIELDS[2] + [("exposure_us", "<u4"), ("flags", "<u4"), ("readout_us", "<u4")]
_VTS_FIELDS[5] = _VTS_FIELDS[4] + [("master_offset_ns", "<i8")]


class FormatError(ValueError):
    pass


@dataclass
class Vts:
    version: int
    fps: float
    frames: np.ndarray            # structured array, fields per version (always frame_number, sof_ns)
    sync: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.frames)

    def field(self, name: str, default: float = 0) -> np.ndarray:
        return self.frames[name] if name in self.frames.dtype.names else np.full(self.n, default)


def read_vts(path: str | Path) -> Vts:
    b = Path(path).read_bytes()
    if len(b) < 32 or b[:8] != b"TRIVTS01":
        raise FormatError(f"{Path(path).name}: not a Trinet .vts file")
    version, fps_milli = struct.unpack_from("<II", b, 8)
    if version not in _VTS_FIELDS:
        raise FormatError(f"{Path(path).name}: unsupported .vts version {version}")
    dt = np.dtype(_VTS_FIELDS[version])
    n = (len(b) - 32) // dt.itemsize
    frames = np.frombuffer(b, dt, count=n, offset=32).copy()
    sync = {}
    if version >= 3:
        off, skew, quality, flags = struct.unpack_from("<qiHH", b, 16)
        sync = {"master_clock_offset_ns": off, "clock_skew_ppb": skew, "sync_quality_us": quality, "sync_flags": flags}
    return Vts(version, fps_milli / 1000.0, frames, sync)


@dataclass
class Imu:
    version: int
    rate_hz: float
    t_ns: np.ndarray       # (N,) uint64
    accel: np.ndarray      # (N,3) m/s^2, gravity included, sensor frame
    gyro: np.ndarray       # (N,3) rad/s
    mag: np.ndarray        # (N,3) uT (zeros if absent)
    temp_c: np.ndarray     # (N,)
    header: dict = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.t_ns)


def read_imu(path: str | Path, mmap: bool = True) -> Imu:
    p = Path(path)
    with open(p, "rb") as f:
        head = f.read(64)
    if len(head) < 64 or head[:8] != b"TRIMU001":
        raise FormatError(f"{p.name}: not a Trinet .imu file")
    version, rate, accel_fs, gyro_fs, start_ns, video_start_ns, flags = struct.unpack_from("<IIHHQQI", head, 8)
    size = {1: 44, 2: 76}.get(version, 80)
    fields = [("t", "<u8"), ("accel", "<f4", 3), ("gyro", "<f4", 3), ("mag", "<f4", 3)]
    if size >= 76:
        fields += [("temp", "<f4"), ("quat", "<f4", 4), ("lin", "<f4", 3)]
    if size == 80:
        fields += [("tail", "<f4")]
    dt = np.dtype(fields)
    n = (p.stat().st_size - 64) // size
    raw = np.memmap(p, dt, mode="r", offset=64, shape=(n,)) if mmap and n else np.fromfile(p, dt, offset=64)
    header = {"accel_fs": accel_fs, "gyro_fs": gyro_fs, "start_ns": int(start_ns), "video_start_ns": int(video_start_ns),
              "flags": int(flags), "device_id": head[40:56].hex() if version >= 3 else ""}
    return Imu(version, float(rate), np.asarray(raw["t"]), np.asarray(raw["accel"], float), np.asarray(raw["gyro"], float),
               np.asarray(raw["mag"], float), np.asarray(raw["temp"], float) if size >= 76 else np.zeros(n), header)


def read_tel(path: str | Path) -> np.ndarray:
    """Thermal telemetry records: t_ns, temp_c, cpu_mhz, bitrate_kbps, fps, thermal_state, led."""
    b = Path(path).read_bytes()
    if len(b) < 32 or not b.startswith(b"TRTEL01"):
        raise FormatError(f"{Path(path).name}: not a Trinet .tel file")
    header_size = struct.unpack_from("<I", b, 12)[0] or 32
    dt = np.dtype([("t_ns", "<u8"), ("temp_milli_c", "<i4"), ("cpu_khz", "<u4"), ("bitrate_kbps", "<u4"),
                   ("fps", "<u2"), ("thermal_state", "u1"), ("led", "u1")])
    n = (len(b) - header_size) // dt.itemsize
    return np.frombuffer(b, dt, count=n, offset=header_size).copy()


# ---------------------------------------------------------------- MP4 metadata (TMF)
def _boxes(f, start: int, end: int):
    pos = start
    while pos + 8 <= end:
        f.seek(pos)
        h = f.read(16)
        if len(h) < 8:
            return
        size, kind = struct.unpack(">I4s", h[:8])
        hdr = 8
        if size == 1 and len(h) >= 16:
            size, hdr = struct.unpack(">Q", h[8:16])[0], 16
        elif size == 0:
            size = end - pos
        if size < hdr:
            return
        yield kind, pos + hdr, pos + size
        pos += size


# Per-unit calibration blob ("TBLC" v2, 300 bytes, little-endian, CRC-32 at the end). Layout from
# Panoculon's spec (Trinet-tools trinet_tools/calib_blob.py, MIT): 28-byte header, two 52-byte camera
# blocks (cam0 = left eye), a 164-byte tail (T_cam0_imu, T_cam1_cam0, IMU noise), then the CRC.
_TBLC_HEAD = struct.Struct("<IHH16sB3s")
_TBLC_CAM = struct.Struct("<HHBB2s4f5fff")
_TBLC_TAIL = struct.Struct("<9f3f9f3f4f3f3f3f16s")
TBLC_V2_SIZE = 300


def decode_tblc(blob: bytes) -> dict:
    """A stereo TBLC v2 blob -> a trinet-stereo-calibration/1 dict."""
    import zlib
    if len(blob) != TBLC_V2_SIZE or blob[:4] != b"TBLC":
        raise FormatError("not a 300-byte stereo calibration blob")
    if zlib.crc32(blob[:-4]) & 0xFFFFFFFF != struct.unpack("<I", blob[-4:])[0]:
        raise FormatError("calibration blob fails its checksum")
    _, version, flags, chip, ncams, _ = _TBLC_HEAD.unpack_from(blob, 0)
    if version != 2 or ncams != 2:
        raise FormatError(f"calibration blob version {version} with {ncams} cameras is not a stereo calibration")
    cams = []
    for i in range(2):
        w, h, model, nd, _, fx, fy, cx, cy, d0, d1, d2, d3, d4, ts, rms = _TBLC_CAM.unpack_from(blob, _TBLC_HEAD.size + i * _TBLC_CAM.size)
        cams.append({"intrinsics": {"image_size": [w, h], "model": "equidistant" if model == 1 else "radtan",
                                    "fx": fx, "fy": fy, "cx": cx, "cy": cy, "distortion": [d0, d1, d2, d3, d4][:nd]},
                     "timeshift_cam_imu_s": ts, "reprojection_rms_px": rms})
    tv = _TBLC_TAIL.unpack_from(blob, _TBLC_HEAD.size + 2 * _TBLC_CAM.size)

    def T(R, t):
        return [[R[0], R[1], R[2], t[0]], [R[3], R[4], R[5], t[1]], [R[6], R[7], R[8], t[2]], [0.0, 0.0, 0.0, 1.0]]
    return {"format": "trinet-stereo-calibration/1", "calibration_type": "unit", "chip_id": chip.hex(), "flags": flags,
            "cameras": cams, "T_cam0_imu": T(tv[0:9], tv[9:12]), "T_cam1_cam0": T(tv[12:21], tv[21:24]),
            "imu": {"accel_noise_density": tv[24], "gyro_noise_density": tv[25], "accel_random_walk": tv[26],
                    "gyro_random_walk": tv[27], "rate_hz": tv[36]}}


def mp4_calibration(path: str | Path) -> dict | None:
    """The unit's calibration that Trinet firmware stores in each MP4 ('tmfc' box in moov/udta), or None."""
    p = Path(path)
    try:
        with open(p, "rb") as f:
            for kind, a, b in _boxes(f, 0, p.stat().st_size):
                if kind != b"moov":
                    continue
                for k2, a2, b2 in _boxes(f, a, b):
                    if k2 != b"udta":
                        continue
                    for k3, a3, b3 in _boxes(f, a2, b2):
                        if k3 == b"tmfc" and b3 - a3 <= 4096:
                            f.seek(a3)
                            raw = f.read(b3 - a3)
                            i = raw.find(b"TBLC")
                            if i >= 0 and len(raw) - i >= TBLC_V2_SIZE:
                                return decode_tblc(raw[i:i + TBLC_V2_SIZE])
    except OSError:
        return None
    return None


def mp4_tmf(path: str | Path) -> dict:
    """The TMF JSON ('tmfm' in moov/udta) Trinet firmware writes into each MP4: device, firmware,
    hardware generation, eye, drops... {} if absent. Reads box headers only, so 6 GB files are fine."""
    p = Path(path)
    try:
        with open(p, "rb") as f:
            size = p.stat().st_size
            for kind, a, b in _boxes(f, 0, size):
                if kind != b"moov":
                    continue
                for k2, a2, b2 in _boxes(f, a, b):
                    if k2 != b"udta":
                        continue
                    for k3, a3, b3 in _boxes(f, a2, b2):
                        if k3 == b"tmfm" and b3 - a3 < 4_000_000:
                            f.seek(a3)
                            raw = f.read(b3 - a3)
                            i = raw.find(b"{")
                            if i >= 0:
                                try:
                                    return json.loads(raw[i:raw.rfind(b"}") + 1].decode("utf-8", "replace"))
                                except json.JSONDecodeError:
                                    return {}
    except OSError:
        return {}
    return {}


# ---------------------------------------------------------------- calibration
@dataclass
class StereoCalibration:
    K: tuple[np.ndarray, np.ndarray]        # 3x3 per eye, at `size`
    D: tuple[np.ndarray, np.ndarray]        # (4,) equidistant k1..k4 per eye
    size: tuple[int, int]                   # (w, h) the intrinsics are for
    R: np.ndarray                           # rotation cam0 -> cam1 (from T_cam1_cam0)
    T: np.ndarray                           # translation cam0 -> cam1, metres (about (-0.070, 0, 0))
    T_cam0_imu: np.ndarray                  # 4x4, p_cam0 = T @ p_imu
    timeshift_s: float                      # t_imu = t_cam + timeshift
    readout_s: float                        # rolling-shutter readout (0 = global shutter)
    source: str                             # "unit" | "embedded" | "reference"
    hardware: str = ""
    hardware_version: str = ""
    raw: dict = field(default_factory=dict)

    @property
    def baseline_m(self) -> float:
        return float(np.linalg.norm(self.T))

    def scaled(self, width: int) -> tuple[tuple[np.ndarray, np.ndarray], tuple[int, int]]:
        s = width / self.size[0]
        Ks = []
        for K in self.K:
            k = K.copy()
            k[0, 0] *= s; k[1, 1] *= s; k[0, 2] *= s; k[1, 2] *= s
            Ks.append(k)
        return (Ks[0], Ks[1]), (width, int(round(self.size[1] * s)))

    def to_json(self) -> dict:
        out = dict(self.raw)
        out.setdefault("hardware", self.hardware)
        out.setdefault("hardware_version", self.hardware_version)
        out["robophi"] = {"source": self.source, "baseline_m": self.baseline_m, "timeshift_s": self.timeshift_s,
                          "readout_s": self.readout_s}
        return out


def parse_calibration(data: dict, source: str) -> StereoCalibration:
    if data.get("format", "").startswith("trinet-mono"):
        raise FormatError("this is a single-camera calibration; a stereo take needs trinet-stereo-calibration")
    cams = data.get("cameras")
    if not cams or len(cams) != 2:
        raise FormatError("calibration has no two-camera 'cameras' list")
    Ks, Ds, size = [], [], None
    for c in cams:
        i = c["intrinsics"]
        if i.get("model", "equidistant") != "equidistant":
            raise FormatError(f"unsupported lens model {i.get('model')!r}")
        Ks.append(np.array([[i["fx"], 0, i["cx"]], [0, i["fy"], i["cy"]], [0, 0, 1]], float))
        Ds.append(np.asarray(i["distortion"], float).reshape(4))
        size = tuple(int(v) for v in i["image_size"])
    T10 = np.asarray(data["T_cam1_cam0"], float)
    T0i = np.asarray(data.get("T_cam0_imu", np.eye(4)), float)
    rs = data.get("rolling_shutter") or {}
    return StereoCalibration(
        K=(Ks[0], Ks[1]), D=(Ds[0], Ds[1]), size=size, R=T10[:3, :3].copy(), T=T10[:3, 3].copy(), T_cam0_imu=T0i,
        timeshift_s=float(cams[0].get("timeshift_cam_imu_s", 0.0)), readout_s=float(rs.get("readout_time_s", 0.0)),
        source=source, hardware=data.get("hardware", ""), hardware_version=data.get("hardware_version", ""), raw=data)


def reference_calibration(hardware_version: str) -> StereoCalibration | None:
    files = {"V5": "stereo-rs-V5.json"}
    name = files.get(hardware_version.upper())
    if not name:
        return None
    return parse_calibration(json.loads((CALIB_DIR / name).read_text(encoding="utf-8")), "reference")


def hardware_version(tmf: dict, vts: Vts | None) -> str:
    gen = str(tmf.get("hw_generation", "") or "").lower()
    if gen.startswith("v") and gen[1:].isdigit():
        return gen.upper()
    if vts is not None and "readout_us" in vts.frames.dtype.names and vts.n:
        return "V5" if int(np.median(vts.frames["readout_us"][: min(vts.n, 1000)])) > 0 else "V6"
    return ""
