"""Cut a short demo take out of a full Trinet Stereo take, so the pipeline can be run without the original
(Sample 7's videos are 6 GB per eye).

    python scripts/make_demo_take.py samples_stereo/sample_07 samples_stereo/demo --start 20 --seconds 25

What it writes, in the take's own formats so ingest/sync read it like any recording:
  take####_L.mp4 / _R.mp4   frames [start, start+seconds) of each eye, re-encoded H.264 (CRF 17), no audio or metadata
  take####_L.vts / _R.vts   the same frames' rows (header copied; one row per encoded frame, so row i = video frame i)
  take####.imu / .tel       samples from 1 s before the first frame to 1 s after the last (header copied)
  calibration.json          the unit's calibration, read from the original MP4 (re-encoding drops the box that held it)
  info.json                 what was cut from where

Frame selection is by index in each eye's video, which matches each eye's .vts row, so pairing by .vts frame number
(what sync does) is unchanged. Needs ffmpeg on PATH (the Docker image has it).
"""
from __future__ import annotations

import argparse
import json
import re
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from egoannot.stereo.trinet import _VTS_FIELDS, mp4_calibration, read_vts  # noqa: E402


def find(src: Path, pattern: str) -> Path:
    hits = sorted(p for p in src.iterdir() if re.fullmatch(pattern, p.name, re.I))
    if not hits:
        raise SystemExit(f"{src}: no file matching {pattern}")
    return hits[0]


def cut_video(src: Path, dst: Path, a: int, b: int, crf: int) -> None:
    cmd = ["ffmpeg", "-v", "error", "-y", "-i", str(src),
           "-vf", f"trim=start_frame={a}:end_frame={b},setpts=PTS-STARTPTS",
           "-an", "-map_metadata", "-1", "-c:v", "libx264", "-preset", "slow", "-crf", str(crf),
           "-pix_fmt", "yuv420p", "-fps_mode", "passthrough", "-movflags", "+faststart", str(dst)]
    subprocess.run(cmd, check=True)
    n = int(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets",
                            "-show_entries", "stream=nb_read_packets", "-of", "csv=p=0", str(dst)],
                           check=True, capture_output=True, text=True).stdout.strip())
    if n != b - a:
        raise SystemExit(f"{dst.name}: wrote {n} frames, expected {b - a}")


def cut_vts(src: Path, dst: Path, a: int, b: int) -> tuple[int, int]:
    raw = src.read_bytes()
    version = struct.unpack_from("<I", raw, 8)[0]
    size = np.dtype(_VTS_FIELDS[version]).itemsize
    body = raw[32 + a * size: 32 + b * size]
    if len(body) != (b - a) * size:
        raise SystemExit(f"{src.name}: has fewer than {b} rows")
    dst.write_bytes(raw[:32] + body)
    v = read_vts(dst)
    return int(v.frames["sof_ns"][0]), int(v.frames["sof_ns"][-1])


def cut_records(src: Path, dst: Path, header: int, size: int, lo_ns: int, hi_ns: int) -> int:
    """Copy the header and the fixed-size records whose leading u64 time is in [lo_ns, hi_ns]."""
    raw = src.read_bytes()
    keep = bytearray(raw[:header])
    n = 0
    for off in range(header, len(raw) - size + 1, size):
        t = struct.unpack_from("<Q", raw, off)[0]
        if lo_ns <= t <= hi_ns:
            keep += raw[off: off + size]
            n += 1
        elif t > hi_ns:
            break
    dst.write_bytes(bytes(keep))
    return n


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--start", type=float, default=20.0, help="seconds from the start of the take")
    ap.add_argument("--seconds", type=float, default=25.0)
    ap.add_argument("--crf", type=int, default=17)
    a = ap.parse_args()
    if not shutil.which("ffmpeg"):
        raise SystemExit("ffmpeg is not on PATH")

    vL, vR = find(a.src, r"take\d+_L.*\.mp4"), find(a.src, r"take\d+_R.*\.mp4")
    take = re.match(r"(take\d+)", vL.name, re.I).group(1)
    tL, tR = find(a.src, rf"{take}_L\.vts"), find(a.src, rf"{take}_R\.vts")
    fps = read_vts(tL).fps
    f0, f1 = int(round(a.start * fps)), int(round((a.start + a.seconds) * fps))
    a.dst.mkdir(parents=True, exist_ok=True)

    cal = mp4_calibration(vL)
    if cal is None:
        raise SystemExit(f"{vL.name}: no unit calibration in the file; this script needs one")
    (a.dst / "calibration.json").write_text(json.dumps(cal, indent=1), encoding="utf-8")

    span = []
    for eye, vid, vts in (("L", vL, tL), ("R", vR, tR)):
        span.append(cut_vts(vts, a.dst / f"{take}_{eye}.vts", f0, f1))
        print(f"{eye}: cutting frames {f0}-{f1 - 1} of {vid.name}")
        cut_video(vid, a.dst / f"{take}_{eye}.mp4", f0, f1, a.crf)
    lo, hi = min(s[0] for s in span) - 1_000_000_000, max(s[1] for s in span) + 1_000_000_000

    counts = {}
    imu = a.src / f"{take}.imu"
    if imu.exists():
        version = struct.unpack_from("<I", imu.read_bytes()[:12], 8)[0]
        counts["imu_samples"] = cut_records(imu, a.dst / imu.name, 64, {1: 44, 2: 76}.get(version, 80), lo, hi)
    tel = a.src / f"{take}.tel"
    if tel.exists():
        head = struct.unpack_from("<I", tel.read_bytes()[:16], 12)[0] or 32
        counts["tel_records"] = cut_records(tel, a.dst / tel.name, head, 24, lo, hi)

    src_info = {}
    if (a.src / "info.json").exists():
        src_info = json.loads((a.src / "info.json").read_text(encoding="utf-8"))
    info = {"recording": f"demo cut of {src_info.get('recording', a.src.name)}", "task": src_info.get("task", ""),
            "cut": {"source_take": take, "start_s": a.start, "seconds": a.seconds, "frames": [f0, f1], "fps": fps,
                    "video": f"re-encoded H.264 CRF {a.crf}", **counts},
            "calibration": "the unit's own, copied from the original MP4 into calibration.json"}
    (a.dst / "info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print(json.dumps(info["cut"]))
    return 0


if __name__ == "__main__":
    sys.exit(main())
