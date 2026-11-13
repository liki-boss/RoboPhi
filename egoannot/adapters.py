"""Converters from vendor hand-tracking files to the layout the `precomputed` backend reads.

Assetzen "Stereo Egocentric with Hand Tracking" (iPhone capture app, Apple Vision hand pose):
  hands.json = {"frames": [{timestamp, left_hand?, right_hand?, interactions, objects}, ...]}
  * frames are the session's 60-second recording chunks concatenated; `timestamp` restarts
    at 0 in every chunk, so session time = chunk offset + timestamp
  * frames inside a chunk are slightly out of order, and a few carry timestamps far past
    the chunk length; those cannot be placed and are dropped
  * landmarks_2d are pixels in the full-resolution image; landmarks_3d are all zero
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def assetzen_hands_to_jsonl(session_dir: str | Path, out_path: str | Path, clip_id: str,
                            max_seconds: float = 0.0, min_landmark_conf: float = 0.3) -> dict:
    session_dir = Path(session_dir)
    frames = json.loads((session_dir / "hands.json").read_text(encoding="utf-8"))["frames"]
    meta_path = session_dir / "metadata.json"
    chunk_len = [c["duration"] for c in json.loads(meta_path.read_text(encoding="utf-8")).get("chunks", [])] \
        if meta_path.exists() else []
    intr = json.loads((session_dir / "camera_intrinsics.json").read_text(encoding="utf-8"))
    size = np.array([intr["image_width"], intr["image_height"]], dtype=float)

    ts = [float(f["timestamp"]) for f in frames]
    starts = [0] + [i for i in range(1, len(ts)) if ts[i] < ts[i - 1] - 1.0]  # a drop of >1 s = next chunk
    rows, stats = [], {"frames": len(frames), "chunks_in_file": len(starts), "chunks_in_metadata": len(chunk_len),
                       "dropped_bad_timestamp": 0, "dropped_low_confidence": 0, "left": 0, "right": 0}
    offset = 0.0
    for k, a in enumerate(starts):
        b = starts[k + 1] if k + 1 < len(starts) else len(frames)
        length = chunk_len[k] if k < len(chunk_len) else 60.0
        for f in frames[a:b]:
            t = float(f["timestamp"])
            if t < -0.05 or t > length + 0.1:
                stats["dropped_bad_timestamp"] += 1
                continue
            t_s = offset + max(t, 0.0)
            if max_seconds and t_s > max_seconds:
                continue
            row = {"clip_id": clip_id, "t_s": round(t_s, 4)}
            for side in ("left", "right"):
                h = f.get(f"{side}_hand")
                if not h:
                    continue
                conf = np.array(h.get("landmark_confidences", []), dtype=float)
                kp = np.array(h.get("landmarks_2d", []), dtype=float)
                if kp.shape != (21, 2) or conf.shape != (21,):
                    continue
                if float(conf.mean()) < min_landmark_conf:
                    stats["dropped_low_confidence"] += 1
                    continue
                row[f"{side}_keypoints_2d"] = (kp / size).round(5).tolist()
                row[f"{side}_confidence"] = round(float(conf.mean()), 4)
                stats[side] += 1
            if len(row) > 2:
                rows.append(row)
        offset += length
    rows.sort(key=lambda r: r["t_s"])
    Path(out_path).write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    stats["rows_written"] = len(rows)
    return stats
