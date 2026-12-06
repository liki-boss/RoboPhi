"""Stage 8a, MCAP export of a stereo take (JSON messages with jsonschema schemas, Foxglove names where one fits).

Topics: /cam0/image /cam1/image (JPEG, faces blurred), /cam0/calibration /cam1/calibration, /depth (preview),
/imu, /tf_static, /hands3d (foxglove.SceneUpdate, renders in 3D), /robophi/hands3d, /robophi/event,
/robophi/step, /robophi/chunk, /robophi/left_action, /robophi/right_action. All stamped on the take clock (left-video frame index / fps); the camera clock
of the first frame is in the 'trinet' metadata record so camera-clock times can be recovered.
"""
from __future__ import annotations

import base64
import json
from pathlib import Path

import cv2
import numpy as np

from ..privacy import FaceDetector, blur, load_faces
from ..schema import SIDES, EpisodeAnnotation
from .frames import iter_pairs
from .handlanes import action_at, load_lanes
from .hands3d import BONES, MONO, STEREO
from .perceive import pair_range

SCHEMAS = {
    "foxglove.CompressedImage": {"type": "object", "properties": {"timestamp": {"type": "object"}, "frame_id": {"type": "string"},
                                 "data": {"type": "string", "contentEncoding": "base64"}, "format": {"type": "string"}}},
    "foxglove.RawImage": {"type": "object", "properties": {"timestamp": {"type": "object"}, "frame_id": {"type": "string"},
                          "width": {"type": "integer"}, "height": {"type": "integer"}, "encoding": {"type": "string"},
                          "step": {"type": "integer"}, "data": {"type": "string", "contentEncoding": "base64"}}},
    "foxglove.CameraCalibration": {"type": "object"}, "foxglove.FrameTransforms": {"type": "object"},
    "foxglove.SceneUpdate": {"type": "object"}, "robophi.Imu": {"type": "object"}, "robophi.Hands3D": {"type": "object"},
    "robophi.Event": {"type": "object"}, "robophi.Step": {"type": "object"}, "robophi.Chunk": {"type": "object"},
    "robophi.HandAction": {"type": "object"},
}
TOPICS = {"/cam0/image": "foxglove.CompressedImage", "/cam1/image": "foxglove.CompressedImage",
          "/cam0/calibration": "foxglove.CameraCalibration", "/cam1/calibration": "foxglove.CameraCalibration",
          "/depth": "foxglove.RawImage", "/imu": "robophi.Imu", "/tf_static": "foxglove.FrameTransforms",
          "/hands3d": "foxglove.SceneUpdate", "/robophi/hands3d": "robophi.Hands3D", "/robophi/event": "robophi.Event",
          "/robophi/step": "robophi.Step", "/robophi/chunk": "robophi.Chunk",
          "/robophi/left_action": "robophi.HandAction", "/robophi/right_action": "robophi.HandAction"}
SIDE_RGB = {"left": {"r": 0.24, "g": 0.52, "b": 0.96, "a": 1.0}, "right": {"r": 0.96, "g": 0.55, "b": 0.16, "a": 1.0}}


def _stamp(t: float) -> dict:
    t = max(0.0, t)
    return {"sec": int(t), "nsec": int(round((t - int(t)) * 1e9))}


def _ns(t: float) -> int:
    return int(round(max(0.0, t) * 1e9))


def _quat(R: np.ndarray) -> dict:
    w = np.sqrt(max(0.0, 1 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    x = np.sqrt(max(0.0, 1 + R[0, 0] - R[1, 1] - R[2, 2])) / 2 * np.sign(R[2, 1] - R[1, 2] or 1)
    y = np.sqrt(max(0.0, 1 - R[0, 0] + R[1, 1] - R[2, 2])) / 2 * np.sign(R[0, 2] - R[2, 0] or 1)
    z = np.sqrt(max(0.0, 1 - R[0, 0] - R[1, 1] + R[2, 2])) / 2 * np.sign(R[1, 0] - R[0, 1] or 1)
    return {"x": float(x), "y": float(y), "z": float(z), "w": float(w)}


def _tf(parent: str, child: str, T: np.ndarray, t: float) -> dict:
    return {"timestamp": _stamp(t), "parent_frame_id": parent, "child_frame_id": child,
            "translation": {"x": float(T[0, 3]), "y": float(T[1, 3]), "z": float(T[2, 3])}, "rotation": _quat(T[:3, :3])}


def _calib_msg(K: np.ndarray, D: np.ndarray, size: tuple[int, int], frame: str, t: float) -> dict:
    return {"timestamp": _stamp(t), "frame_id": frame, "width": size[0], "height": size[1], "distortion_model": "kannala_brandt",
            "D": [float(x) for x in D], "K": [float(x) for x in K.ravel()], "R": [1, 0, 0, 0, 1, 0, 0, 0, 1],
            "P": [float(K[0, 0]), 0, float(K[0, 2]), 0, 0, float(K[1, 1]), float(K[1, 2]), 0, 0, 0, 1, 0]}


def _scene(t: float, X: dict[str, np.ndarray | None]) -> dict:
    ents = []
    for s, P in X.items():
        if P is None:
            continue
        ok = ~np.isnan(P).any(1)
        pts = [{"position": {"x": float(p[0]), "y": float(p[1]), "z": float(p[2])}, "orientation": {"x": 0, "y": 0, "z": 0, "w": 1},
                "size": {"x": 0.012, "y": 0.012, "z": 0.012}, "color": SIDE_RGB[s]} for p, o in zip(P, ok) if o]
        lines = [{"type": 2, "pose": {"position": {"x": 0, "y": 0, "z": 0}, "orientation": {"x": 0, "y": 0, "z": 0, "w": 1}},
                  "thickness": 0.004, "scale_invariant": False, "color": SIDE_RGB[s],
                  "points": [{"x": float(c), "y": float(d), "z": float(e)} for a, b in BONES if ok[a] and ok[b]
                             for c, d, e in (P[a], P[b])]}]
        ents.append({"timestamp": _stamp(t), "frame_id": "cam0_rect", "id": f"hand_{s}", "lifetime": {"sec": 0, "nsec": 300_000_000},
                     "frame_locked": False, "spheres": pts, "lines": lines})
    return {"deletions": [], "entities": ents}


def export_take_mcap(out: Path, take_id: str, files: dict, sync, cal, params, dest: Path | None = None,
                     image_width: int = 640, progress=None) -> Path:
    from mcap.writer import Writer

    ann = EpisodeAnnotation.model_validate_json((out / "annotation.json").read_text(encoding="utf-8")) if (out / "annotation.json").exists() else None
    ev = json.loads((out / "events.json").read_text(encoding="utf-8")) if (out / "events.json").exists() else {"events": [], "chunks": []}
    chunks = json.loads((out / "chunks.json").read_text(encoding="utf-8"))
    log = [json.loads(x) for x in (out / "router_log.jsonl").read_text(encoding="utf-8").splitlines()] if (out / "router_log.jsonl").exists() else []
    health = json.loads((out / "health.json").read_text(encoding="utf-8")) if (out / "health.json").exists() else {}
    calib_used = json.loads((out / "calibration_used.json").read_text(encoding="utf-8"))
    lanes = load_lanes(out)
    path = (dest or out / "exports") / f"{take_id}.mcap"
    path.parent.mkdir(parents=True, exist_ok=True)
    t0, t1 = chunks["start_s"], chunks["end_s"]
    msgs: list[tuple[int, str, dict]] = []
    (K0, K1), size = cal.scaled(image_width)
    msgs += [(_ns(t0), "/cam0/calibration", _calib_msg(K0, cal.D[0], size, "cam0", t0)),
             (_ns(t0), "/cam1/calibration", _calib_msg(K1, cal.D[1], size, "cam1", t0))]
    T10 = np.eye(4)
    T10[:3, :3], T10[:3, 3] = cal.R, cal.T
    with np.load(out / "hands3d.npz", allow_pickle=False) as z:
        h = {k: z[k] for k in z.files}
    Rrect = np.eye(4)
    Rrect[:3, :3] = h["R1"]
    msgs.append((_ns(t0), "/tf_static", {"transforms": [_tf("cam0", "cam1", np.linalg.inv(T10), t0),
                                                        _tf("cam0", "imu", np.linalg.inv(cal.T_cam0_imu), t0),
                                                        _tf("cam0", "cam0_rect", np.linalg.inv(Rrect), t0)]}))
    for i, t in enumerate(h["t"]):
        X = {}
        rec = {"t": float(t), "frame": int(sync.iL[h["k"][i]]), "task": lanes.get("task", "")}
        st = next((s for s in (ann.segments if ann else []) if s.start_s <= t < s.end_s), None)
        rec["step"] = st.instruction if st else None
        for s in SIDES:
            mode = int(h[f"mode_{s}"][i])
            P = h[f"X_{s}"][i] if mode in (STEREO, MONO) else None
            X[s] = P
            rec[s] = {"mode": ["none", "stereo", "mono", "rejected"][mode],
                      "keypoints_3d_m": np.round(P, 4).tolist() if P is not None else None,
                      "keypoints_2d_left": None if np.isnan(h[f"kpL_{s}"][i][0, 0]) else np.round(h[f"kpL_{s}"][i], 4).tolist(),
                      "keypoints_2d_right": None if np.isnan(h[f"kpR_{s}"][i][0, 0]) else np.round(h[f"kpR_{s}"][i], 4).tolist(),
                      "surface_gap_mm": None if not np.isfinite(h[f"gap_{s}"][i]) else round(float(h[f"gap_{s}"][i]), 1)}
            act = action_at(lanes.get(s, []), float(t))
            rec[s]["action"] = act["action"] if act else None
            rec[s]["action_verb"] = act["verb"] if act else None
            rec[s]["action_object"] = act["object"] if act else None
        msgs.append((_ns(t), "/robophi/hands3d", {"timestamp": _stamp(t), "frame_id": "cam0_rect", **rec}))
        msgs.append((_ns(t), "/hands3d", _scene(t, X)))
    if (out / "depth.npz").exists():
        with np.load(out / "depth.npz", allow_pickle=False) as z:
            for t, img in zip(z["t"], z["preview"]):
                msgs.append((_ns(t), "/depth", {"timestamp": _stamp(t), "frame_id": "cam0_rect", "width": int(img.shape[1]),
                                                "height": int(img.shape[0]), "encoding": "16UC1", "step": int(img.shape[1] * 2),
                                                "data": base64.b64encode(img.astype("<u2").tobytes()).decode()}))
    if (out / "imu.npz").exists():
        with np.load(out / "imu.npz", allow_pickle=False) as z:
            for t, a, g, m in zip(z["t"], z["accel"], z["gyro"], z["mag"]):
                if t0 - 0.5 <= t <= t1 + 0.5:
                    msgs.append((_ns(t), "/imu", {"timestamp": _stamp(t), "frame_id": "imu", "accel_ms2": [round(float(x), 5) for x in a],
                                                  "gyro_rad_s": [round(float(x), 6) for x in g], "mag_uT": [round(float(x), 3) for x in m]}))
    for e in ev["events"]:
        msgs.append((_ns(e["t_s"]), "/robophi/event", e))
    for c in log:
        msgs.append((_ns(c["start_s"]), "/robophi/chunk", c))
    for s in SIDES:
        for x in lanes.get(s, []):
            msgs.append((_ns(x["start_s"]), f"/robophi/{s}_action", {"timestamp": _stamp(x["start_s"]), **x}))
    if ann is not None:
        for s in ann.segments:
            msgs.append((_ns(s.start_s), "/robophi/step", {"segment_id": s.segment_id, "instruction": s.instruction,
                         "start_s": s.start_s, "end_s": s.end_s, "start_frame": s.start_frame, "end_frame": s.end_frame,
                         "needs_review": s.needs_review, "confidence": s.confidence,
                         "hands": [x.model_dump() for x in s.hand_actions], "checks": [c.model_dump() for c in s.checks]}))
    # images, faces blurred: left from the face track, right checked frame by frame
    faces = load_faces(out)
    det = FaceDetector()
    lo, hi = pair_range(sync, t0, t1)
    step = max(1, int(round(sync.fps / min(params.target_fps, sync.fps))))
    total = max(1, -(-(hi - lo) // step))      # frames lo, lo+step, ... < hi
    for n, (k, left, right, analysed) in enumerate(x for x in iter_pairs(files, sync.iL, sync.iR, lo, hi, image_width, step) if x[3]):
        t = float(sync.t[k])
        for topic, img, boxes in (("/cam0/image", left, faces.boxes_at(t) if faces is not None else det.detect(left)[0]),
                                  ("/cam1/image", right, det.detect(right)[0])):
            if img is None:
                continue
            ok, buf = cv2.imencode(".jpg", blur(img, boxes), [cv2.IMWRITE_JPEG_QUALITY, params.jpeg_quality])
            if ok:
                msgs.append((_ns(t), topic, {"timestamp": _stamp(t), "frame_id": topic.split("/")[1], "format": "jpeg",
                                             "data": base64.b64encode(buf.tobytes()).decode()}))
        if progress:
            progress(n + 1, total)
    with path.open("wb") as f:
        w = Writer(f)
        w.start(profile="", library="robophi-stereo")
        chans = {}
        for topic, schema in TOPICS.items():
            sid = w.register_schema(name=schema, encoding="jsonschema", data=json.dumps(SCHEMAS[schema]).encode())
            chans[topic] = w.register_channel(topic=topic, message_encoding="json", schema_id=sid)
        w.add_metadata("trinet", {"take": take_id, "hardware": cal.hardware, "hardware_version": cal.hardware_version,
                                  "first_frame_camera_clock_ns": str(int(sync.sof_ns[0])), "fps": str(sync.fps),
                                  "clock": "take time = left video frame index / fps",
                                  "calibration_source": cal.source, "health": health.get("status", "")})
        w.add_metadata("robophi_calibration", {"json": json.dumps(calib_used)})
        for seq, (ns, topic, msg) in enumerate(sorted(msgs, key=lambda m: m[0])):
            w.add_message(channel_id=chans[topic], log_time=ns, publish_time=ns,
                          data=json.dumps(msg, default=lambda o: None).encode(), sequence=seq)
        w.finish()
    return path
