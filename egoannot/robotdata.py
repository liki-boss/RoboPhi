"""Robot-learning exports: a LeRobot dataset and MCAP files.

Both read the steps as reviewed (see review.py) and blur faces in every frame they write.

LeRobot (v2.1 layout: meta/info.json, meta/*.jsonl, data/chunk-000/episode_*.parquet,
videos/chunk-000/observation.images.head/episode_*.mp4). One LeRobot episode per episode that is
"ready" (or every episode, with include="all"). Per frame, at the analysis rate:
  observation.state  both hands (wrist x/y in the image, 21 keypoints in 3D around the hand in metres,
                     finger opening), the head's pose from the 3D map (map units; zero when not located)
                     and validity flags for each
  action             the next frame's state: a human demonstration has no robot command, so the
                     target is where the hands and head go next
  task_index         the episode's task; subtask_index the step (meta/subtasks.jsonl, an extension)

MCAP (one file per clip, for Foxglove and ROS 2 tools): hands, head pose (foxglove.PoseInFrame),
steps, hand events, episodes and face-blurred frames (foxglove.CompressedImage), all stamped on the
video file's own clock so they line up with the original recording.
"""
from __future__ import annotations

import base64
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .export import frame_rows, load_annotations
from .privacy import blur, find_faces
from .review import apply_review, hierarchy, load_review
from .schema import SIDES
from .video import frame_times, iter_frames_at, video_time

STATE_NAMES = ([f"{s}_wrist_{c}" for s in SIDES for c in "xy"]
               + [f"{s}_kp{j}_{c}" for s in SIDES for j in range(21) for c in "xyz"]
               + [f"{s}_aperture" for s in SIDES]
               + ["head_x", "head_y", "head_z", "head_qx", "head_qy", "head_qz", "head_qw"]
               + ["left_visible", "right_visible", "head_located"])


def _resolve_video(a, out_dir: Path):
    p = Path(a.meta.path)
    if not p.is_absolute() and not p.exists() and (out_dir.parent / p).exists():
        p = out_dir.parent / p
    return a.meta.model_copy(update={"path": str(p)}) if p.exists() else None


def _perception(npz: Path) -> dict:
    with np.load(npz, allow_pickle=False) as z:
        return {k: z[k] for k in z.files if k == "t" or k.startswith(("kp_", "kp3d_"))}


def _state(row: dict, z: dict, i: int) -> list[float]:
    """One frame's state vector, in STATE_NAMES order; missing values are 0 with a validity flag."""
    v: list[float] = []
    f = lambda x: 0.0 if x is None or not np.isfinite(x) else float(x)  # noqa: E731
    for s in SIDES:
        kp = z[f"kp_{s}"][i]
        v += [f(kp[0, 0]), f(kp[0, 1])]
    for s in SIDES:
        k3 = z.get(f"kp3d_{s}")
        pts = k3[i] if k3 is not None else np.full((21, 3), np.nan)
        v += [f(x) for x in pts.reshape(-1)]
    v += [f(row.get(f"{s}_aperture")) for s in SIDES]
    v += [f(row.get(k)) for k in ("cam_x", "cam_y", "cam_z", "cam_qx", "cam_qy", "cam_qz")]
    v += [f(row.get("cam_qw")) if row.get("slam_located") else 1.0]
    v += [float(bool(row.get("left_visible"))), float(bool(row.get("right_visible"))), float(bool(row.get("slam_located")))]
    return v


def _stats(arr: np.ndarray) -> dict:
    return {"min": arr.min(0).tolist(), "max": arr.max(0).tolist(), "mean": arr.mean(0).tolist(),
            "std": arr.std(0).tolist(), "count": [int(len(arr))]}


def export_lerobot(out_dir: str | Path, dest: str | Path | None = None, include: str = "ready", width: int = 640,
                   name: str = "robophi_egocentric", progress=None) -> dict:
    """Write a LeRobot v2.1 dataset of the clips' episodes; returns a summary (and zips it)."""
    out_dir = Path(out_dir)
    root = (Path(dest) if dest else out_dir / "annotations") / "lerobot" / name
    if root.exists():
        shutil.rmtree(root)
    for sub in ("meta", "data/chunk-000", "videos/chunk-000/observation.images.head"):
        (root / sub).mkdir(parents=True, exist_ok=True)
    tasks: dict[str, int] = {}
    subtasks: dict[str, int] = {}
    episodes_meta, stats_meta = [], []
    ep_index, frame_index_global, fps_out, size = 0, 0, None, None
    skipped = []
    anns = load_annotations(out_dir)
    for a in anns:
        cid = a.meta.clip_id
        clip_dir = out_dir / cid
        meta = _resolve_video(a, out_dir)
        if meta is None or not (clip_dir / "perception.npz").exists():
            skipped.append(f"{cid}: video or measurements missing")
            continue
        rv = load_review(clip_dir)
        segs = apply_review(a, rv)
        hier = hierarchy(a, segs, rv)
        episode_of = {sid: e["id"] for e in hier["episodes"] for sid in e["steps"]}
        rows = frame_rows(a, clip_dir / "perception.npz", segs, episode_of)
        z = _perception(clip_dir / "perception.npz")
        ft = frame_times(meta, clip_dir)
        faces = find_faces(meta, clip_dir)
        fps = float(meta.analysis_fps)
        fps_out = fps_out or fps
        chosen = [e for e in hier["episodes"] if include == "all" or e["status"] == "ready"]
        skipped += [f"{cid}/{e['id']}: {e['status']} ({'; '.join(e['reasons'])})" for e in hier["episodes"] if e not in chosen]
        for e in chosen:
            idx = [i for i, r in enumerate(rows) if e["start_s"] <= r["t_s"] < e["end_s"]]
            if len(idx) < 2:
                continue
            states = np.asarray([_state(rows[i], z, i) for i in idx], dtype=np.float32)
            actions = np.vstack([states[1:], states[-1:]])
            task_i = tasks.setdefault(e["task"], len(tasks))
            sub = [subtasks.setdefault(rows[i]["instruction"] or "", len(subtasks)) for i in idx]
            n = len(idx)
            df = pd.DataFrame({
                "observation.state": list(states), "action": list(actions),
                "timestamp": (np.arange(n) / fps).astype(np.float32), "frame_index": np.arange(n, dtype=np.int64),
                "episode_index": np.full(n, ep_index, np.int64), "index": np.arange(frame_index_global, frame_index_global + n, dtype=np.int64),
                "task_index": np.full(n, task_i, np.int64), "subtask_index": np.asarray(sub, np.int64),
                "observation.video_time": np.asarray([video_time(ft, rows[i]["t_s"], a.meta.fps) for i in idx], np.float32),
            })
            df.to_parquet(root / f"data/chunk-000/episode_{ep_index:06d}.parquet", index=False)
            # the episode's video: the same analysed frames, faces blurred
            vid_path = root / f"videos/chunk-000/observation.images.head/episode_{ep_index:06d}.mp4"
            frames_idx = [rows[i]["frame"] for i in idx]
            writer, pix = None, []
            for n_done, (fi, frame) in enumerate(iter_frames_at(meta, frames_idx, width)):
                frame = blur(frame, faces.boxes_at(fi / a.meta.fps))
                if writer is None:
                    size = (frame.shape[1], frame.shape[0])
                    writer = cv2.VideoWriter(str(vid_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
                writer.write(frame)
                if n_done % 10 == 0:
                    pix.append(cv2.resize(frame, (32, 18)).reshape(-1, 3)[:, ::-1] / 255.0)
                if progress is not None:
                    progress("Writing LeRobot episodes", n_done, len(frames_idx))
            if writer is not None:
                writer.release()
            px = np.concatenate(pix) if pix else np.zeros((1, 3))
            img_stats = {k: [[[float(x)]] for x in v] for k, v in
                         {"min": px.min(0), "max": px.max(0), "mean": px.mean(0), "std": px.std(0)}.items()}
            img_stats["count"] = [int(len(px))]
            episodes_meta.append({"episode_index": ep_index, "tasks": [e["task"]], "length": n,
                                  "robophi": {"clip_id": cid, "episode_id": e["id"], "start_s": e["start_s"], "end_s": e["end_s"], "status": e["status"]}})
            stats_meta.append({"episode_index": ep_index, "stats": {
                "observation.state": _stats(states), "action": _stats(actions), "observation.images.head": img_stats,
                "timestamp": _stats(df["timestamp"].to_numpy()[:, None]), "frame_index": _stats(df["frame_index"].to_numpy()[:, None].astype(float)),
                "episode_index": _stats(df["episode_index"].to_numpy()[:, None].astype(float)), "index": _stats(df["index"].to_numpy()[:, None].astype(float)),
                "task_index": _stats(df["task_index"].to_numpy()[:, None].astype(float))}})
            ep_index += 1
            frame_index_global += n
    w, h = size or (width, round(width * 9 / 16))
    info = {
        "codebase_version": "v2.1", "robot_type": "human_egocentric", "total_episodes": ep_index, "total_frames": frame_index_global,
        "total_tasks": len(tasks), "total_videos": ep_index, "total_chunks": 1, "chunks_size": 1000, "fps": fps_out or 30.0,
        "splits": {"train": f"0:{ep_index}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": {
            "observation.images.head": {"dtype": "video", "shape": [h, w, 3], "names": ["height", "width", "channels"],
                                        "info": {"video.height": h, "video.width": w, "video.codec": "mpeg4", "video.pix_fmt": "yuv420p",
                                                 "video.is_depth_map": False, "video.fps": fps_out or 30.0, "video.channels": 3, "has_audio": False}},
            "observation.state": {"dtype": "float32", "shape": [len(STATE_NAMES)], "names": STATE_NAMES},
            "action": {"dtype": "float32", "shape": [len(STATE_NAMES)], "names": STATE_NAMES},
            "observation.video_time": {"dtype": "float32", "shape": [1], "names": None},
            "timestamp": {"dtype": "float32", "shape": [1], "names": None},
            "frame_index": {"dtype": "int64", "shape": [1], "names": None},
            "episode_index": {"dtype": "int64", "shape": [1], "names": None},
            "index": {"dtype": "int64", "shape": [1], "names": None},
            "task_index": {"dtype": "int64", "shape": [1], "names": None},
            "subtask_index": {"dtype": "int64", "shape": [1], "names": None},
        },
    }
    (root / "meta/info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")
    jl = lambda path, items: path.write_text("".join(json.dumps(x, ensure_ascii=False) + "\n" for x in items), encoding="utf-8")  # noqa: E731
    jl(root / "meta/tasks.jsonl", [{"task_index": i, "task": t} for t, i in tasks.items()])
    jl(root / "meta/subtasks.jsonl", [{"subtask_index": i, "subtask": t} for t, i in subtasks.items()])
    jl(root / "meta/episodes.jsonl", episodes_meta)
    jl(root / "meta/episodes_stats.jsonl", stats_meta)
    (root / "README.md").write_text(
        f"# {name}\n\nEgocentric human demonstrations exported by Robo Phi (LeRobot v2.1 layout).\n\n"
        "- `observation.state` / `action`: see `meta/info.json` for the names. `action` is the next frame's state.\n"
        "- Head pose comes from monocular SLAM, in map units unless a metric scale was found; zero with `head_located` = 0 when lost.\n"
        "- Hand 3D keypoints are relative to the hand (metres), not to the camera.\n"
        "- Faces are blurred in every video frame. Steps are the reviewed ones; rejected steps are left out.\n", encoding="utf-8")
    archive = shutil.make_archive(str(root.parent / name), "zip", root.parent, name)
    return {"episodes": ep_index, "frames": frame_index_global, "tasks": len(tasks), "path": str(root),
            "zip": archive, "skipped": skipped}


def _ns(t: float) -> int:
    return int(round(max(t, 0.0) * 1e9))


def _stamp(t: float) -> dict:
    return {"sec": int(t), "nsec": int(round((t - int(t)) * 1e9))}


SCHEMAS = {
    "foxglove.CompressedImage": {"type": "object", "properties": {
        "timestamp": {"type": "object", "properties": {"sec": {"type": "integer"}, "nsec": {"type": "integer"}}},
        "frame_id": {"type": "string"}, "data": {"type": "string", "contentEncoding": "base64"}, "format": {"type": "string"}}},
    "foxglove.PoseInFrame": {"type": "object", "properties": {
        "timestamp": {"type": "object", "properties": {"sec": {"type": "integer"}, "nsec": {"type": "integer"}}},
        "frame_id": {"type": "string"}, "pose": {"type": "object", "properties": {
            "position": {"type": "object", "properties": {"x": {"type": "number"}, "y": {"type": "number"}, "z": {"type": "number"}}},
            "orientation": {"type": "object", "properties": {"x": {"type": "number"}, "y": {"type": "number"}, "z": {"type": "number"}, "w": {"type": "number"}}}}}}},
    "robophi.Hands": {"type": "object"}, "robophi.Step": {"type": "object"}, "robophi.Event": {"type": "object"}, "robophi.Episode": {"type": "object"},
}


def export_mcap(out_dir: str | Path, clip: str, dest: str | Path | None = None, image_fps: float = 5.0, width: int = 640,
                progress=None) -> Path:
    """One MCAP file for a clip, on the video file's own clock."""
    from mcap.writer import Writer

    out_dir = Path(out_dir)
    a = next(x for x in load_annotations(out_dir) if x.meta.clip_id == clip)
    clip_dir = out_dir / clip
    meta = _resolve_video(a, out_dir)
    path = (Path(dest) if dest else out_dir / "annotations" / "mcap") / f"{clip}.mcap"
    path.parent.mkdir(parents=True, exist_ok=True)
    rv = load_review(clip_dir)
    segs = apply_review(a, rv)
    hier = hierarchy(a, segs, rv)
    episode_of = {sid: e["id"] for e in hier["episodes"] for sid in e["steps"]}
    ft = frame_times(meta, clip_dir) if meta else None
    vt = lambda t: video_time(ft, t, a.meta.fps)  # noqa: E731
    msgs: list[tuple[int, str, dict]] = []
    if (clip_dir / "perception.npz").exists():
        rows = frame_rows(a, clip_dir / "perception.npz", segs, episode_of)
        z = _perception(clip_dir / "perception.npz")
        for i, r in enumerate(rows):
            t = vt(r["t_s"])
            hands = {"timestamp": _stamp(t), "pipeline_t": r["t_s"], "step": r["segment_id"], "episode": r["episode_id"]}
            for s in SIDES:
                kp = z[f"kp_{s}"][i]
                seen = not np.isnan(kp[0, 0])
                k3 = z.get(f"kp3d_{s}")
                hands[s] = {"visible": bool(r[f"{s}_visible"]), "interpolated": bool(r[f"{s}_interpolated"]),
                            "keypoints_2d": np.round(kp, 4).tolist() if seen else None,
                            "keypoints_3d": np.round(k3[i], 4).tolist() if k3 is not None and seen and not np.isnan(k3[i]).any() else None,
                            "aperture": r[f"{s}_aperture"]}
            msgs.append((_ns(t), "/robophi/hands", hands))
            if r.get("slam_located"):
                msgs.append((_ns(t), "/robophi/head_pose", {"timestamp": _stamp(t), "frame_id": f"map_{r['slam_segment']}", "pose": {
                    "position": {"x": r["cam_x"], "y": r["cam_y"], "z": r["cam_z"]},
                    "orientation": {"x": r["cam_qx"], "y": r["cam_qy"], "z": r["cam_qz"], "w": r["cam_qw"]}}}))
    for s in segs:
        msgs.append((_ns(vt(s.start_s)), "/robophi/step", {"segment_id": s.segment_id, "episode": episode_of.get(s.segment_id),
                     "instruction": s.instruction, "start_s": vt(s.start_s), "end_s": vt(s.end_s), "needs_review": s.needs_review,
                     "confidence": s.confidence, "hands": [h.model_dump() for h in s.hand_actions]}))
    for c in a.candidates:
        msgs.append((_ns(vt(c.t_s)), "/robophi/event", {"id": c.id, "kind": c.kind, "hand": c.hand, "t": vt(c.t_s)}))
    for e in hier["episodes"]:
        msgs.append((_ns(vt(e["start_s"])), "/robophi/episode", {**e, "start_s": vt(e["start_s"]), "end_s": vt(e["end_s"])}))
    if meta is not None:
        faces = find_faces(meta, clip_dir)
        step = max(1, int(round(a.meta.fps / image_fps)))
        idx = list(range(0, a.meta.n_frames, step))
        for n, (fi, frame) in enumerate(iter_frames_at(meta, idx, width)):
            t = fi / a.meta.fps
            ok, buf = cv2.imencode(".jpg", blur(frame, faces.boxes_at(t)), [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                msgs.append((_ns(vt(t)), "/camera/head/compressed", {"timestamp": _stamp(vt(t)), "frame_id": "head",
                             "format": "jpeg", "data": base64.b64encode(buf.tobytes()).decode()}))
            if progress is not None:
                progress("Writing the MCAP file", n, len(idx))
    topics = {"/robophi/hands": "robophi.Hands", "/robophi/head_pose": "foxglove.PoseInFrame", "/robophi/step": "robophi.Step",
              "/robophi/event": "robophi.Event", "/robophi/episode": "robophi.Episode", "/camera/head/compressed": "foxglove.CompressedImage"}
    with path.open("wb") as f:
        w = Writer(f)
        w.start(profile="", library="robophi")
        chans = {}
        for topic, schema in topics.items():
            sid = w.register_schema(name=schema, encoding="jsonschema", data=json.dumps(SCHEMAS[schema]).encode())
            chans[topic] = w.register_channel(topic=topic, message_encoding="json", schema_id=sid)
        for seq, (ns, topic, msg) in enumerate(sorted(msgs, key=lambda m: m[0])):
            data = json.dumps(msg, default=lambda o: None).encode()
            w.add_message(channel_id=chans[topic], log_time=ns, publish_time=ns, data=data, sequence=seq)
        w.finish()
    return path
