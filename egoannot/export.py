"""Dataset-level export. Tables follow the public xPhi-Ego-100 annotation layout
(unusable / actions / scene / hands) so buyers used to that format can read ours,
with our extra columns (slots, per-hand actions, confidence, review flag) alongside.
`frames` is our own: one row per analysed frame saying which step it belongs to, what each
hand is doing and what was measured, for buyers who train frame by frame.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .config import EventsConfig
from .events import hand_signals
from .qc import unusable_mask
from .schema import SIDES, EpisodeAnnotation
from .review import apply_review, hierarchy, load_review
from .video import frame_times, video_time


def load_annotations(out_dir: str | Path) -> list[EpisodeAnnotation]:
    return [EpisodeAnnotation.model_validate_json(p.read_text(encoding="utf-8"))
            for p in sorted(Path(out_dir).glob("*/annotation.json"))]


def frame_rows(a: EpisodeAnnotation, npz: Path, segments=None, episode_of: dict | None = None) -> list[dict]:
    """One row per analysed frame: its step, each hand's action, and the measurements behind them.
    `segments` are the steps to use (the reviewed ones); the annotation's own steps by default."""
    segments = a.segments if segments is None else segments
    episode_of = episode_of or {}
    from .pipeline import load_perception  # here to avoid a circular import

    tracks, stats, _, _ = load_perception(npz)
    t = tracks.t
    if len(t) == 0:
        return []
    ego = stats.egomotion()
    sig = hand_signals(tracks, ego, a.meta.width / a.meta.height, EventsConfig())
    bad = unusable_mask(t, a.unusable)
    idx = np.rint(t * a.meta.fps).astype(int)
    seg_of = np.full(len(t), -1)
    for k, s in enumerate(segments):
        end = s.end_frame if s.end_frame >= 0 else int(round(s.end_s * a.meta.fps))
        start = s.start_frame if s.start_frame >= 0 else int(round(s.start_s * a.meta.fps))
        seg_of[(idx >= start) & (idx < end)] = k
    num = lambda v: None if np.isnan(v) else round(float(v), 4)  # noqa: E731
    rows = []
    for i in range(len(t)):
        s = segments[seg_of[i]] if seg_of[i] >= 0 else None
        verbs = {h.side: h.verb for h in s.hand_actions} if s else {}
        row = {"clip_id": a.meta.clip_id, "frame": int(idx[i]), "t_s": round(float(t[i]), 4), "usable": not bool(bad[i]),
               "segment_id": s.segment_id if s else None, "episode_id": episode_of.get(s.segment_id) if s else None,
               "instruction": s.instruction if s else None,
               "confidence": s.confidence if s else None, "needs_review": s.needs_review if s else None,
               "camera_speed": round(float(ego.speed[i]), 4)}
        for side in SIDES:
            seen = bool(tracks.visible(side)[i])
            row[f"{side}_verb"] = verbs.get(side) if s else None
            row[f"{side}_visible"] = seen
            row[f"{side}_interpolated"] = bool(tracks.interp[side][i])
            row[f"{side}_aperture"] = num(sig[side].aperture[i])
            row[f"{side}_speed"] = num(sig[side].speed[i])
        rows.append(row)
    _add_slam_columns(rows, a, npz.parent)
    return rows


def _add_slam_columns(rows: list[dict], a: EpisodeAnnotation, clip_dir: Path) -> None:
    """Camera pose and wrist positions from SLAM, for each frame the SLAM pass located (nearest within half a
    SLAM frame); empty where there is no SLAM result or the frame was not located."""
    from .slam import LOST, _quat, load_slam

    res = load_slam(clip_dir)
    keys = ["slam_segment", "slam_units", "cam_x", "cam_y", "cam_z", "cam_qx", "cam_qy", "cam_qz", "cam_qw"] + \
        [f"{s}_wrist_{c}" for s in SIDES for c in "xyz"]
    if res is None or not len(res["t"]):
        return
    st, half = res["t"], 0.5 / max(res["stats"].get("fps", 10.0), 1e-6)
    r3 = lambda v: None if not np.isfinite(v) else round(float(v), 5)  # noqa: E731
    for row in rows:
        j = int(np.argmin(np.abs(st - row["t_s"])))
        located = abs(st[j] - row["t_s"]) <= half + 1e-6 and res["status"][j] != LOST
        row["slam_located"] = bool(located)
        if not located:
            row.update(dict.fromkeys(keys))
            continue
        T = res["pose"][j]
        q = _quat(T[:3, :3])
        g = int(res["segment"][j])
        row["slam_units"] = "m" if str(g) in (res["stats"].get("scale") or {}) else "map"
        row.update(slam_segment=g, cam_x=r3(T[0, 3]), cam_y=r3(T[1, 3]), cam_z=r3(T[2, 3]),
                   cam_qx=r3(q[0]), cam_qy=r3(q[1]), cam_qz=r3(q[2]), cam_qw=r3(q[3]))
        for s in SIDES:
            w = res[f"{s}_wrist_world"][j]
            for c, v in zip("xyz", w):
                row[f"{s}_wrist_{c}"] = r3(v)


def export_dataset(out_dir: str | Path, dest: str | Path | None = None, csv: bool = False) -> dict:
    out_dir = Path(out_dir)
    dest = Path(dest) if dest else out_dir / "annotations"
    dest.mkdir(parents=True, exist_ok=True)
    anns = load_annotations(out_dir)

    unusable, actions, scene, review, hands, frames, episodes, atomic = [], [], [], [], [], [], [], []
    human = {"reviewed_clips": 0, "accepted": 0, "rejected": 0, "edited": 0}
    for a in anns:
        cid = a.meta.clip_id
        # t_s / start_s / end_s are the pipeline's clock (frame index / fps); *video_s columns are the
        # video file's own clock, which differs wherever the recording dropped frames or paused.
        vpath = Path(a.meta.path)
        if not vpath.is_absolute() and not vpath.exists() and (out_dir.parent / vpath).exists():
            vpath = out_dir.parent / vpath  # paths are stored relative to the project folder
        ft = frame_times(a.meta.model_copy(update={"path": str(vpath)}), out_dir / cid)
        vt = lambda t: round(video_time(ft, t, a.meta.fps), 4)  # noqa: E731
        unusable += [{"clip_id": cid, **u.model_dump()} for u in a.unusable]
        # everything below reads the steps as a reviewer left them: rejected steps out, corrections in
        rv = load_review(out_dir / cid)
        segs = apply_review(a, rv)
        hier = hierarchy(a, segs, rv)
        episode_of = {sid: e["id"] for e in hier["episodes"] for sid in e["steps"]}
        task_of = {e["id"]: e["task"] for e in hier["episodes"]}
        decided = rv.get("steps", {})
        if rv.get("version"):
            human["reviewed_clips"] += 1
        human["accepted"] += sum(e.get("decision") == "accepted" for e in decided.values())
        human["rejected"] += sum(e.get("decision") == "rejected" for e in decided.values())
        human["edited"] += sum(any(k in e for k in ("instruction", "start_s", "end_s")) for e in decided.values())
        for e in hier["episodes"]:
            episodes.append({"clip_id": cid, "episode_id": e["id"], "task": e["task"], "start_s": e["start_s"], "end_s": e["end_s"],
                             "start_video_s": vt(e["start_s"]), "end_video_s": vt(e["end_s"]), "steps": len(e["steps"]),
                             "status": e["status"], "reasons": "; ".join(e["reasons"])})
        for x in hier["atomic"]:
            atomic.append({"clip_id": cid, "episode_id": episode_of.get(x["step"]), "segment_id": x["step"], "side": x["side"],
                           "verb": x["verb"], "object": x["object"], "start_s": x["start_s"], "end_s": x["end_s"],
                           "start_video_s": vt(x["start_s"]), "end_video_s": vt(x["end_s"]), "starts_at": x["from"], "ends_at": x["to"]})
        scene.append({"clip_id": cid, "environment": a.scene.environment, "venue": a.scene.venue,
                      "scene": a.scene.task, "description": a.scene.description,
                      "objects": a.scene.objects, "pii_flags": a.scene.pii_flags})
        for s in segs:
            hv = {h.side: h for h in s.hand_actions}
            row = {
                "clip_id": cid, "segment_id": s.segment_id, "episode_id": episode_of.get(s.segment_id),
                "task": task_of.get(episode_of.get(s.segment_id), a.scene.task), "start_s": s.start_s, "end_s": s.end_s,
                "start_video_s": vt(s.start_s), "end_video_s": vt(s.end_s),
                "start_frame": s.start_frame, "end_frame": s.end_frame,
                "start_snap": s.start_snap, "end_snap": s.end_snap,
                "label": f"{s.slots.verb} {s.slots.object}".strip(), "instruction": s.instruction,
                **{f"slot_{k}": v for k, v in s.slots.model_dump().items()},
                **{f"{side}_{f}": getattr(hv[side], f) if side in hv else "" for side in SIDES for f in ("verb", "object")},
                "boundary_source": s.boundary_source, "confidence": s.confidence,
                "needs_review": s.needs_review, "human_reviewed": decided.get(s.segment_id, {}).get("decision") == "accepted",
                "human_edited": any(k in decided.get(s.segment_id, {}) for k in ("instruction", "start_s", "end_s")),
                "escalated": s.escalated, "labeler_model": s.labeler_model,
                "grounding": json.dumps([g.model_dump() for g in s.grounding]) if s.grounding else None,
            }
            actions.append(row)
            if s.needs_review:
                review.append({**row, "video": a.meta.path,
                               "why": [f"{c.name}: {c.detail}" for c in s.checks if c.status != "pass"]})
        npz = out_dir / cid / "perception.npz"
        if npz.exists():
            rows = frame_rows(a, npz, segs, episode_of)
            for r in rows:
                r["video_s"] = vt(r["t_s"])
            frames += rows
            with np.load(npz, allow_pickle=False) as packed:  # read each array once: indexing the file re-reads it
                z = {k: packed[k] for k in packed.files if k == "t" or k.startswith(("kp_", "kp3d_", "conf_", "interp_"))}
            for i, t in enumerate(z["t"]):
                row = {"clip_id": cid, "frame": int(round(float(t) * a.meta.fps)), "t_s": float(t), "video_s": vt(float(t))}
                for side in SIDES:
                    kp = z[f"kp_{side}"][i]
                    seen = not np.isnan(kp[0, 0])
                    row[f"{side}_confidence"] = float(z[f"conf_{side}"][i])
                    row[f"{side}_interpolated"] = bool(z[f"interp_{side}"][i])
                    row[f"{side}_keypoints_2d"] = kp.tolist() if seen else None
                    k3 = z[f"kp3d_{side}"][i] if f"kp3d_{side}" in z else None
                    row[f"{side}_keypoints_3d"] = k3.tolist() if k3 is not None and seen and not np.isnan(k3).any() else None
                hands.append(row)

    pd.DataFrame(unusable, columns=["clip_id", "start_s", "end_s", "reason"]).to_parquet(dest / "unusable.parquet", index=False)
    pd.DataFrame(actions).to_parquet(dest / "actions.parquet", index=False)
    pd.DataFrame(scene).to_parquet(dest / "scene.parquet", index=False)
    if hands:
        pd.DataFrame(hands).to_parquet(dest / "hands.parquet", index=False)
    if frames:
        pd.DataFrame(frames).to_parquet(dest / "frames.parquet", index=False)
    ep_cols = ["clip_id", "episode_id", "task", "start_s", "end_s", "start_video_s", "end_video_s", "steps", "status", "reasons"]
    pd.DataFrame(episodes, columns=ep_cols).to_parquet(dest / "episodes.parquet", index=False)
    pd.DataFrame(atomic).to_parquet(dest / "atomic_actions.parquet", index=False)
    if csv:  # spreadsheet-friendly copies of the tables without nested columns
        pd.DataFrame(actions).drop(columns=["grounding"], errors="ignore").to_csv(dest / "actions.csv", index=False)
        pd.DataFrame(frames).to_csv(dest / "frames.csv", index=False)
        pd.DataFrame(unusable, columns=["clip_id", "start_s", "end_s", "reason"]).to_csv(dest / "unusable.csv", index=False)
        pd.DataFrame(episodes, columns=ep_cols).to_csv(dest / "episodes.csv", index=False)
        pd.DataFrame(atomic).to_csv(dest / "atomic_actions.csv", index=False)
    with (dest / "review_queue.jsonl").open("w", encoding="utf-8") as f:
        for r in review:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    hours = sum(a.meta.duration_s for a in anns) / 3600
    usd = sum(e.usd for a in anns for e in a.cost)
    summary = {
        "clips": len(anns), "video_hours": round(hours, 4), "segments": len(actions),
        "needs_review": len(review), "episodes": len(episodes),
        "episodes_ready": sum(e["status"] == "ready" for e in episodes), "human_review": human,
        "auto_accept_rate": round(1 - len(review) / len(actions), 3) if actions else None,
        "unusable_hours": round(sum(u["end_s"] - u["start_s"] for u in unusable) / 3600, 4),
        "usd": round(usd, 4), "usd_per_video_hour": round(usd / hours, 4) if hours else None,
    }
    (dest / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
