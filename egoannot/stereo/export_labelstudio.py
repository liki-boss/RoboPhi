"""Stage 8b, Label Studio import files: a labelling config and one task per take with the machine's
output as predictions (steps with their instructions, measured events, and hand boxes on the proxy video).

Import: create a project, paste config.xml under Labeling Interface, then import tasks.json. The video URL
is `labelstudio_url_prefix` + the proxy's path relative to the RoboPhi folder; with Label Studio's local
file serving (LOCAL_FILES_SERVING_ENABLED=true, LOCAL_FILES_DOCUMENT_ROOT=<RoboPhi folder>) the default
prefix "/data/local-files/?d=" works as is.
"""
from __future__ import annotations

import json
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np

from ..schema import HAND_VERBS, SIDES, EpisodeAnnotation
from .handlanes import action_at, load_lanes
from .kinematics import KIND_TEXT

EVENT_LABELS = {k: k.replace("_", " ") for k in KIND_TEXT}
HAND_LABELS = {"left": "Left hand", "right": "Right hand"}


def config_xml(fps: float) -> str:
    ev = "\n".join(f'    <Label value="{escape(v)}"/>' for v in EVENT_LABELS.values())
    verbs = "\n".join(f'    <Label value="{escape(v)}"/>' for v in HAND_VERBS)
    return f"""<View>
  <Header value="$title"/>
  <Video name="video" value="$video" framerate="{fps:g}" height="480"/>
  <VideoRectangle name="hands" toName="video"/>
  <Labels name="hand_side" toName="video">
    <Label value="{HAND_LABELS['left']}" background="#3D85F5"/>
    <Label value="{HAND_LABELS['right']}" background="#F58C29"/>
    <Label value="Held object (left hand)" background="#7FA9EB"/>
    <Label value="Held object (right hand)" background="#EBB47F"/>
  </Labels>
  <TimelineLabels name="steps" toName="video">
    <Label value="Step"/>
    <Label value="Step (needs review)"/>
  </TimelineLabels>
  <Header value="Left hand"/>
  <TimelineLabels name="left_hand" toName="video">
{verbs}
  </TimelineLabels>
  <Header value="Right hand"/>
  <TimelineLabels name="right_hand" toName="video">
{verbs}
  </TimelineLabels>
  <TextArea name="instruction" toName="video" perRegion="true" editable="true" maxSubmissions="1"
            placeholder="Step: imperative ('place the cylinder on the hot plate'). Hand: what it is doing ('picking up a cylinder from the tray')"/>
  <TimelineLabels name="events" toName="video">
{ev}
  </TimelineLabels>
</View>
"""


def _frame(t: float, t0: float, fps: float) -> int:
    return max(1, int(round((t - t0) * fps)) + 1)   # Label Studio frames are 1-based


def build_task(out: Path, take_id: str, root: Path, params) -> dict:
    proxy = json.loads((out / "proxy.json").read_text(encoding="utf-8"))
    fps = float(proxy["fps"])
    t0 = float(proxy["t"][0]) if proxy["t"] else 0.0
    n_frames = len(proxy["t"])
    duration = n_frames / fps
    ann = EpisodeAnnotation.model_validate_json((out / "annotation.json").read_text(encoding="utf-8"))
    ev = json.loads((out / "events.json").read_text(encoding="utf-8"))["events"]
    try:
        rel = (out / "proxy_L.mp4").resolve().relative_to(root.resolve()).as_posix()
    except ValueError:
        rel = (out / "proxy_L.mp4").resolve().as_posix()
    result: list[dict] = []
    for s in ann.segments:
        rid = f"step_{s.segment_id}"
        rng = [{"start": _frame(s.start_s, t0, fps), "end": _frame(s.end_s, t0, fps)}]
        result.append({"id": rid, "from_name": "steps", "to_name": "video", "type": "timelinelabels",
                       "value": {"ranges": rng, "timelinelabels": ["Step (needs review)" if s.needs_review else "Step"]}})
        if s.instruction:
            result.append({"id": rid, "from_name": "instruction", "to_name": "video", "type": "textarea",
                           "value": {"ranges": rng, "text": [s.instruction]}})
    lanes = load_lanes(out)
    for side in SIDES:
        for x in lanes.get(side, []):
            rid = f"{side}_{x['id']}"
            rng = [{"start": _frame(x["start_s"], t0, fps), "end": max(_frame(x["start_s"], t0, fps), _frame(x["end_s"], t0, fps) - 1)}]
            result.append({"id": rid, "from_name": f"{side}_hand", "to_name": "video", "type": "timelinelabels",
                           "value": {"ranges": rng, "timelinelabels": [x["verb"]]}})
            text = x["action"] + (f" [{x['object']}]" if x["object"] and x["object"] not in x["action"] else "")
            result.append({"id": rid, "from_name": "instruction", "to_name": "video", "type": "textarea",
                           "value": {"ranges": rng, "text": [text]}})
            if x.get("object_box"):
                # the held object on one frame of the action (SAM 2.1), as a one-keyframe box to check or redraw
                x0, y0, x1, y1 = x["object_box"]
                f = _frame(x["object_t"], t0, fps)
                result.append({"id": f"obj_{rid}", "from_name": "hands", "to_name": "video", "type": "videorectangle",
                               "value": {"framesCount": n_frames, "duration": round(duration, 3), "labels": [f"Held object ({side} hand)"],
                                         "sequence": [{"frame": f, "enabled": False, "rotation": 0, "x": round(100 * x0, 2), "y": round(100 * y0, 2),
                                                       "width": round(100 * (x1 - x0), 2), "height": round(100 * (y1 - y0), 2),
                                                       "time": round((f - 1) / fps, 4)}]},
                               "meta": {"text": [f"{x.get('object') or 'object'} (mask score {x.get('object_score', 0):.2f})"]}})
    for e in ev:
        f = _frame(e["t_s"], t0, fps)
        label = EVENT_LABELS[e["kind"]]
        result.append({"id": f"ev_{e['id']}", "from_name": "events", "to_name": "video", "type": "timelinelabels",
                       "value": {"ranges": [{"start": f, "end": f}], "timelinelabels": [label]},
                       "meta": {"text": [f"{e['hand'] or ''} {label} {json.dumps(e.get('value') or {})}".strip()]}})
    with np.load(out / "hands3d.npz", allow_pickle=False) as z:
        t = z["t"]
        for s in SIDES:
            kp = z[f"kpL_{s}"]
            seq, was = [], False
            for i in range(len(t)):
                seen = not np.isnan(kp[i, 0, 0])
                f = _frame(float(t[i]), t0, fps)
                if seen:
                    x0, y0 = (float(v) for v in np.nanmin(kp[i], 0))
                    x1, y1 = (float(v) for v in np.nanmax(kp[i], 0))
                    pad = 0.15 * max(x1 - x0, y1 - y0)
                    x0, y0, x1, y1 = max(0, x0 - pad), max(0, y0 - pad), min(1, x1 + pad), min(1, y1 + pad)
                    seq.append({"frame": f, "enabled": True, "rotation": 0, "x": round(100 * x0, 2), "y": round(100 * y0, 2),
                                "width": round(100 * (x1 - x0), 2), "height": round(100 * (y1 - y0), 2),
                                "time": round((f - 1) / fps, 4)})
                elif was and seq:
                    seq[-1]["enabled"] = False   # the box ends at the last frame the hand was seen
                was = seen
            if seq:
                result.append({"id": f"hand_{s}", "from_name": "hands", "to_name": "video", "type": "videorectangle",
                               "value": {"framesCount": n_frames, "duration": round(duration, 3), "sequence": seq,
                                         "labels": [HAND_LABELS[s]]}})
    score = float(np.mean([s.confidence for s in ann.segments])) if ann.segments else 0.0
    return {"data": {"video": params.labelstudio_url_prefix + rel, "title": f"{take_id}: {ann.scene.task or 'stereo take'}",
                     "take_id": take_id, "take_start_s": t0, "proxy_fps": fps},
            "predictions": [{"model_version": f"robophi-stereo-{ann.pipeline_version}", "score": round(score, 3), "result": result}]}


def export_labelstudio(out: Path, take_id: str, root: Path, params, dest: Path | None = None) -> Path:
    folder = (dest or out / "exports") / "labelstudio"
    folder.mkdir(parents=True, exist_ok=True)
    proxy = json.loads((out / "proxy.json").read_text(encoding="utf-8"))
    (folder / "config.xml").write_text(config_xml(float(proxy["fps"])), encoding="utf-8")
    (folder / "tasks.json").write_text(json.dumps([build_task(out, take_id, root, params)], indent=1), encoding="utf-8")
    return folder


def export_tables(out: Path) -> list[Path]:
    """events.jsonl, imu.parquet and hands3d.parquet next to the other exports."""
    import pandas as pd

    folder = out / "exports"
    folder.mkdir(parents=True, exist_ok=True)
    written = []
    ev = json.loads((out / "events.json").read_text(encoding="utf-8"))["events"]
    p = folder / "events.jsonl"
    p.write_text("".join(json.dumps(e) + "\n" for e in ev), encoding="utf-8")
    written.append(p)
    lanes = load_lanes(out)
    if lanes.get("left") or lanes.get("right"):
        p = folder / "hand_actions.jsonl"
        p.write_text("".join(json.dumps(x) + "\n" for s in SIDES for x in lanes.get(s, [])), encoding="utf-8")
        written.append(p)
    if (out / "imu.npz").exists():
        with np.load(out / "imu.npz", allow_pickle=False) as z:
            df = pd.DataFrame({"t_s": z["t"], **{f"accel_{a}": z["accel"][:, i] for i, a in enumerate("xyz")},
                               **{f"gyro_{a}": z["gyro"][:, i] for i, a in enumerate("xyz")},
                               **{f"mag_{a}": z["mag"][:, i] for i, a in enumerate("xyz")}, "temp_c": z["temp"]})
        p = folder / "imu.parquet"
        df.to_parquet(p, index=False)
        written.append(p)
    lanes = load_lanes(out)
    ann = json.loads((out / "annotation.json").read_text(encoding="utf-8")) if (out / "annotation.json").exists() else {"segments": []}
    with np.load(out / "hands3d.npz", allow_pickle=False) as z:
        rows = {"t_s": z["t"], "task": [lanes.get("task", "")] * len(z["t"])}
        rows["step"] = [next((s["instruction"] for s in ann["segments"] if s["start_s"] <= t < s["end_s"]), "") for t in z["t"]]
        for s in SIDES:
            acts = [action_at(lanes.get(s, []), float(t)) for t in z["t"]]
            rows[f"{s}_action"] = [a["action"] if a else "" for a in acts]
            rows[f"{s}_verb"] = [a["verb"] if a else "" for a in acts]
            rows[f"{s}_object"] = [a["object"] if a else "" for a in acts]
            rows[f"{s}_mode"] = z[f"mode_{s}"]
            rows[f"{s}_gap_mm"] = z[f"gap_{s}"]
            for j in range(21):
                for a, ax in enumerate("xyz"):
                    rows[f"{s}_kp{j}_{ax}_m"] = z[f"X_{s}"][:, j, a]
    p = folder / "hands3d.parquet"
    pd.DataFrame(rows).to_parquet(p, index=False)
    written.append(p)
    return written
