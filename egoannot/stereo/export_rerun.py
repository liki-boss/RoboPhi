"""Rerun recording of a stereo take (exports/<take>.rrd): open it in the Rerun viewer (`rerun <file>`, or the
studio's "Open in Rerun") to scrub everything on one timeline.

  world/cam            the rectified left camera (pinhole), with the depth preview as a 3D point cloud
  world/hands/<side>   21 joints and bones in metres (both eyes = solid colour, one eye = faded)
  world/hands/<side>/object  held-object box drawn on the video (SAM 2.1)
  video/left           the left proxy (faces burned in) with 2D hands
  signals/...          hand speed, thumb-index gap, fingertip-to-surface gap, IMU jolt
  labels/...           task, step, left-hand and right-hand action as text, events as a log
"""
from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np

from ..schema import SIDES
from .hands3d import BONES, MONO, STEREO

COLOR = {"left": (40, 120, 255), "right": (255, 110, 30)}


def export_take_rerun(out: Path, take_id: str, fps: float = 2.0) -> Path:
    import rerun as rr

    path = out / "exports" / f"{take_id}.rrd"
    path.parent.mkdir(parents=True, exist_ok=True)
    rec = rr.RecordingStream("robophi_stereo", recording_id=take_id)
    rec.save(str(path))
    with np.load(out / "hands3d.npz", allow_pickle=False) as z:
        h = {k: z[k] for k in z.files}
    sig = {}
    if (out / "signals.npz").exists():
        with np.load(out / "signals.npz", allow_pickle=False) as z:
            sig = {k: z[k] for k in z.files}
    t = h["t"]
    P1 = h["P1"]
    w, hh = (int(v) for v in h["work_size"])
    rec.log("world", rr.ViewCoordinates.RDF, static=True)
    rec.log("world/cam", rr.Pinhole(focal_length=float(P1[0, 0]), principal_point=[float(P1[0, 2]), float(P1[1, 2])],
                                    width=w, height=hh), static=True)
    a = np.array([b[0] for b in BONES])
    b = np.array([b[1] for b in BONES])
    for i in range(len(t)):
        rec.set_time("take", duration=float(t[i]))
        for s in SIDES:
            X = h[f"X_{s}"][i].astype(float)
            mode = int(h[f"mode_{s}"][i])
            if mode in (STEREO, MONO) and np.isfinite(X).all():
                c = COLOR[s] if mode == STEREO else tuple(int(v * 0.5 + 100) for v in COLOR[s])
                rec.log(f"world/hands/{s}", rr.Points3D(X, colors=[c], radii=0.004))
                rec.log(f"world/hands/{s}/bones", rr.LineStrips3D(np.stack([X[a], X[b]], 1), colors=[c], radii=0.002))
            else:
                rec.log(f"world/hands/{s}", rr.Clear(recursive=True))
        for k in ("speed", "aperture", "gap"):
            for s in SIDES:
                v = sig.get(f"{k}_{s}")
                if v is not None and i < len(v) and np.isfinite(v[i]):
                    rec.log(f"signals/{k}/{s}", rr.Scalars(float(v[i])))
    if "imu_t" in sig:
        for ti, dv in zip(sig["imu_t"][::5], sig["imu_dyn"][::5]):
            rec.set_time("take", duration=float(ti))
            rec.log("signals/imu_jolt", rr.Scalars(float(dv)))
    if (out / "depth.npz").exists():
        with np.load(out / "depth.npz", allow_pickle=False) as z:
            dt, prev = z["t"], z["preview"]
        if len(prev):
            ph, pw = prev.shape[1:]
            s_ = pw / w
            rec.log("world/depth", rr.Pinhole(focal_length=float(P1[0, 0]) * s_, principal_point=[float(P1[0, 2]) * s_, float(P1[1, 2]) * s_],
                                              width=pw, height=ph), static=True)
            step = max(1, int(round(len(dt) / max(1.0, (dt[-1] - dt[0]) * fps))) if len(dt) > 1 else 1)
            for ti, d in zip(dt[::step], prev[::step]):
                rec.set_time("take", duration=float(ti))
                rec.log("world/depth", rr.DepthImage(d, meter=1000.0))
    _video(rec, rr, out, h, fps)
    _labels(rec, rr, out)
    rec.flush()
    return path


def _video(rec, rr, out: Path, h: dict, fps: float) -> None:
    pv, pj = out / "proxy_L.mp4", out / "proxy.json"
    if not (pv.exists() and pj.exists()):
        return
    d = json.loads(pj.read_text(encoding="utf-8"))
    pt = np.asarray(d["t"], float)
    every = max(1, int(round(float(d["fps"]) / fps)))
    lanes = {}
    if (out / "hand_actions.json").exists():
        ha = json.loads((out / "hand_actions.json").read_text(encoding="utf-8"))
        lanes = {s: [x for x in ha.get(s, []) if x.get("object_box")] for s in SIDES}
    cap = cv2.VideoCapture(str(pv))
    try:
        j = 0
        while True:
            ok = cap.grab()
            if not ok:
                break
            if j % every == 0 and j < len(pt):
                ok, img = cap.retrieve()
                if ok:
                    ti = float(pt[j])
                    rec.set_time("take", duration=ti)
                    hh, ww = img.shape[:2]
                    rec.log("video/left", rr.EncodedImage(contents=cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])[1].tobytes(),
                                                          media_type="image/jpeg"))
                    i = int(np.argmin(np.abs(h["t"] - ti)))
                    for s in SIDES:
                        kp = h[f"kpL_{s}"][i]
                        if abs(h["t"][i] - ti) < 0.25 and np.isfinite(kp).all():
                            rec.log(f"video/left/hand_{s}", rr.Points2D(kp * [ww, hh], colors=[COLOR[s]], radii=2.0))
                        else:
                            rec.log(f"video/left/hand_{s}", rr.Clear(recursive=False))
                        box = next((x for x in lanes.get(s, []) if x["start_s"] <= ti < x["end_s"]), None)
                        if box is not None:
                            x0, y0, x1, y1 = box["object_box"]
                            rec.log(f"video/left/object_{s}", rr.Boxes2D(array=[x0 * ww, y0 * hh, x1 * ww, y1 * hh],
                                                                        array_format=rr.Box2DFormat.XYXY, colors=[COLOR[s]],
                                                                        labels=[box.get("object") or "object"]))
                        else:
                            rec.log(f"video/left/object_{s}", rr.Clear(recursive=False))
            j += 1
    finally:
        cap.release()


def _labels(rec, rr, out: Path) -> None:
    if (out / "events.json").exists():
        from .kinematics import KIND_TEXT
        for e in json.loads((out / "events.json").read_text(encoding="utf-8"))["events"]:
            rec.set_time("take", duration=float(e["t_s"]))
            rec.log("labels/events", rr.TextLog(f"{e['id']} {e['hand'] or 'head'}: {KIND_TEXT.get(e['kind'], e['kind'])}"))
    if (out / "annotation.json").exists():
        ann = json.loads((out / "annotation.json").read_text(encoding="utf-8"))
        rec.log("labels/task", rr.TextDocument(ann.get("scene", {}).get("task", "") or ""), static=True)
        for sg in ann.get("segments", []):
            rec.set_time("take", duration=float(sg["start_s"]))
            rec.log("labels/step", rr.TextDocument(sg.get("instruction") or "(unlabelled step)"))
            rec.set_time("take", duration=float(sg["end_s"]))
            rec.log("labels/step", rr.TextDocument(""))
    if (out / "hand_actions.json").exists():
        ha = json.loads((out / "hand_actions.json").read_text(encoding="utf-8"))
        for s in SIDES:
            for x in ha.get(s, []):
                rec.set_time("take", duration=float(x["start_s"]))
                rec.log(f"labels/{s}_hand", rr.TextDocument(f"{x['action']}  [{x['verb']}{' · ' + x['object'] if x.get('object') else ''}]"))
