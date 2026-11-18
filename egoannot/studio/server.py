"""Annotation Studio server: a small JSON API over the pipeline's output folder, plus the web page.

Runs on the local machine only (127.0.0.1). Start it with `egoannot studio`.
"""
from __future__ import annotations

import json
import os
import re
import threading
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from ..schema import SIDES, EpisodeAnnotation
from .jobs import JobRunner

STATIC = Path(__file__).parent / "static"
VIDEO_EXT = {".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v"}
SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,120}$")
CLIP_FILES = {"annotation.json": "application/json", "trajectory.txt": "text/plain", "map.ply": "application/octet-stream",
              "annotated.mp4": "video/mp4"}
DATASET_FILES = {"summary.json", "review_queue.jsonl", "actions.csv", "frames.csv", "unusable.csv", "actions.parquet",
                 "frames.parquet", "hands.parquet", "scene.parquet", "unusable.parquet"}

LAYERS = [  # the annotation types Robo Phi offers, in the order the studio shows them
    {"id": "actions", "name": "Actions & steps", "status": "built"},
    {"id": "hands", "name": "Hands & pose", "status": "built"},
    {"id": "scene", "name": "Scene", "status": "built"},
    {"id": "slam", "name": "3D map (SLAM)", "status": "built"},
    {"id": "quality", "name": "Footage quality", "status": "built"},
    {"id": "objects", "name": "Objects", "status": "planned", "about": "Boxes, masks and ids for every object the hands touch, tracked on every frame (Gemini finds, SAM 3 tracks)."},
    {"id": "gaze", "name": "Gaze & attention", "status": "planned", "about": "Where the wearer looks and which object they fixate on: estimated from video now, measured with an eye camera later."},
    {"id": "audio", "name": "Audio & speech", "status": "planned", "about": "Transcript with speakers (Chirp 3) and sound events every 0.48 s (YAMNet), used as extra evidence for step boundaries."},
    {"id": "intent", "name": "Intent & failure", "status": "planned", "about": "The goal behind each step, and drops, missed grasps and re-grasps, proposed by measurement and confirmed by a person."},
]


CHUNK_NOTE = re.compile(r"chunk \d+ \(([\d.]+)-([\d.]+)s\): (.*)")


def label_note(notes: list[str], start_s: float, end_s: float) -> str:
    """Why a step has no label, in plain words, from the run's notes on the stretch that contains it."""
    mid = (start_s + end_s) / 2
    reason = ""
    for n in notes:
        m = CHUNK_NOTE.match(n)
        if m and float(m.group(1)) - 1e-3 <= mid <= float(m.group(2)) + 1e-3:
            reason = m.group(3)
            break
    low = reason.lower()
    if "no vlm configured" in low:
        return "Not labelled: this run had Gemini labelling switched off."
    if "quota" in low or "429" in low or "resource_exhausted" in low:
        return "Not labelled: Gemini's daily quota ran out. Run it again later to label it."
    if "could not render" in low:
        return "Not labelled: the frames for this stretch could not be read."
    m = re.search(r"VLM call failed \((.*)\)", reason)
    if m:
        return f"Not labelled: the Gemini call failed ({m.group(1)[:160]})."
    return "Not labelled."


class JobRequest(BaseModel):
    kind: str = "annotate"           # annotate | slam | render
    source: str = ""                 # annotate: a path under samples/ or uploads/
    clip: str = ""                   # slam / render: an existing clip id
    provider: str = "gemini"         # gemini | none
    slam: bool = False
    max_seconds: float = 0.0         # 0 = whole video
    task: str = ""


def create_app(root: Path) -> FastAPI:
    root = root.resolve()
    out, samples, uploads = root / "output", root / "samples", root / "uploads"
    config = root / "configs" / "samples.yaml"
    for d in (out, uploads):
        d.mkdir(parents=True, exist_ok=True)
    runner = JobRunner(root, out / ".jobs")
    app = FastAPI(title="Robo Phi Annotation Studio", docs_url=None, redoc_url=None)
    app.state.runner = runner
    lock = threading.Lock()
    probe_cache: dict[str, dict] = {}
    thumb_cache: dict[str, bytes] = {}

    # ---------------------------------------------------------------- helpers
    def clip_dir(cid: str) -> Path:
        if not SAFE_ID.match(cid) or not (out / cid / "annotation.json").exists():
            raise HTTPException(404, f"No annotated clip called {cid!r}")
        return out / cid

    def load_ann(cid: str) -> EpisodeAnnotation:
        return EpisodeAnnotation.model_validate_json((clip_dir(cid) / "annotation.json").read_text(encoding="utf-8"))

    def video_path(ann: EpisodeAnnotation) -> Path | None:
        p = Path(ann.meta.path)
        cands = [p if p.is_absolute() else root / p, samples / ann.meta.clip_id, uploads / ann.meta.clip_id]
        for c in cands:
            if c.is_file():
                return c
            if c.is_dir():
                vids = [v for v in c.iterdir() if v.suffix.lower() in VIDEO_EXT]
                if len(vids) == 1:
                    return vids[0]
        return None

    def probe(path: Path) -> dict:
        key = f"{path}:{path.stat().st_size}"
        if key not in probe_cache:
            import cv2
            cap = cv2.VideoCapture(str(path))
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            n = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()
            probe_cache[key] = {"duration_s": round(n / fps, 1) if n > 0 else None, "width": w, "height": h, "fps": round(fps, 2)}
        return probe_cache[key]

    def thumbnail(path: Path, at_s: float) -> bytes:
        """One frame of `path` near `at_s` seconds as a 480-px-wide JPEG, kept in memory."""
        key = f"{path}:{path.stat().st_size}:{at_s:.1f}"
        if key not in thumb_cache:
            import cv2
            cap = cv2.VideoCapture(str(path))
            cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, at_s) * 1000)
            ok, frame = cap.read()
            if not ok:  # past the end, or a container that cannot seek: take the first frame
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = cap.read()
            cap.release()
            if not ok:
                raise HTTPException(404, "Could not read a frame from this video")
            h, w = frame.shape[:2]
            frame = cv2.resize(frame, (480, max(1, round(480 * h / w))), interpolation=cv2.INTER_AREA)
            thumb_cache[key] = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])[1].tobytes()
        return thumb_cache[key]

    def sources() -> list[dict]:
        """Videos that can be annotated. A folder holding one video is a clip named after the folder,
        which is how `egoannot run` names it too."""
        found = []
        for base, origin in ((samples, "sample"), (uploads, "upload")):
            if not base.exists():
                continue
            for d in sorted(p for p in base.iterdir() if p.is_dir()):
                vids = [v for v in d.iterdir() if v.suffix.lower() in VIDEO_EXT]
                if len(vids) == 1:
                    found.append((d.name, d, vids[0], origin))
            for v in sorted(p for p in base.iterdir() if p.is_file() and p.suffix.lower() in VIDEO_EXT):
                found.append((v.stem, v, v, origin))
        res = []
        for cid, src, vid, origin in found:
            info = probe(vid)
            res.append({"id": cid, "source": src.relative_to(root).as_posix(), "file": vid.name, "origin": origin,
                        "size_mb": round(vid.stat().st_size / 1e6, 1), "annotated": (out / cid / "annotation.json").exists(), **info})
        return res

    def clip_summary(cid: str) -> dict:
        a = load_ann(cid)
        s = a.stats
        d = clip_dir(cid)
        job = runner.active_for(cid)
        return {
            "id": cid, "duration_s": a.meta.duration_s, "task": a.scene.task, "environment": a.scene.environment,
            "steps": len(a.segments), "accepted": s.get("auto_accepted", 0), "review": s.get("needs_review", 0),
            "hands": s.get("hand_visible_frac", {}), "slam": (s.get("slam") or {}).get("tracked_frac"),
            "usd": s.get("usd"), "labelled": s.get("labelled", 0), "updated": (d / "annotation.json").stat().st_mtime,
            "annotated_video": (d / "annotated.mp4").exists(), "job": runner.view(job) if job else None,
            "video": video_path(a) is not None,
        }

    # ---------------------------------------------------------------- page and status
    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-cache"})

    @app.get("/api/status")
    def status():
        from ..vlm import gemini_keys, load_env_file
        env = dict(os.environ)
        load_env_file(root / ".env", env)
        return {"root": str(root), "gemini_keys": len(gemini_keys(env)), "layers": LAYERS,
                "hand_model": (root / "models" / "hand_landmarker.task").exists()}

    # ---------------------------------------------------------------- sources and uploads
    @app.get("/api/sources")
    def list_sources():
        return sources()

    @app.post("/api/upload")
    async def upload(file: UploadFile = File(...)):
        name = Path(file.filename or "video.mp4").name
        stem = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(name).stem).strip("_")[:60] or "video"
        if Path(name).suffix.lower() not in VIDEO_EXT:
            raise HTTPException(400, "That is not a video file this studio can read (mp4, mov, mkv, avi, webm, m4v).")
        cid, k = stem, 2
        while (uploads / cid).exists() or (out / cid).exists():
            cid, k = f"{stem}_{k}", k + 1
        dest = uploads / cid / f"{cid}{Path(name).suffix.lower()}"
        dest.parent.mkdir(parents=True)
        with dest.open("wb") as f:
            while chunk := await file.read(1 << 20):
                f.write(chunk)
        return next(s for s in sources() if s["id"] == cid)

    # ---------------------------------------------------------------- clips
    @app.get("/api/clips")
    def clips():
        ids = [p.parent.name for p in sorted(out.glob("*/annotation.json")) if SAFE_ID.match(p.parent.name)]
        return sorted((clip_summary(c) for c in ids), key=lambda c: c["id"])

    @app.get("/api/clips/{cid}")
    def clip(cid: str):
        from ..video import frame_times
        a = load_ann(cid)
        d = clip_dir(cid)
        vid = video_path(a)
        job = runner.active_for(cid)
        pts = None
        if vid is not None:
            # the video's own clock for each frame: the page converts between it and the pipeline's clock
            meta = a.meta.model_copy(update={"path": str(vid)})
            ft = frame_times(meta, d)
            pts = None if ft is None else np.round(ft, 4).tolist()
        segs = [s.model_dump() for s in a.segments]
        for s in segs:
            if not s["instruction"]:
                s["label_note"] = label_note(a.stats.get("notes", []), s["start_s"], s["end_s"])
        return {
            "id": cid, "meta": a.meta.model_dump(), "scene": a.scene.model_dump(), "stats": a.stats, "frame_pts": pts,
            "segments": segs, "candidates": [c.model_dump() for c in a.candidates],
            "unusable": [u.model_dump() for u in a.unusable], "cost": [c.model_dump() for c in a.cost],
            "hand_backend": a.hand_backend, "pipeline_version": a.pipeline_version,
            "files": {name: (d / name).exists() for name in CLIP_FILES},
            "has_slam": (d / "slam.npz").exists(), "video": bool(vid), "job": runner.view(job) if job else None,
        }

    @app.get("/api/clips/{cid}/tracks")
    def tracks(cid: str):
        """Hand keypoints for every analysed frame, rounded, for drawing over the video."""
        d = clip_dir(cid)
        with np.load(d / "perception.npz", allow_pickle=False) as z:
            out_ = {"t": np.round(z["t"], 3).tolist()}
            for s in SIDES:
                kp, interp = z[f"kp_{s}"], z[f"interp_{s}"]
                out_[s] = [None if np.isnan(k[0, 0]) else np.round(k, 3).ravel().tolist() for k in kp]
                out_[f"{s}_interp"] = interp.astype(int).tolist()
        return JSONResponse(out_)

    @app.get("/api/clips/{cid}/signals")
    def signals(cid: str):
        """Per-frame measurements at about ten a second: hand visibility, opening and speed, camera
        speed, and the quality-gate inputs (brightness, sharpness, change from the last frame)."""
        from ..config import EventsConfig
        from ..events import hand_signals
        from ..pipeline import load_perception
        a = load_ann(cid)
        tr, st, _, _ = load_perception(clip_dir(cid) / "perception.npz")
        t = tr.t
        step = max(1, int(round(len(t) / max(a.meta.duration_s, 1e-6) / 10)))
        idx = np.arange(0, len(t), step)
        ego = st.egomotion()
        sig = hand_signals(tr, ego, a.meta.width / a.meta.height, EventsConfig())
        num = lambda v: [None if not np.isfinite(x) else round(float(x), 3) for x in v]  # noqa: E731
        res = {"t": np.round(t[idx], 2).tolist(), "camera_speed": num(ego.speed[idx]),
               "brightness": num(np.asarray(st.mean)[idx]), "sharpness": num(np.asarray(st.sharp)[idx]),
               "change": num(np.asarray(st.diff)[idx])}
        for s in SIDES:
            res[f"{s}_visible"] = tr.visible(s)[idx].astype(int).tolist()
            res[f"{s}_aperture"] = num(sig[s].aperture[idx])
            res[f"{s}_speed"] = num(sig[s].speed[idx])
        return JSONResponse(res)

    @app.get("/api/clips/{cid}/slam")
    def slam(cid: str):
        from ..slam import LOST, load_slam
        res = load_slam(clip_dir(cid))
        if res is None:
            raise HTTPException(404, "No 3D map for this clip yet")
        ok = res["status"] != LOST
        pos = np.where(ok[:, None], res["pose"][:, :3, 3], np.nan)
        fwd = np.where(ok[:, None], res["pose"][:, :3, 2], np.nan)
        P, C, G = res["points"], res["colors"], res["point_segment"]
        if len(P) > 20000:  # enough to see the scene; keeps the page quick
            keep = np.random.default_rng(0).choice(len(P), 20000, replace=False)
            P, C, G = P[keep], C[keep], G[keep]
        r = lambda a: np.where(np.isfinite(a), np.round(a, 4), None).tolist()  # noqa: E731
        return JSONResponse({"t": np.round(res["t"], 3).tolist(), "status": res["status"].astype(int).tolist(),
                             "segment": res["segment"].astype(int).tolist(), "position": r(pos), "forward": r(fwd),
                             "points": np.round(P, 4).tolist(), "colors": C.astype(int).tolist(), "point_segment": G.astype(int).tolist(),
                             "stats": res["stats"]})

    @app.get("/api/clips/{cid}/thumb")
    def clip_thumb(cid: str):
        """A still from the clip: the middle of its first accepted step, or a few seconds in."""
        a = load_ann(cid)
        p = video_path(a)
        if p is None:
            raise HTTPException(404, "The source video for this clip is not on this machine")
        good = [s for s in a.segments if s.instruction and not s.needs_review] or a.segments
        at = (good[0].start_s + good[0].end_s) / 2 if good else min(3.0, a.meta.duration_s / 2)
        return Response(thumbnail(p, at), media_type="image/jpeg", headers={"Cache-Control": "max-age=300"})

    @app.get("/api/sources/{sid}/thumb")
    def source_thumb(sid: str):
        s = next((x for x in sources() if x["id"] == sid), None)
        if s is None:
            raise HTTPException(404, f"No video called {sid!r}")
        src = root / s["source"]
        vid = src if src.is_file() else src / s["file"]
        return Response(thumbnail(vid, min(3.0, (s["duration_s"] or 6) / 2)), media_type="image/jpeg",
                        headers={"Cache-Control": "max-age=300"})

    @app.get("/api/clips/{cid}/video")
    def video(cid: str, request: Request):
        """The source video, with byte ranges so the browser can seek."""
        p = video_path(load_ann(cid))
        if p is None:
            raise HTTPException(404, "The source video for this clip is not on this machine")
        size = p.stat().st_size
        rng = request.headers.get("range", "")
        m = re.match(r"bytes=(\d*)-(\d*)", rng)
        if not m:
            return FileResponse(p, media_type="video/mp4", headers={"Accept-Ranges": "bytes"})
        start = int(m.group(1)) if m.group(1) else max(0, size - int(m.group(2) or 0))
        end = min(int(m.group(2)) if m.group(1) and m.group(2) else size - 1, size - 1)
        if start >= size or start > end:
            return Response(status_code=416, headers={"Content-Range": f"bytes */{size}"})

        def chunks():
            with p.open("rb") as f:
                f.seek(start)
                left = end - start + 1
                while left > 0:
                    b = f.read(min(1 << 20, left))
                    if not b:
                        break
                    left -= len(b)
                    yield b
        return StreamingResponse(chunks(), status_code=206, media_type="video/mp4", headers={
            "Content-Range": f"bytes {start}-{end}/{size}", "Accept-Ranges": "bytes", "Content-Length": str(end - start + 1)})

    @app.get("/api/clips/{cid}/files/{name}")
    def clip_file(cid: str, name: str):
        if name not in CLIP_FILES or not (clip_dir(cid) / name).exists():
            raise HTTPException(404, "No such file for this clip")
        return FileResponse(clip_dir(cid) / name, media_type=CLIP_FILES[name], filename=f"{cid}_{name}")

    # ---------------------------------------------------------------- dataset
    @app.get("/api/dataset")
    def dataset():
        dest = out / "annotations"
        summary = json.loads((dest / "summary.json").read_text(encoding="utf-8")) if (dest / "summary.json").exists() else None
        files = [{"name": n, "size_kb": round((dest / n).stat().st_size / 1e3, 1)} for n in sorted(DATASET_FILES) if (dest / n).exists()]
        return {"summary": summary, "files": files}

    @app.post("/api/dataset/export")
    def export():
        from ..export import export_dataset
        with lock:
            return {"summary": export_dataset(out, csv=True)}

    @app.get("/api/dataset/files/{name}")
    def dataset_file(name: str):
        p = out / "annotations" / name
        if name not in DATASET_FILES or not p.exists():
            raise HTTPException(404, "No such table")
        return FileResponse(p, filename=name)

    # ---------------------------------------------------------------- jobs
    @app.get("/api/jobs")
    def jobs():
        return [runner.view(j) for j in sorted(runner.jobs.values(), key=lambda j: -j.created)[:30]]

    @app.get("/api/jobs/{jid}")
    def job(jid: str):
        j = runner.jobs.get(jid)
        if j is None:
            raise HTTPException(404, "No such job")
        return runner.view(j, with_log=True)

    @app.post("/api/jobs/{jid}/cancel")
    def cancel(jid: str):
        j = runner.cancel(jid)
        if j is None:
            raise HTTPException(404, "No such job")
        return runner.view(j)

    @app.post("/api/jobs")
    def start(req: JobRequest):
        cfg = ["--config", str(config)] if config.exists() else []
        if req.kind == "annotate":
            src = next((s for s in sources() if s["source"] == req.source), None)
            if src is None:
                raise HTTPException(400, "Choose a video from the list")
            if runner.active_for(src["id"]):
                raise HTTPException(409, f"{src['id']} already has a job queued or running")
            args = ["run", src["source"], "--out", "output", *cfg, "--provider", req.provider if req.provider in ("gemini", "none") else "none",
                    "--slam" if req.slam else "--no-slam", "--max-seconds", str(max(0.0, float(req.max_seconds)))]
            if req.task.strip():
                args += ["--task", req.task.strip()[:200]]
            title = f"Annotate {src['id']}"
            j = runner.submit("annotate", title, src["id"], args)
        elif req.kind in ("slam", "render"):
            clip_dir(req.clip)
            if runner.active_for(req.clip):
                raise HTTPException(409, f"{req.clip} already has a job queued or running")
            if req.kind == "slam":
                args, title = ["slam", "output", "--clip", req.clip, *cfg], f"Map the scene: {req.clip}"
            else:
                args, title = ["render", "output", "--clip", req.clip], f"Render video: {req.clip}"
            j = runner.submit(req.kind, title, req.clip, args)
        else:
            raise HTTPException(400, "Unknown job kind")
        return runner.view(j)

    app.mount("/static", StaticFiles(directory=STATIC), name="static")
    return app


def serve(root: Path, host: str = "127.0.0.1", port: int = 8765) -> None:
    import uvicorn
    uvicorn.run(create_app(root), host=host, port=port, log_level="warning")
