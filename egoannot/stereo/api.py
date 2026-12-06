"""Studio API for the stereo pipeline, mounted at /api/stereo. Its own job queue (so stereo runs go
alongside single-camera runs), its own watcher, its own output folder (output_stereo/)."""
from __future__ import annotations

import json
import re
from pathlib import Path

import cv2
import numpy as np
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel

from ..schema import SIDES
from ..studio.jobs import Job, JobRunner
from .config import (StereoParams, delete_preset, list_presets, load_preset, load_stereo_config, save_preset)
from .ingest import TakeWatcher
from .orchestrator import STAGE_NAMES, STAGES, load_state

SAFE = re.compile(r"^[a-z0-9_-]{1,80}$")
EXPORT_NAME = re.compile(r"^[A-Za-z0-9_./-]{1,200}$")


class StereoJobRunner(JobRunner):
    @staticmethod
    def stages(j: Job) -> list[str]:
        return [label for _, label in STAGES]


class RunRequest(BaseModel):
    from_stage: str | None = None
    until: str | None = None
    params: dict = {}
    task: str = ""


class PresetSave(BaseModel):
    name: str
    params: dict


class FolderAdd(BaseModel):
    folder: str


class StepReview(BaseModel):
    base_version: int
    steps: dict = {}
    tasks: dict = {}
    added: dict = {}


class HandReview(BaseModel):
    base_version: int
    items: dict = {}
    added: dict = {}


class Hand3DAnswer(BaseModel):
    left: dict
    right: dict
    from_machine: bool = True


def _json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return default


def _range_file(p: Path, request: Request, media: str):
    size = p.stat().st_size
    m = re.match(r"bytes=(\d*)-(\d*)", request.headers.get("range", ""))
    if not m:
        return FileResponse(p, media_type=media, headers={"Accept-Ranges": "bytes"})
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
    return StreamingResponse(chunks(), status_code=206, media_type=media, headers={
        "Content-Range": f"bytes {start}-{end}/{size}", "Accept-Ranges": "bytes", "Content-Length": str(end - start + 1)})


def installed_models(root: Path) -> dict:
    from .models import ffs_available, sam_available
    return {
        "pose_model": [{"value": "mediapipe", "label": "MediaPipe hands (21 points, both eyes, triangulated)",
                        "ok": (root / "models" / "hand_landmarker.task").exists()}],
        "object_detector": [{"value": "none", "label": "None (objects named by the VLM)", "ok": True}],
        "segmentation": [{"value": "none", "label": "None", "ok": True},
                         {"value": "sam2.1-tiny", "label": "SAM 2.1 Tiny (held-object boxes)",
                          "ok": sam_available(root), "note": "needs onnxruntime and models/sam2.1_tiny_onnx"}],
        "depth_check": [{"value": "ffs", "label": "Fast-FoundationStereo (re-checks touch edges)", "ok": ffs_available(root),
                         "note": "needs onnxruntime and models/fast_foundationstereo"},
                        {"value": "off", "label": "Off", "ok": True}],
        "depth_engine": [{"value": "sgbm", "label": "OpenCV SGBM", "ok": True},
                         {"value": "sgbm_wls", "label": "OpenCV SGBM + WLS filter", "ok": hasattr(cv2, "ximgproc")},
                         {"value": "off", "label": "Off", "ok": True}],
    }


def make_router(root: Path) -> APIRouter:
    root = root.resolve()
    config_path = root / "configs" / "stereo.yaml"
    presets_dir = root / "configs" / "stereo_presets"
    base_cfg = load_stereo_config(config_path)
    out_root = (root / base_cfg.out_dir).resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    panel_path = out_root / "panel_params.json"
    runner = StereoJobRunner(root, out_root / ".jobs")
    watcher = TakeWatcher([root / p for p in base_cfg.inbox], out_root / "takes.json")
    watcher.scan()
    watcher.start()
    r = APIRouter(prefix="/api/stereo")
    r.runner, r.watcher = runner, watcher  # for tests and shutdown

    def take_or_404(tid: str):
        if not SAFE.match(tid):
            raise HTTPException(400, "bad take id")
        t = watcher.get(tid)
        if t is None:
            raise HTTPException(404, "No such take")
        return t

    def out_dir(tid: str) -> Path:
        return out_root / tid

    def panel_params() -> StereoParams:
        saved = _json(panel_path)
        return StereoParams.model_validate(saved) if saved else base_cfg.params

    def state_of(tid: str) -> dict:
        """The take's pipeline state; a stage left "running" or "waiting" by a run that is no longer going was stopped."""
        st = load_state(out_dir(tid))
        if runner.active_for(tid) is None:
            for s in st.get("stages", {}).values():
                if s.get("status") == "running":
                    s.update(status="failed", error=s.get("error") or "stopped before it finished (cancelled or the studio closed)")
                elif s.get("status") == "waiting":
                    s["status"] = "idle"
        return st

    def summary(t) -> dict:
        d = out_dir(t.take_id)
        st = state_of(t.take_id)
        health = _json(d / "health.json", {})
        cal = _json(d / "calibration_used.json", {}).get("robophi", {}).get("check", {})
        ann = _json(d / "annotation.json", {})
        job = runner.active_for(t.take_id)
        return {**t.view(), "state": {n: {k: v for k, v in s.items() if k in ("status", "label", "progress", "step", "error", "seconds")}
                                      for n, s in st.get("stages", {}).items()},
                "running": bool(job), "job": runner.view(job) if job else None,
                "health": health.get("status"), "duration_s": health.get("duration_s"),
                "calibration": {"verdict": cal.get("verdict"), "source": cal.get("source")} if cal else None,
                "steps": len(ann.get("segments", [])), "needs_review": sum(1 for s in ann.get("segments", []) if s.get("needs_review"))}

    @r.get("/status")
    def status():
        return {"inbox": [str(p) for p in watcher.roots], "extra": [str(p) for p in watcher.extra],
                "last_scan": watcher.last_scan, "stages": [{"id": n, "label": l} for n, l in STAGES],
                "params": panel_params().model_dump(), "defaults": StereoParams().model_dump(),
                "config_params": base_cfg.params.model_dump(), "models": installed_models(root),
                "presets": list_presets(presets_dir), "out_dir": str(out_root)}

    @r.get("/takes")
    def takes():
        return [summary(t) for t in sorted(watcher.takes.values(), key=lambda t: t.take_id) if t.status != "gone"]

    @r.post("/takes/scan")
    def scan():
        watcher.scan()
        return takes()

    @r.post("/takes/add")
    def add(body: FolderAdd):
        try:
            found = watcher.add_folder(Path(body.folder))
        except FileNotFoundError:
            raise HTTPException(404, "That folder does not exist on this machine")
        except ValueError as e:
            raise HTTPException(400, str(e))
        return [summary(watcher.get(t.take_id)) for t in found if watcher.get(t.take_id)]

    @r.get("/takes/{tid}")
    def take(tid: str):
        t = take_or_404(tid)
        d = out_dir(tid)
        st = state_of(tid)
        exports = sorted(str(p.relative_to(d / "exports")).replace("\\", "/") for p in (d / "exports").rglob("*") if p.is_file()) if (d / "exports").is_dir() else []
        log = [json.loads(x) for x in (d / "router_log.jsonl").read_text(encoding="utf-8").splitlines()] if (d / "router_log.jsonl").exists() else []
        return {**summary(t), "pipeline": st, "health_full": _json(d / "health.json"), "calibration_full": _json(d / "calibration_used.json", {}).get("robophi"),
                "perception": _json(d / "perception.json"), "chunks": _json(d / "chunks.json"), "router_log": log,
                "annotation": _json(d / "annotation.json"), "events": (_json(d / "events.json") or {}).get("events", []),
                "hand_actions": _json(d / "hand_actions.json", {"task": "", "left": [], "right": []}),
                "proxy": {k: v for k, v in (_json(d / "proxy.json") or {}).items() if k != "t"} or None,
                "proxy_start_s": ((_json(d / "proxy.json") or {}).get("t") or [None])[0], "exports": exports}

    @r.get("/takes/{tid}/signals")
    def signals(tid: str):
        take_or_404(tid)
        d = out_dir(tid)
        if not (d / "hands3d.npz").exists():
            raise HTTPException(404, "Not measured yet")
        out: dict = {}
        with np.load(d / "hands3d.npz", allow_pickle=False) as z:
            out["t"] = np.round(z["t"], 3).tolist()
            for s in SIDES:
                out[f"mode_{s}"] = z[f"mode_{s}"].tolist()
                for eye in ("L", "R"):
                    kp = z[f"kp{eye}_{s}"]
                    out[f"kp{eye}_{s}"] = [None if np.isnan(k[0, 0]) else np.round(k, 4).tolist() for k in kp]
        if (d / "signals.npz").exists():
            with np.load(d / "signals.npz", allow_pickle=False) as z:
                for k in z.files:
                    if k.startswith(("speed_", "aperture_", "gap_", "imu_")):
                        v = z[k]
                        out[k] = [None if not np.isfinite(x) else round(float(x), 2) for x in v]
        if (d / "depth.npz").exists():
            with np.load(d / "depth.npz", allow_pickle=False) as z:
                out["depth_t"] = np.round(z["t"], 3).tolist()
                out["depth_valid"] = [round(float(x), 3) for x in z["valid"]]
        return out

    @r.get("/takes/{tid}/video")
    def video(tid: str, request: Request, eye: str = "L"):
        """The small proxy video of one eye (faces blurred into it when it was written)."""
        take_or_404(tid)
        if eye not in ("L", "R"):
            raise HTTPException(400, "eye is L or R")
        p = out_dir(tid) / f"proxy_{eye}.mp4"
        if not p.exists():
            raise HTTPException(404, "No proxy video yet: it is written during the 3D pose stage")
        return _range_file(p, request, "video/mp4")

    @r.get("/takes/{tid}/frame")
    def frame(tid: str, t: float, view: str = "depth", width: int = 960):
        """The depth preview nearest to take time t, coloured (near = light). The eye videos come from the proxies:
        Trinet MP4s index a single keyframe, so reading a frame from the originals means decoding from the start."""
        take_or_404(tid)
        d = out_dir(tid)
        if view != "depth":
            raise HTTPException(400, "only the depth view is served as frames; the eyes play from /video")
        width = int(min(max(width, 160), 1920))
        if not (d / "depth.npz").exists():
            raise HTTPException(404, "No depth yet")
        from .depth import colorize
        with np.load(d / "depth.npz", allow_pickle=False) as z:
            if not len(z["t"]):
                raise HTTPException(404, "No depth yet")
            i = int(np.argmin(np.abs(z["t"] - t)))
            img = colorize(z["preview"][i])
        img = cv2.resize(img, (width, int(round(img.shape[0] * width / img.shape[1]))), interpolation=cv2.INTER_NEAREST)
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return Response(buf.tobytes(), media_type="image/jpeg", headers={"Cache-Control": "max-age=60"})

    @r.post("/takes/{tid}/run")
    def run(tid: str, body: RunRequest):
        t = take_or_404(tid)
        if t.missing:
            raise HTTPException(400, "This take is missing: " + ", ".join(t.missing))
        if t.status == "copying":
            raise HTTPException(409, "This take's files are still being copied")
        for name in (body.from_stage, body.until):
            if name and name not in STAGE_NAMES:
                raise HTTPException(400, f"unknown stage {name}")
        if runner.active_for(tid):
            raise HTTPException(409, "This take is already running")
        try:
            params = StereoParams.model_validate({**panel_params().model_dump(), **body.params})
        except ValueError as e:
            raise HTTPException(400, f"bad parameters: {e}")
        args = ["stereo", "run", t.folder, "--take", t.base, "--config", str(config_path),
                "--params", json.dumps(params.model_dump())]
        if body.from_stage:
            args += ["--from-stage", body.from_stage]
        if body.until:
            args += ["--until", body.until]
        if body.task.strip():
            args += ["--task", body.task.strip()[:200]]
        j = runner.submit("stereo", f"Stereo: {t.base}" + (f" from {body.from_stage}" if body.from_stage else ""), tid, args)
        return runner.view(j)

    @r.get("/jobs")
    def jobs():
        return [runner.view(j) for j in sorted(runner.jobs.values(), key=lambda j: -j.created)][:50]

    @r.get("/jobs/{jid}")
    def job(jid: str):
        j = runner.jobs.get(jid)
        if j is None:
            raise HTTPException(404, "No such job")
        return runner.view(j, with_log=True)

    @r.post("/jobs/{jid}/cancel")
    def cancel(jid: str):
        j = runner.cancel(jid)
        if j is None:
            raise HTTPException(404, "No such job")
        return runner.view(j)

    @r.get("/params")
    def get_params():
        return panel_params().model_dump()

    @r.put("/params")
    def put_params(body: dict):
        try:
            p = StereoParams.model_validate({**panel_params().model_dump(), **body})
        except ValueError as e:
            raise HTTPException(400, f"bad parameters: {e}")
        panel_path.write_text(json.dumps(p.model_dump(), indent=1), encoding="utf-8")
        return p.model_dump()

    @r.get("/presets")
    def presets():
        return list_presets(presets_dir)

    @r.get("/presets/{name}")
    def preset(name: str):
        try:
            return load_preset(presets_dir, name).model_dump()
        except FileNotFoundError:
            raise HTTPException(404, "No such preset")
        except ValueError as e:
            raise HTTPException(400, str(e))

    @r.post("/presets")
    def add_preset(body: PresetSave):
        try:
            save_preset(presets_dir, body.name, StereoParams.model_validate({**panel_params().model_dump(), **body.params}))
        except ValueError as e:
            raise HTTPException(400, str(e))
        return list_presets(presets_dir)

    @r.delete("/presets/{name}")
    def remove_preset(name: str):
        try:
            if not delete_preset(presets_dir, name):
                raise HTTPException(404, "No such preset")
        except ValueError as e:
            raise HTTPException(400, str(e))
        return list_presets(presets_dir)

    # ------------------------------------------------------------ gold
    def take_ann(tid: str):
        from ..schema import EpisodeAnnotation
        p = out_dir(tid) / "annotation.json"
        if not p.exists():
            raise HTTPException(409, "This take has no steps yet: run it through the VLM Router first")
        return EpisodeAnnotation.model_validate_json(p.read_text(encoding="utf-8"))

    def hands_of(tid: str) -> dict:
        p = out_dir(tid) / "hands3d.npz"
        if not p.exists():
            raise HTTPException(409, "This take has no 3D hands yet: run the 3D pose stage first")
        with np.load(p, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}

    def gold_state(tid: str) -> dict:
        from ..gold import load_gold, undecided
        from ..review import load_review
        from . import goldset as G
        d = out_dir(tid)
        out = {"steps": None, "hand_actions": None, "hands3d": None}
        if (d / "annotation.json").exists():
            ann = take_ann(tid)
            rv = load_review(d)
            gs = load_gold(d)["steps"]
            out["steps"] = {"review": rv, "undecided": len(undecided(ann, rv)), "machine": len(ann.segments),
                            "gold": {"n": len(gs["items"]), "review_version": gs["review_version"], "made": gs["made"]} if gs else None}
        if (d / "hand_actions.json").exists():
            lanes = G.lanes_of(d)
            hr = G.load_hand_review(d)
            sg = G.load_sgold(d)
            ga = sg["hand_actions"]
            out["hand_actions"] = {"review": hr, "undecided": len(G.hand_undecided(lanes, hr)), "machine": len(G.model_items(lanes)),
                                   "gold": {"n": sum(len(v) for v in ga["items"].values()), "review_version": ga["review_version"], "made": ga["made"]} if ga else None}
            out["hands3d"] = {"checked": len(sg["hands3d"]), "total": len(sg["frames"] or []) or G.N_FRAMES}
        return out

    @r.get("/takes/{tid}/gold")
    def gold(tid: str):
        take_or_404(tid)
        return gold_state(tid)

    @r.post("/takes/{tid}/review")
    def save_step_review(tid: str, body: StepReview):
        from ..review import save_review
        take_or_404(tid)
        ann = take_ann(tid)
        try:
            save_review(out_dir(tid), ann, {"steps": body.steps, "tasks": body.tasks, "added": body.added}, body.base_version)
        except ValueError as e:
            raise HTTPException(409, str(e))
        return gold_state(tid)

    @r.post("/takes/{tid}/gold/steps")
    def freeze_steps_route(tid: str):
        from ..gold import freeze_steps
        from ..review import load_review
        take_or_404(tid)
        try:
            freeze_steps(out_dir(tid), take_ann(tid), load_review(out_dir(tid)))
        except ValueError as e:
            raise HTTPException(400, f"Not ready to be gold: {e}")
        return gold_state(tid)

    @r.post("/takes/{tid}/hand_review")
    def save_hand_review_route(tid: str, body: HandReview):
        from . import goldset as G
        take_or_404(tid)
        d = out_dir(tid)
        lanes = G.lanes_of(d)
        if not lanes.get("left") and not lanes.get("right"):
            raise HTTPException(409, "This take has no hand actions yet: run it through the VLM Router first")
        try:
            G.save_hand_review(d, lanes, {"items": body.items, "added": body.added}, take_ann(tid).meta.duration_s, body.base_version)
        except ValueError as e:
            raise HTTPException(409, str(e))
        return gold_state(tid)

    @r.post("/takes/{tid}/gold/hand_actions")
    def freeze_hands_route(tid: str):
        from . import goldset as G
        take_or_404(tid)
        d = out_dir(tid)
        try:
            G.freeze_hand_actions(d, G.lanes_of(d), G.load_hand_review(d))
        except ValueError as e:
            raise HTTPException(400, f"Not ready to be gold: {e}")
        return gold_state(tid)

    def rectifier(tid: str):
        from .calib import load_used, make_rectifier
        d = out_dir(tid)
        if not (d / "calibration_used.json").exists():
            raise HTTPException(409, "This take has no calibration check yet")
        p = panel_params()
        st = load_state(d)
        work = (st.get("params") or {}).get("work_width", p.work_width)
        cal = load_used(d)
        return cal, make_rectifier(cal, int(work), maps=False)

    @r.get("/takes/{tid}/gold/frames")
    def gold_frames(tid: str):
        """The 3D check: 20 fixed frames, both eyes, with the machine's points and any saved answer.
        The first call reads the frames from the originals in one forward pass (about a minute)."""
        from . import goldset as G
        from .sync import Sync
        tk = take_or_404(tid)
        d = out_dir(tid)
        h = hands_of(tid)
        frames = G.check_frames(d, h)
        G.extract_frames(d, tk.files, Sync.load(d / "sync.npz"), frames)
        sg = G.load_sgold(d)
        return {"points": list(G.POINT_NAMES), "width": G.FRAME_WIDTH, "height": int(round(G.FRAME_WIDTH * 9 / 16)),
                "frames": [{**f, "machine": G.machine_frame(h, f["row"]), "answer": sg["hands3d"].get(str(f["i"]))} for f in frames]}

    @r.get("/takes/{tid}/gold/frames/{i}/{eye}")
    def gold_frame_image(tid: str, i: int, eye: str):
        from . import goldset as G
        take_or_404(tid)
        if eye not in ("L", "R") or not (0 <= i < 100):
            raise HTTPException(400, "eye is L or R")
        p = out_dir(tid) / G.FRAMES_DIR / f"{i:02d}_{eye}.jpg"
        if not p.exists():
            raise HTTPException(404, "Frame not extracted yet")
        return FileResponse(p, media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})

    @r.get("/takes/{tid}/gold/epipolar")
    def gold_epipolar(tid: str, eye: str, x: float, y: float):
        """Where a point clicked in one eye can appear in the other (0.1 to 1.5 m away)."""
        from . import goldset as G
        take_or_404(tid)
        if eye not in ("L", "R") or not (0 <= x <= 1 and 0 <= y <= 1):
            raise HTTPException(400, "bad point")
        cal, _ = rectifier(tid)
        return {"curve": G.epipolar(cal, eye, x, y)}

    @r.post("/takes/{tid}/gold/frames/{i}")
    def gold_frame_answer(tid: str, i: int, body: Hand3DAnswer):
        from . import goldset as G
        take_or_404(tid)
        _, rect = rectifier(tid)
        try:
            return G.save_answer3d(out_dir(tid), i, body.model_dump(), rect)
        except KeyError as e:
            raise HTTPException(404, str(e))
        except ValueError as e:
            raise HTTPException(400, str(e))

    @r.get("/accuracy")
    def accuracy():
        from .goldset import evaluate_stereo_gold
        return evaluate_stereo_gold(out_root)

    @r.post("/takes/{tid}/rerun")
    def open_rerun(tid: str):
        """Open the take's Rerun recording in the Rerun viewer on this machine."""
        import shutil
        import subprocess
        import sys
        take_or_404(tid)
        p = out_dir(tid) / "exports" / f"{tid}.rrd"
        if not p.exists():
            raise HTTPException(409, "No Rerun recording yet: run the Exporters stage")
        exe = shutil.which("rerun") or str(Path(sys.executable).with_name("rerun.exe"))
        if not Path(exe).exists() and not shutil.which("rerun"):
            raise HTTPException(409, "The Rerun viewer is not installed (pip install rerun-sdk)")
        subprocess.Popen([exe, str(p)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        return {"opened": p.name}

    @r.get("/takes/{tid}/exports/{name:path}")
    def export_file(tid: str, name: str):
        take_or_404(tid)
        base = (out_dir(tid) / "exports").resolve()
        p = (base / name).resolve()
        if not EXPORT_NAME.match(name) or ".." in name or base not in p.parents or not p.is_file():
            raise HTTPException(404, "No such export")
        return FileResponse(p, filename=f"{tid}_{p.name}")

    return r
