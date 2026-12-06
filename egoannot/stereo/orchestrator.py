"""Runs the stereo stage graph for one take and keeps pipeline_state.json up to date for the monitor.

Each stage has a key made from its inputs and the parameters it uses (plus the key of the stage before).
A stage whose key matches its last finished run is skipped, so changing one parameter re-runs only the
stages from the one that uses it. `from_stage` forces a re-run from that stage on.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import traceback
from pathlib import Path

import numpy as np

from .config import StereoConfig

STAGES = [("ingest", "SD Watcher"), ("sync", "Sync Chunker"), ("calib", "Calibration Check"), ("depth", "Stereo Depth"),
          ("hands", "3D Pose / Detector"), ("gate", "Kinematic Gate"), ("router", "VLM Router"), ("export", "Exporters")]
STAGE_NAMES = [s for s, _ in STAGES]
VERSION = "1"
PERCEPTION_VERSION = "2"   # 2: lower tracker threshold with stereo confirmation, cross-eye/temporal recovery, one-eye bone check
ROUTER_VERSION = "4"   # 3: EgoANT-style outline + candidates + judge, learned-depth touch checks, held-object boxes; 4: outline as names only       # 2: frames from the proxy, projected hands on the tiles, idle/same-action checks, bracket re-measure
OUTPUTS = {"sync": ["sync.npz", "health.json", "chunks.json"], "calib": ["calibration_used.json"],
           "depth": ["perception.json"], "hands": ["hands3d.npz"], "gate": ["events.json", "signals.npz"],
           "router": ["annotation.json", "router_log.jsonl"], "export": []}


def _h(*parts) -> str:
    m = hashlib.sha256()
    for p in parts:
        m.update(json.dumps(p, sort_keys=True, default=str).encode())
        m.update(b"\x00")
    return m.hexdigest()[:16]


def stage_keys(files: dict, sizes: dict, cfg: StereoConfig, task: str) -> dict[str, str]:
    p = cfg.params
    k = {"ingest": _h(VERSION, sorted(files.items()), sorted(sizes.items()))}
    k["sync"] = _h(k["ingest"], p.start_s, p.max_seconds, p.chunk_s, p.exposure_offset_us)
    k["calib"] = _h(k["sync"], p.baseline_mm, p.focal_px, p.exposure_offset_us, p.work_width, p.num_disparities)
    k["depth"] = _h(k["calib"], PERCEPTION_VERSION, p.hand_min_conf, p.recover_hands, p.target_fps, p.depth_engine, p.depth_width, p.num_disparities, p.block_size, p.keep_full_depth,
                    p.depth_preview_fps, p.pose_model, p.min_depth_m, p.max_depth_m, p.max_row_err_px, p.bone_tolerance, p.hand_depth,
                    cfg.hands.model_dump(), p.video_codec)
    k["hands"] = k["depth"]   # one pass computes both
    k["gate"] = _h(k["hands"], p.proximity_mm, p.hand_speed_drop_mm_s, p.hand_move_mm_s, p.grasp_delta_mm, p.imu_spike_ms2, p.head_turn_dps)
    k["router"] = _h(k["gate"], ROUTER_VERSION, p.judge, p.judge_below, p.judge_max_items, p.depth_check, p.depth_checks_per_min,
                     p.segmentation, p.masks_per_min, p.vlm_fps, p.vlm_provider, cfg.vlm.bulk_model, cfg.vlm.strong_model, p.min_stereo_conf, task,
                     cfg.segment.min_segment_s, cfg.sheet.model_dump())
    k["export"] = _h(k["router"], p.rerun_export, p.container, p.jpeg_quality, p.labelstudio_url_prefix)
    return k


class State:
    def __init__(self, path: Path, take_id: str) -> None:
        self.path = path
        try:
            self.d = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            self.d = {}
        self.d.setdefault("take_id", take_id)
        self.d.setdefault("stages", {})
        for name, label in STAGES:
            self.d["stages"].setdefault(name, {"status": "idle", "label": label})
        self._last = 0.0

    def stage(self, name: str) -> dict:
        return self.d["stages"][name]

    def save(self, force: bool = True) -> None:
        now = time.time()
        if not force and now - self._last < 0.5:
            return
        self._last = now
        self.d["updated"] = now
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.d, indent=1, default=str), encoding="utf-8")
        try:
            os.replace(tmp, self.path)
        except OSError:
            pass   # a reader has it open on Windows; the next save lands


def load_state(out: Path) -> dict:
    try:
        return json.loads((out / "pipeline_state.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"stages": {n: {"status": "idle", "label": l} for n, l in STAGES}}


def run_take(take, cfg: StereoConfig, root: Path, from_stage: str | None = None, until: str | None = None,
             task: str = "", progress=None) -> dict:
    """Run (or resume) the stage graph for a take. `take` is an ingest.Take."""
    from .calib import load_used, run_calib
    from .export_labelstudio import export_labelstudio, export_tables
    from .export_mcap import export_take_mcap
    from .kinematics import run_gate
    from .perceive import load_hands, run_perception
    from .refine import Refiner
    from .router import run_router
    from .sync import Sync, run_sync

    out = (root / cfg.out_dir / take.take_id).resolve()
    out.mkdir(parents=True, exist_ok=True)
    st = State(out / "pipeline_state.json", take.take_id)
    p = cfg.params
    task = task or take.info.get("task", "")
    keys = stage_keys(take.files, take.sizes, cfg, task)
    st.d.update(params=p.model_dump(), task=task, running=True, error="")
    force_from = STAGE_NAMES.index(from_stage) if from_stage else len(STAGES)
    stop_after = STAGE_NAMES.index(until) if until else len(STAGES) - 1
    for name in STAGE_NAMES:
        s = st.stage(name)
        if s.get("status") == "running":
            s["status"] = "idle"
    st.save()

    def needs(name: str) -> bool:
        s = st.stage(name)
        i = STAGE_NAMES.index(name)
        have = all((out / f).exists() for f in OUTPUTS.get(name, []))
        return i >= force_from or s.get("key") != keys[name] or s.get("status") != "done" or not have

    def begin(name: str, label: str) -> float:
        s = st.stage(name)
        s.update(status="running", started=time.time(), progress=[0, 0], step=label, error="")
        st.save()
        if progress:
            progress(f"{s['label']}: {label}", 0, 0)
        return s["started"]

    def tick(name: str):
        def f(*a):
            if len(a) == 3:
                label, n, total = a
                st.stage(name)["step"] = label
            else:
                n, total = a
            st.stage(name)["progress"] = [int(n), int(total)]
            st.save(force=False)
            if progress:
                progress(f"{st.stage(name)['label']}: {st.stage(name).get('step', '')}", int(n), int(total))
        return f

    def finish(name: str, summary: dict) -> None:
        s = st.stage(name)
        s.update(status="done", finished=time.time(), seconds=round(time.time() - s.get("started", time.time()), 1),
                 key=keys[name], summary=summary)
        pr = s.get("progress") or [0, 0]
        if pr[1]:
            s["progress"] = [pr[1], pr[1]]
        st.save()

    def skip(name: str, why: str) -> None:
        s = st.stage(name)
        s.update(status="skipped", summary={"why": why}, key="")
        st.save()

    for name in STAGE_NAMES[1:stop_after + 1]:   # stages this run will redo show as waiting, not as last run's "done"
        if needs(name):
            st.stage(name).update(status="waiting", progress=[0, 0], step="")
    st.save()
    current = "ingest"
    try:
        # 1 ingest
        current = "ingest"
        begin("ingest", "Checking the take's files")
        if take.missing:
            raise ValueError("take is missing: " + ", ".join(take.missing))
        finish("ingest", {"files": len(take.files), "size_gb": round(sum(take.sizes.values()) / 1e9, 2), "status": take.status})
        # 2 sync
        current = "sync"
        if needs("sync"):
            begin("sync", "Pairing the eyes")
            from .calib import load_calibration
            cal0, _ = load_calibration(take.files, p)
            finish("sync", run_sync(take.files, out, p.start_s, p.max_seconds, p.chunk_s, cal0.timeshift_s, tick("sync")))
        sync = Sync.load(out / "sync.npz")
        chunks = json.loads((out / "chunks.json").read_text(encoding="utf-8"))
        if stop_after < STAGE_NAMES.index("calib"):
            return _done(st)
        # 3 calib
        current = "calib"
        if needs("calib"):
            begin("calib", "Choosing the calibration")
            finish("calib", run_calib(take.files, out, p, sync, tick("calib")))
        cal = load_used(out)
        if stop_after < STAGE_NAMES.index("depth"):
            return _done(st)
        # 4+5 depth and hands, one pass
        current = "depth"
        if needs("depth") or needs("hands"):
            begin("depth", "Matching the eyes")
            begin("hands", "Finding hands in both eyes")
            both = lambda n, total: (tick("depth")(n, total), tick("hands")(n, total))  # noqa: E731
            stats = run_perception(take.files, out, p, cfg.hands, sync, cal, chunks["start_s"], chunks["end_s"], both)
            if p.depth_engine == "off":
                skip("depth", "depth engine is off")
            else:
                finish("depth", stats.get("depth", {}))
            finish("hands", {"pairs": stats["pairs_analysed"], "seconds": stats["seconds"], "faces": stats.get("faces", 0),
                             **{s: {k: v for k, v in d.items() if k in ("seen", "stereo", "mono", "rejected", "hand_length_mm", "row_err_px")}
                                for s, d in stats["hands"].items()}})
        h = load_hands(out)
        if stop_after < STAGE_NAMES.index("gate"):
            return _done(st)
        # 6 gate
        current = "gate"
        if needs("gate"):
            begin("gate", "Measuring hand and head events")
            imu = None
            if (out / "imu.npz").exists():
                with np.load(out / "imu.npz", allow_pickle=False) as z:
                    imu = {k: z[k] for k in z.files}
            R_rect_imu = h["R1"] @ cal.T_cam0_imu[:3, :3]
            finish("gate", run_gate(out, h, imu, R_rect_imu, p, chunks))
        if stop_after < STAGE_NAMES.index("router"):
            return _done(st)
        # 7 router
        current = "router"
        if needs("router"):
            begin("router", "Deciding what each chunk needs")
            head_w = None
            if (out / "imu.npz").exists():
                from .kinematics import imu_signals
                with np.load(out / "imu.npz", allow_pickle=False) as z:
                    isig = imu_signals({k: z[k] for k in z.files}, h["R1"] @ cal.T_cam0_imu[:3, :3])
                head_w = (isig["t"], isig["w"])
            refiner = Refiner(take.files, sync, cal, p, cfg.hands, head_w=head_w).start()   # measures boundaries while the model labels
            finish("router", run_router(out, take.take_id, take.files, sync, cfg, h, task, tick("router"), refiner))
        if stop_after < STAGE_NAMES.index("export"):
            return _done(st)
        # 8 export
        current = "export"
        if needs("export"):
            begin("export", "Writing tables")
            written = [str(x.name) for x in export_tables(out)]
            if "labelstudio" in p.container:
                tick("export")("Writing Label Studio files", 0, 0)
                written.append(str(export_labelstudio(out, take.take_id, root, p).relative_to(out)))
            if "mcap" in p.container:
                tick("export")("Writing the MCAP file", 0, 0)
                written.append(str(export_take_mcap(out, take.take_id, take.files, sync, cal, p, progress=tick("export")).relative_to(out)))
            if p.rerun_export:
                import importlib.util
                if importlib.util.find_spec("rerun"):
                    from .export_rerun import export_take_rerun
                    tick("export")("Writing the Rerun recording", 0, 0)
                    long = (chunks["end_s"] - chunks["start_s"]) > 600
                    written.append(str(export_take_rerun(out, take.take_id, fps=1.0 if long else 2.0).relative_to(out)))
            finish("export", {"written": written})
        return _done(st)
    except Exception as e:  # noqa: BLE001 - recorded in the state for the monitor, then re-raised
        s = st.stage(current)
        s.update(status="failed", error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-2000:])
        for name in ("depth", "hands"):
            if current == "depth" and st.stage(name).get("status") == "running":
                st.stage(name).update(status="failed", error=s["error"])
        st.d.update(running=False, error=s["error"])
        st.save()
        raise


def _done(st: State) -> dict:
    st.d["running"] = False
    st.d["finished"] = time.time()
    st.save()
    return st.d
