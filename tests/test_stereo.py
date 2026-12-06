"""Stereo pipeline tests on a synthetic Trinet Stereo take (tests/synth_stereo.py). No real footage, no network."""
from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from egoannot.stereo.calib import make_rectifier, vertical_offset, refine_pitch_roll
from egoannot.stereo.config import StereoParams, load_stereo_config
from egoannot.stereo.hands3d import STEREO, frame_result
from egoannot.stereo.ingest import TakeWatcher, scan_folder
from egoannot.stereo.kinematics import run_gate
from egoannot.stereo.sync import Sync, imu_on_take, pair_eyes, video_frames
from egoannot.stereo.trinet import read_imu, read_tel, read_vts, reference_calibration

from tests.synth_stereo import FPS, T0_NS, TIMESHIFT_S, H, W, render_eye, texture, write_imu, write_take, write_tel, write_vts


@pytest.fixture(scope="module")
def take_dir(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("stereo") / "inbox" / "sample_x"
    write_take(d, seconds=3.0, drop=40)
    return d


def test_trinet_readers_round_trip_the_published_formats(tmp_path):
    write_vts(tmp_path / "a.vts", [0, 1, 2, 4])
    v = read_vts(tmp_path / "a.vts")
    assert v.version == 4 and v.fps == 30.0 and v.n == 4
    assert list(v.frames["frame_number"]) == [0, 1, 2, 4]
    assert v.frames["sof_ns"][3] - v.frames["sof_ns"][0] == int(round(4 * 1e9 / 30))
    assert int(v.frames["readout_us"][0]) == 26490
    write_imu(tmp_path / "a.imu", 1.0, spike_at_s=0.5)
    imu = read_imu(tmp_path / "a.imu")
    assert imu.version == 5 and imu.rate_hz == 400 and imu.n == int(1.2 * 400)
    assert np.allclose(imu.accel[0], [0, 0, -9.81], atol=1e-4) and imu.accel[:, 2].max() > 10
    write_tel(tmp_path / "a.tel", 3.0)
    tel = read_tel(tmp_path / "a.tel")
    assert len(tel) == 4 and tel["temp_milli_c"][1] == 45100 and tel["fps"][0] == 30


def test_eyes_are_paired_by_frame_number_through_drops_and_an_early_eye(tmp_path):
    write_vts(tmp_path / "L.vts", [1, 2, 3, 5, 6])        # left starts one frame late and drops frame 4
    write_vts(tmp_path / "R.vts", [0, 1, 2, 3, 4, 5, 6])
    iL, iR, info = pair_eyes(read_vts(tmp_path / "L.vts"), read_vts(tmp_path / "R.vts"), 5, 7)
    assert list(iL) == [0, 1, 2, 3, 4] and list(iR) == [1, 2, 3, 5, 6]
    assert info["left_only"] == 0 and info["right_only"] == 2 and info["start_offset_frames"] == 1


def test_imu_lines_up_with_frames_through_the_timeshift(take_dir):
    vl, vr = read_vts(take_dir / "take0001_L.vts"), read_vts(take_dir / "take0001_R.vts")
    iL, iR, _ = pair_eyes(vl, vr, vl.n, vr.n)
    sync = Sync(30.0, iL, iR, iL / 30.0, vl.frames["sof_ns"][iL].astype(np.uint64), np.zeros(len(iL), np.float32), vl.n, vr.n)
    d = imu_on_take(read_imu(take_dir / "take0001.imu"), sync, TIMESHIFT_S, 0.0, 3.0)
    # the jolt is at camera time of frame number 45. Take time follows the left video's own frames, which lack
    # frame numbers 0 (the right eye started first) and 40 (dropped), so frame 45 is left-video frame 43
    spike_t = d["t"][int(np.argmax(d["accel"][:, 2]))]
    assert abs(spike_t - 43 / 30.0) < 1.5 / 400
    assert d["t"][0] >= -1 / 30.0 - 1e-9   # samples before the first frame are dropped


def test_triangulated_hand_points_are_metric_to_a_few_millimetres():
    cal = reference_calibration("V5")
    rect = make_rectifier(cal, W, maps=False)
    rng = np.random.default_rng(1)
    X0 = np.c_[rng.uniform(-0.15, 0.15, 21), rng.uniform(-0.1, 0.15, 21), rng.uniform(0.3, 0.6, 21)]  # cam0 frame
    (K0, K1), _ = cal.scaled(W)
    pl = cv2.fisheye.projectPoints(X0.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K0, cal.D[0])[0].reshape(-1, 2)
    rv = cv2.Rodrigues(cal.R)[0]
    pr = cv2.fisheye.projectPoints(X0.reshape(-1, 1, 3), rv, cal.T, K1, cal.D[1])[0].reshape(-1, 2)
    dets_l = [{"side": "right", "conf": 0.9, "kp": pl / [W, H]}]
    dets_r = [{"side": "right", "conf": 0.9, "kp": pr / [W, H]}]
    res = frame_result(rect, dets_l, dets_r, StereoParams(), None, None)["right"]
    assert res["mode"] == STEREO and res["row"] < 0.5
    X = (rect.R1.T @ res["X"].T).T          # rectified frame -> cam0 frame
    err = np.linalg.norm(X - X0, axis=1)
    assert np.median(err) < 0.003 and err.max() < 0.01
    # a "hand" seen on different rows in the two eyes is not a 3D match
    bad = [{"side": "right", "conf": 0.9, "kp": (pr + [0, 40]) / [W, H]}]
    assert frame_result(rect, dets_l, bad, StereoParams(), None, None)["right"].get("mode") != STEREO


def test_calibration_check_flags_a_rotated_eye_and_refining_puts_rows_back():
    cal = reference_calibration("V5")
    tex = texture(3)
    frames = [(render_eye(cal, 0, tex=tex), render_eye(cal, 1, tex=tex))]
    good = vertical_offset(make_rectifier(cal, W), frames, 128, 1920)
    assert good["verdict"] == "OK", good
    tilt = cv2.Rodrigues(np.array([np.radians(0.6), 0, np.radians(0.3)]))[0]   # the unit differs from the calibration
    frames_t = [(render_eye(cal, 0, tex=tex), render_eye(cal, 1, R_extra=tilt, tex=tex))]
    off = vertical_offset(make_rectifier(cal, W), frames_t, 128, 1920)
    assert off["verdict"] in ("CHECK", "RECALIBRATE") and off["median_px"] > 3
    raw = off["_raw"]
    R, ref = refine_pitch_roll(cal, W, raw[0], raw[1], 1920)
    cal.R = R
    after = vertical_offset(make_rectifier(cal, W), frames_t, 128, 1920)
    assert after["median_px"] < 1.5 and after["median_px"] < off["median_px"] / 3


def _hands(t, aperture_mm, palm_z, gap_mm):
    n = len(t)
    X = np.full((n, 21, 3), np.nan)
    X[:, :, 2] = palm_z[:, None]
    X[:, :, 0] = 0.0
    X[:, :, 1] = 0.0
    X[:, 8, 0] = aperture_mm / 1000.0       # index tip away from the thumb tip (at the origin)
    X[:, 4, 0] = 0.0
    h = {"t": t}
    for s in ("left", "right"):
        vis = s == "right"
        h[f"X_{s}"] = X.copy() if vis else np.full((n, 21, 3), np.nan)
        h[f"mode_{s}"] = np.full(n, STEREO if vis else 0, np.int8)
        h[f"kpL_{s}"] = np.full((n, 21, 2), 0.5 if vis else np.nan)
        h[f"kpR_{s}"] = np.full((n, 21, 2), 0.5 if vis else np.nan)
        h[f"gap_{s}"] = gap_mm if vis else np.full(n, np.nan)
        h[f"conf_{s}"] = np.full(n, 0.9 if vis else 0.0)
    return h


def test_kinematic_gate_finds_grasp_contact_motion_and_impact_at_known_times(tmp_path):
    t = np.arange(0, 8, 0.2)
    ap = np.where(t < 2.0, 80.0, 30.0)                              # hand closes at 2 s
    z = np.where(t < 4.0, 0.5, 0.5 - np.clip(t - 4.0, 0, 1.0) * 0.4)  # palm moves 40 cm toward the camera 4-5 s
    gap = np.where((t >= 3.0) & (t < 6.0), 10.0, 200.0)             # fingertip on a surface 3-6 s
    imu_t = np.arange(-0.5, 8.5, 1 / 400)
    acc = np.tile([0, 0, -9.81], (len(imu_t), 1)).astype(float)
    acc[np.argmin(np.abs(imu_t - 6.5)):][:3, 2] += 25.0
    imu = {"t": imu_t, "accel": acc, "gyro": np.zeros_like(acc), "mag": np.zeros_like(acc), "temp": np.zeros(len(imu_t))}
    chunks = {"start_s": 0.0, "end_s": 8.0, "chunks": [{"id": 0, "start_s": 0.0, "end_s": 4.0}, {"id": 1, "start_s": 4.0, "end_s": 8.0}]}
    p = StereoParams()
    run_gate(tmp_path, _hands(t, ap, z, gap), imu, np.eye(3), p, chunks)
    ev = json.loads((tmp_path / "events.json").read_text())["events"]
    first = lambda k: min((e["t_s"] for e in ev if e["kind"] == k), default=None)  # noqa: E731
    assert abs(first("grasp") - 2.0) <= 0.4
    assert abs(first("contact_start") - 3.0) <= 0.4 and abs(first("contact_end") - 6.0) <= 0.6
    assert abs(first("motion_start") - 4.0) <= 0.6
    assert abs(first("impact") - 6.5) < 0.05
    assert all(e["id"].startswith("B") for e in ev)


def _client(seen):
    def respond(prompt, schema):
        seen.append(schema.__name__)
        if schema.__name__ == "SceneOut":
            return {"environment": "lab", "venue": "bench", "task": "test", "description": "x", "objects": [], "pii_flags": []}
        if schema.__name__ == "OutlineOut":
            return {"environment": "lab", "venue": "bench", "task": "test", "description": "x", "objects": ["block"], "pii_flags": [],
                    "steps": [{"t_s": 0.2, "step": "lift the block"}]}
        if schema.__name__ == "JudgeOut":
            items = [(int(ln.split()[1]), "LEFT hand" in ln) for ln in prompt.splitlines() if ln.startswith("Item ")]
            # the left hand is never in view: correct it; keep the right hand's first reading
            return {"items": [{"n": i, "choice": -1 if left else 0, "action": "out of view" if left else "", "verb": "absent" if left else "",
                               "object": "", "confidence": 0.9} for i, left in items]}
        if schema.__name__ == "StereoChunkOut":
            ids = [ln.strip().split(" = ")[0] for ln in prompt.splitlines() if ln.strip().startswith("B") and " = " in ln]
            return {"segments": [{"start": "S", "end": ids[0] if ids else "E", "instruction": "lift the block", "verb": "lift",
                                  "object": "block", "tool": "", "target": "", "state_change": "", "left_verb": "lift",
                                  "left_object": "block", "right_verb": "idle", "right_object": "", "confidence": 0.9}],
                    # the left hand is never in view: this claim must fail its check and be re-described
                    "left": [{"start": "S", "end": "E", "action": "lifting the block", "verb": "lift", "object": "block", "confidence": 0.9}],
                    "right": [{"start": "S", "end": ids[0] if ids else "E", "action": "closing on the block", "verb": "grasp",
                               "object": "block", "confidence": 0.9}]}
        if schema.__name__ == "HandRelabelOut":
            return {"visible": False, "action": "", "verb": "absent", "object": "", "confidence": 0.9}
        return {"is_manipulation": True, "instruction": "lift the block with the right hand", "verb": "lift", "object": "block",
                "tool": "", "target": "", "state_change": "", "left_verb": "idle", "left_object": "", "right_verb": "lift",
                "right_object": "block", "confidence": 0.8}
    from egoannot.vlm import MockClient
    return MockClient(respond)


def test_router_skips_idle_chunks_labels_activity_and_escalates_a_failed_check(tmp_path, take_dir):
    from egoannot.stereo.router import run_router
    t = np.arange(0, 2.0, 0.2)
    h = _hands(t, np.where(t < 1.0, 80.0, 30.0), np.full(len(t), 0.5), np.full(len(t), 200.0))
    for k in list(h):
        if k != "t" and k.endswith("_right"):
            h[k][t >= 1.0] = np.nan if h[k].dtype.kind == "f" else 0   # no hands at all in the second second
    vl = read_vts(take_dir / "take0001_L.vts")
    sync = Sync(30.0, np.arange(vl.n), np.arange(vl.n), np.arange(vl.n) / 30.0, vl.frames["sof_ns"].astype(np.uint64),
                np.zeros(vl.n, np.float32), vl.n, vl.n)
    chunks = {"start_s": 0.0, "end_s": 2.0, "chunks": [{"id": 0, "start_s": 0.0, "end_s": 1.0}, {"id": 1, "start_s": 1.0, "end_s": 2.0}]}
    run_gate(tmp_path, h, None, np.eye(3), StereoParams(), chunks)
    cfg = load_stereo_config(None, {"vlm_provider": "mock", "vlm_fps": 4.0})
    cfg.vlm.cache_dir = str(tmp_path / "cache")
    files = {r: str(p) for r, p in scan_folder(take_dir)[0].files.items()}
    seen: list[str] = []
    res = run_router(tmp_path, "t", files, sync, cfg, h, "test", client=_client(seen))
    log = [json.loads(x) for x in (tmp_path / "router_log.jsonl").read_text().splitlines()]
    assert log[1]["decision"] == "idle"                    # no hands, no events: no model call for it
    assert log[0]["decision"] == "escalate"                # label said the left hand lifts; only the right hand moved
    assert seen.count("StereoChunkOut") == 1 and "RelabelOut" in seen
    assert seen.count("JudgeOut") == 1 and "HandRelabelOut" not in seen     # doubtful hand actions: one batched judge call
    assert seen[0] == "OutlineOut"                                          # the take-wide outline comes first
    ann = json.loads((tmp_path / "annotation.json").read_text())
    assert ann["segments"][0]["escalated"] and ann["segments"][0]["hand_actions"][1]["verb"] == "lift"
    assert res["steps"] == 1
    lanes = json.loads((tmp_path / "hand_actions.json").read_text())
    for side in ("left", "right"):          # each hand's lane covers the whole stretch with no gaps or overlaps
        lane = lanes[side]
        assert lane[0]["start_s"] == 0.0 and abs(lane[-1]["end_s"] - 2.0) < 1e-6
        assert all(abs(a["end_s"] - b["start_s"]) < 1e-6 for a, b in zip(lane, lane[1:]))
        assert all(x["end_frame"] > x["start_frame"] == round(x["start_s"] * 30) for x in lane)
    assert all(x["verb"] == "absent" for x in lanes["left"])                      # never seen: out of view, even where the model claimed a lift
    assert lanes["left"][0]["escalated"]
    first = lanes["right"][0]
    assert first["verb"] == "grasp" and first["source"] == "vlm" and first["end_event"].startswith("B")
    assert lanes["right"][-1]["action"] == "out of view"                           # no hands in the second second


def test_whole_take_runs_with_no_model_and_writes_mcap_and_label_studio(tmp_path, take_dir, monkeypatch):
    from mcap.reader import make_reader
    from egoannot.stereo.orchestrator import run_take
    monkeypatch.chdir(tmp_path)
    take = scan_folder(take_dir)[0]
    assert take.status == "ready" and not take.missing and take.info["task"] == "synthetic task"
    cfg = load_stereo_config(None, {"vlm_provider": "none", "target_fps": 10, "chunk_s": 1.5, "max_seconds": 0})
    cfg.hands.model_path = str(Path(__file__).resolve().parents[1] / "models" / "hand_landmarker.task")
    state = run_take(take, cfg, tmp_path)
    assert all(state["stages"][s]["status"] == "done" for s in ("ingest", "sync", "calib", "depth", "hands", "gate", "router", "export")), state["stages"]
    out = tmp_path / "output_stereo" / take.take_id
    health = json.loads((out / "health.json").read_text())
    pair = next(c for c in health["checks"] if c["name"] == "eyes paired")
    assert "2 right-only" in pair["detail"] and "start offset 1 frames" in pair["detail"]   # frame 0 and the dropped 40
    cal = state["stages"]["calib"]["summary"]
    assert cal["source"] == "reference" and cal["verdict"] == "OK" and cal["hardware_version"] == "V5"
    depth = state["stages"]["depth"]["summary"]
    assert depth["valid"] > 0.5 and abs(depth["median_m"] - 0.8) < 0.08   # the plane is 0.8 m away
    with (out / "exports" / f"{take.take_id}.mcap").open("rb") as f:
        topics = {c.topic for c in make_reader(f).get_summary().channels.values()}
    assert {"/cam0/image", "/cam1/image", "/imu", "/depth", "/tf_static", "/hands3d", "/robophi/chunk",
            "/robophi/left_action", "/robophi/right_action"} <= topics
    import pandas as pd
    import importlib.util
    if importlib.util.find_spec("rerun"):
        assert (out / "exports" / f"{take.take_id}.rrd").stat().st_size > 10_000      # the Rerun recording
    cols = pd.read_parquet(out / "exports" / "hands3d.parquet").columns
    assert {"task", "step", "left_action", "right_action", "left_verb", "right_object"} <= set(cols)
    lanes = json.loads((out / "hand_actions.json").read_text())
    assert lanes["left"] and lanes["left"][0]["action"] == "out of view"          # no hands in the synthetic scene
    tasks = json.loads((out / "exports" / "labelstudio" / "tasks.json").read_text())
    assert tasks[0]["data"]["video"].endswith("proxy_L.mp4") and tasks[0]["predictions"][0]["model_version"].startswith("robophi-stereo")
    assert "<TimelineLabels name=\"steps\"" in (out / "exports" / "labelstudio" / "config.xml").read_text()
    # a second run reuses every finished stage
    t0 = time.time()
    state2 = run_take(take, cfg, tmp_path)
    assert time.time() - t0 < 10 and state2["stages"]["depth"]["finished"] == state["stages"]["depth"]["finished"]


def test_watcher_waits_for_copies_to_finish(tmp_path, take_dir):
    import shutil
    inbox = tmp_path / "inbox"
    shutil.copytree(take_dir, inbox / "card", copy_function=shutil.copy)   # fresh modification times, like a copy in progress
    w = TakeWatcher([inbox], tmp_path / "takes.json", settle_s=10)
    now = time.time()
    t = w.scan(now)[0]
    assert t.status == "copying"                     # just written
    assert w.scan(now + 11)[0].status == "ready"
    with (inbox / "card" / "take0001.tel").open("ab") as f:
        f.write(bytes(24))                         # still growing
    assert w.scan(now + 12)[0].status == "copying"
    assert w.scan(now + 23)[0].status == "ready"
    old = TakeWatcher([inbox], tmp_path / "takes2.json", settle_s=10)
    assert old.scan(now + 60)[0].status == "ready"   # first seen long after the copy: ready at once
    (inbox / "card" / "take0001.imu").unlink()
    t = w.scan(now + 40)[0]
    assert t.status != "incomplete" and "imu" in t.limited          # no IMU: runs, with less
    next((inbox / "card").glob("take0001_R*.mp4")).unlink()
    assert w.scan(now + 41)[0].status == "incomplete"                # no right eye: cannot run


def test_stereo_studio_api_and_jobs_run_alongside_single_camera_jobs(tmp_path, take_dir, monkeypatch):
    import shutil
    from fastapi.testclient import TestClient
    from egoannot.studio import jobs as jobs_mod
    from egoannot.studio.server import create_app
    root = tmp_path / "proj"
    (root / "configs").mkdir(parents=True)
    (root / "configs" / "samples.yaml").write_text("{}", encoding="utf-8")
    (root / "configs" / "stereo.yaml").write_text("inbox: [samples_stereo]\nout_dir: output_stereo\n", encoding="utf-8")
    shutil.copytree(take_dir, root / "samples_stereo" / "s1")
    real_popen = subprocess.Popen
    monkeypatch.setattr(jobs_mod.subprocess, "Popen", lambda cmd, **kw: real_popen([sys.executable, "-c", "import time; time.sleep(4)"], **kw))
    app = create_app(root)
    c = TestClient(app)
    st = c.get("/api/stereo/status").json()
    assert [s["id"] for s in st["stages"]][:3] == ["ingest", "sync", "calib"]
    app.state.stereo.watcher.settle_s = 0
    takes = c.post("/api/stereo/takes/scan").json()
    assert len(takes) == 1 and takes[0]["status"] == "ready"
    tid = takes[0]["take_id"]
    assert c.put("/api/stereo/params", json={"proximity_mm": 30}).json()["proximity_mm"] == 30
    assert c.post("/api/stereo/presets", json={"name": "close work", "params": {"target_fps": 10}}).json() == ["close work"]
    assert c.get("/api/stereo/presets/close work").json()["target_fps"] == 10
    assert c.delete("/api/stereo/presets/close work").json() == []
    assert c.post(f"/api/stereo/takes/{tid}/run", json={"from_stage": "nope"}).status_code == 400
    sj = c.post(f"/api/stereo/takes/{tid}/run", json={}).json()
    mj = app.state.runner.submit("render", "mono render", "x", ["render", "output"])
    both = False
    for _ in range(40):
        time.sleep(0.1)
        s1 = app.state.stereo.runner.jobs[sj["id"]].status
        s2 = app.state.runner.jobs[mj.id].status
        if s1 == "running" and s2 == "running":
            both = True
            break
    assert both, "a stereo job and a single-camera job should run at the same time"
    assert c.post(f"/api/stereo/takes/{tid}/run", json={}).status_code == 409
    assert c.get(f"/api/stereo/takes/{tid}/exports/../../x").status_code == 404


def _hand_points(z=0.5):
    """A flat-ish synthetic hand (metres, left rectified frame): palm at depth z, fingers curling 2-4 cm closer."""
    rng = np.random.default_rng(2)
    X = np.zeros((21, 3))
    base = {0: (0, 0.06), 5: (-0.035, -0.02), 9: (-0.01, -0.03), 13: (0.015, -0.025), 17: (0.035, -0.015)}
    for j, (x, y) in base.items():
        X[j] = (x, y, z)
    for f, chain in enumerate(([1, 2, 3, 4], [6, 7, 8], [10, 11, 12], [14, 15, 16], [18, 19, 20])):
        start = X[0] if f == 0 else X[chain[0] - 1]
        for m, j in enumerate(chain, 1):
            X[j] = start + m * np.array([-0.02 if f == 0 else 0.0, -0.025, -0.012]) + rng.normal(0, 0.001, 3)
    return X


def test_anchored_finger_depth_keeps_bone_lengths_steady_under_keypoint_noise():
    from egoannot.stereo.hands3d import BONES, bone_lengths
    cal = reference_calibration("V5")
    rect = make_rectifier(cal, W, maps=False)
    X0 = _hand_points(0.5)
    cx, cy = rect.c
    uvl = np.c_[X0[:, 0] * rect.f / X0[:, 2] + cx, X0[:, 1] * rect.f / X0[:, 2] + cy]
    uvr = np.c_[(X0[:, 0] - rect.baseline_m) * rect.f / X0[:, 2] + cx, uvl[:, 1]]
    # rectified -> raw pixels so the detections look like MediaPipe's (normalised raw-image coordinates)
    raw_l, raw_r = rect.raw_points(uvl, 0), rect.raw_points(uvr, 1)
    rng = np.random.default_rng(5)
    rel = X0[:, 2] - X0[[0, 5, 9, 13, 17], 2].mean()
    spreads = {}
    for mode in ("per_point", "anchored"):
        devs, errs = [], []
        for _ in range(20):
            noisy_r = raw_r + rng.normal(0, 1.0, raw_r.shape)       # ~1 px disagreement between the eyes
            dl = {"side": "left", "conf": 0.9, "kp": raw_l / [W, H], "kp3d": np.c_[X0[:, :2], rel]}
            dr = {"side": "left", "conf": 0.9, "kp": noisy_r / [W, H], "kp3d": np.c_[X0[:, :2], rel]}
            res = frame_result(rect, [dl], [dr], StereoParams(hand_depth=mode), None, None)["left"]
            assert res["mode"] == STEREO
            L = bone_lengths(res["X"])
            devs.append(np.nanmedian(np.abs(L / bone_lengths(X0) - 1)))
            errs.append(np.nanmedian(np.linalg.norm(res["X"] - X0, axis=1)))
        spreads[mode] = (float(np.median(devs)), float(np.median(errs)))
    assert spreads["anchored"][0] < 0.08 and spreads["anchored"][0] < spreads["per_point"][0] / 2
    assert spreads["anchored"][1] < 0.012                          # joints within about a centimetre


def test_hand_seen_only_by_the_right_eye_is_placed_from_the_depth_map():
    from egoannot.stereo.hands3d import MONO
    cal = reference_calibration("V5")
    rect = make_rectifier(cal, W, maps=False)
    drect = make_rectifier(cal, 640, maps=False)
    X0 = _hand_points(0.45)
    cx, cy = rect.c
    uvr = np.c_[(X0[:, 0] - rect.baseline_m) * rect.f / X0[:, 2] + cx, X0[:, 1] * rect.f / X0[:, 2] + cy]
    raw_r = rect.raw_points(uvr, 1)
    depth = np.full((360, 640), 1.2, np.float32)                     # the bench behind
    duv = np.c_[X0[:, 0] * drect.f / X0[:, 2] + drect.c[0], X0[:, 1] * drect.f / X0[:, 2] + drect.c[1]]
    x0, y0 = np.floor(duv.min(0)).astype(int) - 6
    x1, y1 = np.ceil(duv.max(0)).astype(int) + 6
    depth[y0:y1, x0:x1] = 0.45                                       # the hand, as the depth map sees it from the left eye
    rel = X0[:, 2] - X0[[0, 5, 9, 13, 17], 2].mean()
    dr = {"side": "left", "conf": 0.9, "kp": raw_r / [W, H], "kp3d": np.c_[X0[:, :2], rel]}
    res = frame_result(rect, [], [dr], StereoParams(), depth, drect)["left"]
    assert res["mode"] == MONO
    assert np.median(np.linalg.norm(res["X"] - X0, axis=1)) < 0.015


def test_contact_edges_are_re_measured_to_the_frame_where_the_gap_crosses_the_trigger():
    from egoannot.stereo.refine import _measure
    p = StereoParams()
    t = np.arange(10.0, 10.6, 1 / 30)
    gaps = np.where(t >= 10.3 - 1e-9, 20.0, 80.0)            # the fingertip reaches the surface at 10.3 s
    new = _measure({"kind": "contact_start", "t_s": 10.4}, t, [], [], [], p, list(gaps))
    assert abs(new - 10.3) < 1e-6
    gaps_end = np.where(t >= 10.2 - 1e-9, 90.0, 10.0)
    assert abs(_measure({"kind": "contact_end", "t_s": 10.1}, t, [], [], [], p, list(gaps_end)) - 10.2) < 1e-6
    assert _measure({"kind": "contact_start", "t_s": 10.4}, t, [], [], [], p, [np.nan] * len(t)) is None


def _project(cal, X0, width=1920):
    (K0, K1), _ = cal.scaled(width)
    pl = cv2.fisheye.projectPoints(X0.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K0, cal.D[0])[0].reshape(-1, 2)
    pr = cv2.fisheye.projectPoints(X0.reshape(-1, 1, 3), cv2.Rodrigues(cal.R)[0], cal.T, K1, cal.D[1])[0].reshape(-1, 2)
    return pl / [width, width * 9 / 16], pr / [width, width * 9 / 16]


def test_epipolar_guide_passes_through_the_same_point_in_the_other_eye():
    from egoannot.stereo.goldset import epipolar
    cal = reference_calibration("V5")
    X0 = np.array([[0.08, 0.12, 0.45], [-0.2, 0.05, 0.9], [0.0, 0.25, 0.3]])
    nl, nr = _project(cal, X0)
    for a, b in zip(nl, nr):
        curve = np.asarray(epipolar(cal, "L", *a)) * [1920, 1080]
        assert np.min(np.linalg.norm(curve - b * [1920, 1080], axis=1)) < 6          # samples every few px along the curve
        back = np.asarray(epipolar(cal, "R", *b)) * [1920, 1080]
        assert np.min(np.linalg.norm(back - a * [1920, 1080], axis=1)) < 6


def test_clicked_points_triangulate_to_metric_gold_and_score_the_machine_in_mm(tmp_path):
    from egoannot.stereo import goldset as G
    cal = reference_calibration("V5")
    rect = make_rectifier(cal, W, maps=False)
    X0 = _hand_points(0.45)                                   # in the rectified left frame
    Xc = (rect.R1.T @ X0.T).T                                  # -> camera-0 frame, for projecting into the raw eyes
    nl, nr = _project(cal, Xc)
    n = 3
    h = {"t": np.arange(n) * 0.2, "k": np.arange(n)}
    for s in ("left", "right"):
        vis = s == "right"
        h[f"mode_{s}"] = np.full(n, STEREO if vis else 0, np.int8)
        h[f"kpL_{s}"] = np.repeat(nl[None], n, 0) if vis else np.full((n, 21, 2), np.nan)
        h[f"kpR_{s}"] = np.repeat(nr[None], n, 0) if vis else np.full((n, 21, 2), np.nan)
        h[f"X_{s}"] = np.repeat((X0 + [0.005, 0, 0])[None], n, 0) if vis else np.full((n, 21, 3), np.nan)   # machine 5 mm off
    frames = G.check_frames(tmp_path, h)
    assert len(frames) == n and frames == G.check_frames(tmp_path, h)                 # fixed after the first call
    pts = [{"L": nl[j].tolist(), "R": nr[j].tolist()} for j in G.POINTS]
    pts[2] = {"L": nl[8].tolist(), "R": None}                                         # index tip hidden from the right eye
    ans = G.save_answer3d(tmp_path, 0, {"left": {"visible": False}, "right": {"visible": True, "points": pts}, "from_machine": False}, rect)
    gold_x = np.array([p["X"] for p in ans["right"]["X"] if p])
    want = X0[[j for k, j in enumerate(G.POINTS) if k != 2]]
    assert len(gold_x) == 5 and np.abs(gold_x - want).max() < 0.002                   # metric gold within 2 mm
    acc = G.score_hands3d(h, G.load_sgold(tmp_path))
    s = G._summary3d(acc)
    assert s["frames"] == 1 and s["found"] == 1.0 and s["false_hands"] == 0 and s["points"] == 5
    assert abs(s["point_error_mm"] - 5.0) < 2.0 and s["point_error_mm_from_scratch"] is not None
    with pytest.raises(ValueError):
        G.save_answer3d(tmp_path, 0, {"left": {"visible": True, "points": []}, "right": {"visible": False}}, rect)


def test_hand_action_gold_needs_every_model_action_decided_and_scores_timing(tmp_path):
    from egoannot.stereo import goldset as G
    lanes = {"task": "t", "fps": 30.0, "left": [
        {"id": "L0000", "hand": "left", "start_s": 0.0, "end_s": 2.0, "action": "holding the tongs", "verb": "hold", "object": "tongs", "source": "vlm"},
        {"id": "L0001", "hand": "left", "start_s": 2.0, "end_s": 4.0, "action": "idle", "verb": "idle", "object": "", "source": "fill"}],
        "right": [
        {"id": "R0000", "hand": "right", "start_s": 0.0, "end_s": 1.0, "action": "idle", "verb": "idle", "object": "", "source": "fill"},
        {"id": "R0001", "hand": "right", "start_s": 1.0, "end_s": 2.5, "action": "picking up a cylinder", "verb": "grasp", "object": "cylinder", "source": "vlm"},
        {"id": "R0002", "hand": "right", "start_s": 2.5, "end_s": 4.0, "action": "pushing the tray", "verb": "push", "object": "tray", "source": "vlm"}]}
    (tmp_path / "hand_actions.json").write_text(json.dumps(lanes))
    r = G.save_hand_review(tmp_path, lanes, {"items": {"L0000": {"decision": "accepted"}}}, 10.0)
    with pytest.raises(ValueError, match="2 hand actions still"):
        G.freeze_hand_actions(tmp_path, lanes, r)
    r = G.save_hand_review(tmp_path, lanes, {
        "items": {"L0000": {"decision": "accepted"},
                  "R0001": {"decision": "accepted", "start_s": 1.1, "verb": "lift"},       # edge 100 ms later, verb corrected
                  "R0002": {"decision": "rejected"},
                  "L9999": {"decision": "accepted"}},                                     # not an item: dropped
        "added": {"a1": {"hand": "left", "start_s": 2.5, "end_s": 3.5, "action": "", "verb": "release", "object": "tongs"}}}, 10.0, base_version=1)
    assert "L9999" not in r["items"] and r["version"] == 2
    with pytest.raises(ValueError, match="without a description"):
        G.freeze_hand_actions(tmp_path, lanes, r)
    r["added"]["a1"]["action"] = "putting the tongs down"
    r = G.save_hand_review(tmp_path, lanes, r, 10.0)
    with pytest.raises(ValueError, match="saved elsewhere"):
        G.save_hand_review(tmp_path, lanes, r, 10.0, base_version=1)
    gold = G.freeze_hand_actions(tmp_path, lanes, r)
    assert gold["machine_actions"] == 3 and gold["rejected"] == 1
    assert [x["id"] for x in gold["items"]["left"]] == ["L0000", "a1"] and gold["items"]["right"][0]["verb_changed"]
    acc = G.score_hand_actions(lanes, gold, 30.0)
    s = G._summary_actions(acc, {"machine_actions": 3, "rejected": 1, "kept": 2, "description_kept": 2, "added": 1}, 30.0)
    assert s["matched"] == 2 and s["precision"] == round(2 / 3, 4) and s["recall"] == round(2 / 3, 4)
    assert s["verb_accuracy"] == 0.5 and s["object_accuracy"] == 1.0
    assert s["edge_error_ms"]["median"] == 0.0 and s["edge_error_ms"]["within_100ms"] == 1.0
    assert 0 < s["frame_verb_agreement"] < 1


def test_stereo_gold_routes_review_freeze_check_frames_and_accuracy(tmp_path, take_dir, monkeypatch):
    import shutil
    from fastapi.testclient import TestClient
    from egoannot.stereo.orchestrator import run_take
    from egoannot.stereo.ingest import scan_folder
    from egoannot.studio.server import create_app
    root = tmp_path / "proj"
    (root / "configs").mkdir(parents=True)
    (root / "configs" / "samples.yaml").write_text("{}", encoding="utf-8")
    (root / "configs" / "stereo.yaml").write_text("inbox: [samples_stereo]\nout_dir: output_stereo\n", encoding="utf-8")
    shutil.copytree(take_dir, root / "samples_stereo" / "s1")
    monkeypatch.chdir(root)
    cfg = load_stereo_config(None, {"vlm_provider": "none", "target_fps": 10, "chunk_s": 1.5, "max_seconds": 0})
    cfg.hands.model_path = str(Path(__file__).resolve().parents[1] / "models" / "hand_landmarker.task")
    take = scan_folder(root / "samples_stereo" / "s1")[0]
    run_take(take, cfg, root)
    app = create_app(root)
    app.state.stereo.watcher.settle_s = 0
    c = TestClient(app)
    tid = c.post("/api/stereo/takes/scan").json()[0]["take_id"]
    g = c.get(f"/api/stereo/takes/{tid}/gold").json()
    n = g["steps"]["machine"]
    assert g["steps"]["undecided"] == n and g["hands3d"]["checked"] == 0
    if n:
        assert c.post(f"/api/stereo/takes/{tid}/gold/steps").status_code == 400                # undecided steps: not gold yet
    ann = json.loads((root / "output_stereo" / tid / "annotation.json").read_text())
    steps = {s["segment_id"]: {"decision": "accepted", "instruction": "lift the block"} for s in ann["segments"]}
    g = c.post(f"/api/stereo/takes/{tid}/review", json={"base_version": 0, "steps": steps,
                                                        "added": {"h1": {"start_s": 0.1, "end_s": 0.6, "instruction": "reach for the block"}}}).json()
    assert g["steps"]["undecided"] == 0
    assert c.post(f"/api/stereo/takes/{tid}/review", json={"base_version": 0, "steps": {}}).status_code == 409  # stale version
    g = c.post(f"/api/stereo/takes/{tid}/gold/steps").json()
    assert g["steps"]["gold"]["n"] == n + 1
    fr = c.get(f"/api/stereo/takes/{tid}/gold/frames").json()
    assert len(fr["frames"]) >= 3 and fr["points"][0] == "wrist"
    img = c.get(f"/api/stereo/takes/{tid}/gold/frames/0/R")
    assert img.status_code == 200 and img.headers["content-type"] == "image/jpeg"
    curve = c.get(f"/api/stereo/takes/{tid}/gold/epipolar", params={"eye": "L", "x": 0.5, "y": 0.5}).json()["curve"]
    assert len(curve) > 10
    pts = [{"L": [0.5, 0.5], "R": curve[len(curve) // 2]}] + [{"L": [0.5, 0.52], "R": None}] * 5
    a = c.post(f"/api/stereo/takes/{tid}/gold/frames/0", json={"left": {"visible": True, "points": pts}, "right": {"visible": False}}).json()
    assert a["left"]["X"][0]["row_px"] < 1.0 and 0.1 < a["left"]["X"][0]["X"][2] < 1.5 and a["left"]["X"][1] is None
    assert c.post(f"/api/stereo/takes/{tid}/gold/frames/0", json={"left": {"visible": True, "points": []}, "right": {"visible": False}}).status_code == 400
    acc = c.get("/api/stereo/accuracy").json()
    assert acc["takes"] == 1 and acc["steps"]["segment"]["gold"] == n + 1
    assert acc["hands3d"]["frames"] == 1 and acc["hands3d"]["false_hands"] == 0 and acc["hands3d"]["missed"] == 1   # synthetic scene: no hands found


# ---------------------------------------------------------------- accuracy and speed pass (Nov 22)

def test_bracket_edges_are_the_frame_the_new_state_settles_from():
    from egoannot.stereo.refine import _measure
    p = StereoParams()
    t = 10.0 + np.arange(7) / 30                                     # previous analysed frame .. event frame
    # a one-frame flicker early in the bracket is not the edge: the edge is where the touch holds through the event
    gaps = [80, 30, 80, 80, 20, 20, 20]
    assert abs(_measure({"kind": "contact_start", "t_s": t[-1]}, t, [], [], [], p, gaps) - t[4]) < 1e-9
    # the whole bracket already in contact: the edge is earlier than measured, keep the analysis-rate time
    assert _measure({"kind": "contact_start", "t_s": t[-1]}, t, [], [], [], p, [20] * 7) is None
    # the event frame itself disagrees: keep
    assert _measure({"kind": "contact_start", "t_s": t[-1]}, t, [], [], [], p, [80] * 6 + [60]) is None
    seen = [False, False, False, True, True, True, True]
    assert abs(_measure({"kind": "hand_enter", "t_s": t[-1]}, t, [], [], seen, p) - t[3]) < 1e-9
    # exit: the event frame is the last analysed frame the hand was seen; the bracket runs to the next one
    seen = [True, True, False, True, False, False, False]
    assert abs(_measure({"kind": "hand_exit", "t_s": t[0]}, t, [], [], seen, p) - t[3]) < 1e-9
    assert _measure({"kind": "hand_exit", "t_s": t[0]}, t, [], [], [True] * 7, p) is None


def test_refiner_measures_only_bracket_frames_and_shares_them(monkeypatch):
    from egoannot.stereo import refine as R
    sync = type("S", (), {"t": np.arange(300) / 30, "fps": 30.0, "iL": np.arange(300), "iR": np.arange(300)})()
    p = StereoParams(depth_engine="off")
    r = R.Refiner.__new__(R.Refiner)
    r.sync, r.p, r.step, r.engine, r.max_shift = sync, p, 6, None, 0.3
    r.out, r.cache, r.pending, r._pos = {}, {}, {}, -1
    r._obj_pending, r._obj_req, r.objects = [], {}, {}
    got = []
    monkeypatch.setattr(R.Refiner, "_measure_frames", lambda self, need: got.extend(k for k, _ in need))
    r._batch([{"id": "B1", "t_s": 2.0, "kind": "hand_enter", "hand": "left"},
              {"id": "B2", "t_s": 2.1, "kind": "hand_exit", "hand": "left"},
              {"id": "B3", "t_s": 5.0, "kind": "contact_start", "hand": "right"},     # no depth: kept as measured
              {"id": "B4", "t_s": 9.0, "kind": "motion_start", "hand": "right"}], hold_from=8.0)
    assert r.out["B3"] == (5.0, "kept")
    assert "B4" in r.pending and "B4" not in r.out                    # held for the next batch
    k = int(np.searchsorted(sync.t, 2.0 - 1e-6))
    assert got == sorted(set(got))                                     # each frame once, in order
    assert set(range(k - 8, k + 10)) >= set(got) >= set(range(k - 6, k + 3 + 6))
    assert len(got) <= 2 + 6 + 1 + 9                                    # warm-up + bracket(s), not a second either side


def test_cross_eye_recovery_keeps_only_a_hand_on_the_same_rows():
    from egoannot.stereo.finder import HandFinder
    cal = reference_calibration("V5")
    rect = make_rectifier(cal, W, maps=False)
    p = StereoParams()
    rng = np.random.default_rng(1)
    X0 = np.c_[rng.normal(0, 0.03, (21, 2)) + [0.05, 0.08], 0.45 + rng.normal(0, 0.01, 21)]
    (K0, K1), _ = cal.scaled(W)
    pl = cv2.fisheye.projectPoints(X0.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K0, cal.D[0])[0].reshape(-1, 2)
    pr = cv2.fisheye.projectPoints(X0.reshape(-1, 1, 3), cv2.Rodrigues(cal.R)[0], cal.T, K1, cal.D[1])[0].reshape(-1, 2)
    f = HandFinder.__new__(HandFinder)
    f.rect, f.p = rect, p
    true_r = {"conf": 0.4, "kp": pr / [W, H], "kp3d": None}
    wrong = {"conf": 0.9, "kp": (pr + [0, 40]) / [W, H], "kp3d": None}       # a hand-like blob 40 px lower
    f._detect_crop = lambda img, box: [wrong, true_r]
    got = f._cross_eye(None, {"side": "left", "kp": pl / [W, H]}, 0, 0.45)
    assert got is not None and got["recovered"] == "cross_eye" and np.allclose(got["kp"], true_r["kp"])
    f._detect_crop = lambda img, box: [wrong]
    assert f._cross_eye(None, {"side": "left", "kp": pl / [W, H]}, 0, 0.45) is None


def test_one_eye_hands_at_the_wrong_distance_fail_the_bone_check():
    from egoannot.stereo.hands3d import MONO, REJECTED, bone_check
    rng = np.random.default_rng(0)
    base = rng.normal(0, 0.04, (21, 3)) + [0, 0, 0.5]
    X = np.repeat(base[None], 20, 0) + rng.normal(0, 0.0005, (20, 21, 3))
    mode = np.full(20, STEREO, np.int8)
    mode[15:] = MONO
    X[17] = (X[17] - X[17].mean(0)) * 1.6 + X[17].mean(0)               # read off the wrong surface: every bone 60% too long
    new, st = bone_check(X, mode, 0.25)
    assert new[17] == REJECTED and (new[15:17] == MONO).all() and (new[18:] == MONO).all()
    assert st["mono_rejected_frames"] == 1


def test_label_checks_catch_a_moving_idle_hand_and_an_action_copied_to_the_far_hand():
    from egoannot.stereo.handlanes import HandAction, check_action, cross_hand_check
    p = StereoParams()
    t = np.arange(0, 10, 0.2)
    n = len(t)
    h = {"t": t, "mode_left": np.full(n, STEREO), "kpL_left": np.zeros((n, 21, 2)), "kpR_left": np.zeros((n, 21, 2)),
         "mode_right": np.full(n, STEREO), "kpL_right": np.zeros((n, 21, 2)), "kpR_right": np.zeros((n, 21, 2))}
    sig = {"t": t, "speed_left": np.full(n, 400.0), "speed_right": np.full(n, 10.0),
           "palm_left": np.tile([-0.25, 0.1, 0.5], (n, 1)), "palm_right": np.tile([0.25, 0.1, 0.5], (n, 1))}
    idle = HandAction(id="", hand="left", start_s=0, end_s=4, action="resting", verb="idle", source="vlm", confidence=0.9)
    check_action(idle, h, sig, [], p)
    assert any(c.name == "idle_measured" and c.status == "fail" for c in idle.checks) and idle.needs_review
    a = HandAction(id="", hand="left", start_s=5, end_s=9, action="Holding the tongs", verb="hold", source="vlm", confidence=0.9)
    b = HandAction(id="", hand="right", start_s=5, end_s=9, action="holding the  tongs", verb="hold", source="vlm", confidence=0.9)
    assert cross_hand_check({"left": [a], "right": [b]}, sig) == 2                  # palms 50 cm apart
    assert all(any(c.name == "same_as_other_hand" for c in x.checks) for x in (a, b))
    sig["palm_right"] = np.tile([-0.1, 0.1, 0.5], (n, 1))                          # 15 cm: one object, two hands
    c = HandAction(id="", hand="left", start_s=5, end_s=9, action="holding the tray", verb="hold", source="vlm", confidence=0.9)
    d = HandAction(id="", hand="right", start_s=5, end_s=9, action="holding the tray", verb="hold", source="vlm", confidence=0.9)
    assert cross_hand_check({"left": [c], "right": [d]}, sig) == 0


def test_model_frames_come_from_the_proxy_only_when_it_lines_up_with_the_take(tmp_path):
    from egoannot.schema import ClipMeta
    from egoannot.stereo.router import sheet_meta
    meta = ClipMeta(clip_id="t", path="orig.mp4", duration_s=10, fps=30.0, width=1920, height=1080, n_frames=300, analysis_fps=5)
    (tmp_path / "proxy_L.mp4").write_bytes(b"x")
    (tmp_path / "proxy.json").write_text(json.dumps({"fps": 15.0, "t": [i / 15 for i in range(150)], "width": 640}))
    m = sheet_meta(meta, tmp_path)
    assert m.path.endswith("proxy_L.mp4") and m.fps == 15.0 and m.n_frames == 150 and (m.width, m.height) == (640, 360)
    (tmp_path / "proxy.json").write_text(json.dumps({"fps": 15.0, "t": [5 + i / 15 for i in range(150)], "width": 640}))
    assert sheet_meta(meta, tmp_path).path == "orig.mp4"                           # starts at 5 s: frame numbers would not match


def test_proxy_frames_between_analysed_pairs_are_searched_for_faces_only_near_a_face(tmp_path, monkeypatch):
    from egoannot.stereo import perceive as P
    calls = []

    class Det:
        def __init__(self, **kw):
            pass

        def detect(self, img):
            calls.append(int(img[0, 0, 0]))
            return np.zeros((0, 4)), np.zeros(0)
    monkeypatch.setattr(P, "FaceDetector", Det)
    monkeypatch.setattr(P, "_writer", lambda *a, **k: type("Wr", (), {"write": lambda s, i: None, "release": lambda s: None})())
    px = P._Proxies(tmp_path, 15, "h264")

    def img(v):
        return np.full((4, 4, 3), v, np.uint8)
    face = np.array([[0.1, 0.1, 0.2, 0.2]])
    none = np.zeros((0, 4))
    for v in (1, 2):
        px.add(v / 15, {"L": img(v), "R": img(v)})
    px.flush({"L": none, "R": none}, 2 / 15)
    assert calls == [1, 1]                         # before the first search: unknown, so searched (both eyes)
    calls.clear()
    for v in (3, 4):
        px.add(v / 15, {"L": img(v), "R": img(v)})
    px.flush({"L": face, "R": none}, 4 / 15)
    assert calls == [3]                            # a face in the left eye at the end: only the left frame between is searched
    calls.clear()
    for v in (5, 6):
        px.add(v / 15, {"L": img(v), "R": img(v)})
    px.flush({"L": none, "R": none}, 6 / 15)
    assert calls == [5]                            # ...and at the start of the next stretch
    calls.clear()
    for v in (7, 8):
        px.add(v / 15, {"L": img(v), "R": img(v)})
    px.flush({"L": none, "R": none}, 8 / 15)
    assert calls == [] and px.t == [v / 15 for v in range(1, 9)]


# ---------------------------------------------------------------- open-source parts and the EgoANT approach (Nov 24)

def _action(hand, a, b, conf=0.9, cands=None, verb="hold", obj="tongs", phrase="holding the tongs"):
    from egoannot.stereo.handlanes import HandAction
    return HandAction(id="", hand=hand, start_s=a, end_s=b, action=phrase, verb=verb, object=obj, source="vlm", confidence=conf,
                      candidates=cands or [f"{verb} | {obj} | {phrase}"])


def test_judge_only_sees_doubtful_actions_and_applies_its_choice(monkeypatch):
    from egoannot.schema import Check
    from egoannot.stereo import judge as J
    sure = _action("left", 0, 2)
    unsure = _action("right", 0, 2, conf=0.5, cands=["hold | tongs | holding the tongs", "grasp | cylinder | picking up a cylinder"])
    flagged = _action("left", 2, 4)
    flagged.checks = [Check(name="hand_acts", status="fail", detail="x")]
    picked = J.pick({"left": [sure, flagged], "right": [unsure]}, 0.75, 8)
    assert picked == [flagged, unsure]                                   # failed checks first; the sure one is never sent
    monkeypatch.setattr(J, "build_sheets", lambda *a, **k: [b"jpg"])

    class Runner:
        calls = 0

        def call(self, stage, model, system, prompt, images, schema, optional=False):
            Runner.calls += 1
            assert len(images) == 2 and "reading 1: grasp | cylinder" in prompt
            data = schema(items=[{"n": 1, "choice": -1, "action": "resting on the bench", "verb": "idle", "object": "", "confidence": 0.8},
                                 {"n": 2, "choice": 1, "action": "", "verb": "", "object": "", "confidence": 0.85}])
            return type("R", (), {"data": data})()
    from egoannot.config import SheetConfig
    n = J.judge_chunk(Runner(), "m", "sys", None, picked, None, lambda x: "measured", SheetConfig())
    assert n == 2 and Runner.calls == 1
    assert (flagged.verb, flagged.action, flagged.judged) == ("idle", "resting on the bench", True)
    assert (unsure.verb, unsure.object, unsure.action) == ("grasp", "cylinder", "picking up a cylinder")


def test_outline_text_tells_every_chunk_how_the_take_names_its_steps():
    from egoannot.stereo.judge import outline_text
    txt = outline_text([{"t_s": 3.0, "step": "load a cylinder into the heater"}, {"t_s": 41.2, "step": "take the hot cylinder out"},
                        {"t_s": 50.0, "step": "Load a cylinder  into the heater"}])
    assert txt.count("load a cylinder into the heater") == 1 and "take the hot cylinder out" in txt
    assert "41" not in txt and "not a schedule" in txt      # names only: with times the model skipped steps between them
    assert outline_text([]) == ""


def test_touch_checks_go_to_the_most_doubtful_edges_within_budget():
    from egoannot.stereo.verify import touch_events
    p = StereoParams()
    t = np.arange(0, 3, 0.2)
    n = len(t)
    h = {"t": t, "mode_left": np.full(n, STEREO, np.int8), "gap_left": np.linspace(0, 140, n).astype(np.float32)}
    evs = [{"id": f"B{i}", "t_s": float(t[i]), "kind": "contact_start", "hand": "left"} for i in range(n)]
    evs.append({"id": "M", "t_s": 1.0, "kind": "motion_start", "hand": "left"})
    got = touch_events(evs, h, p, 3)
    assert len(got) == 3 and all(e["kind"] == "contact_start" for e in got)
    gaps = [abs(e["_gap"] - p.proximity_mm) for e in got]
    assert gaps == sorted(gaps) and gaps[0] < 6                          # nearest the 45 mm trigger first


def test_object_boxes_go_to_the_longest_manipulation_actions_seen_by_the_left_eye():
    from egoannot.stereo.verify import object_requests
    t = np.arange(0, 10, 0.2)
    n = len(t)
    kp = np.zeros((n, 21, 2))
    h = {"t": t, "kpL_left": kp, "kpL_right": np.where(t[:, None, None] < 5, kp, np.nan)}
    lanes = {"left": [_action("left", 0, 6), _action("left", 6, 7), _action("left", 7, 10, verb="idle")],
             "right": [_action("right", 6, 9)]}                          # right hand not seen by the left eye after 5 s
    got = object_requests(lanes, h, 2)
    assert [(side, round(tm, 1)) for tm, side, _ in got] == [("left", 3.0), ("left", 6.4)]


def test_held_objects_are_outlined_on_the_refine_pass_and_never_on_a_frame_already_gone(monkeypatch):
    from egoannot.stereo import refine as R
    sync = type("S", (), {"t": np.arange(300) / 30, "fps": 30.0, "iL": np.arange(300), "iR": np.arange(300)})()
    r = R.Refiner.__new__(R.Refiner)
    r.sync, r.p, r.step, r.engine, r.max_shift = sync, StereoParams(depth_engine="off"), 6, None, 0.3
    r.out, r.cache, r.pending, r._pos = {}, {}, {}, 90
    r._obj_pending, r._obj_req, r.objects = [], {}, {}
    got = []
    monkeypatch.setattr(R.Refiner, "_measure_frames", lambda self, need: got.extend(k for k, _ in need))
    r._batch([], 8.0, [(2.0, "left", "a"), (5.0, "right", "b"), (8.5, "left", "c")])
    assert got == [150] and r._obj_req == {150: [("right", "b")]}       # 2.0 s is behind the reader; 8.5 s waits for its chunk
    assert r._obj_pending == [(8.5, "left", "c")]


def test_a_take_missing_a_timing_file_pairs_by_video_position_and_says_so(tmp_path, take_dir):
    import shutil
    from egoannot.stereo.sync import run_sync
    d = tmp_path / "t"
    shutil.copytree(take_dir, d)
    (d / "take0001_R.vts").unlink()
    (d / "take0001.imu").unlink()
    t = scan_folder(d)[0]
    assert not t.missing and set(t.limited) == {"vts_R", "imu"}
    res = run_sync(t.files, tmp_path / "out", 0, 0, 1.0, 0.0)
    health = json.loads((tmp_path / "out" / "health.json").read_text())
    names = {c["name"]: c for c in health["checks"]}
    assert "right eye" in names["timing files"]["detail"] and "position" in names["timing files"]["detail"]
    assert names["IMU"]["status"] == "warn" and res["pairs"] > 0 and health["status"] != "ok"
    assert not (tmp_path / "out" / "imu.npz").exists()
