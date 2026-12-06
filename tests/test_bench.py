"""The task factory: picking measured moments, packaging them for Harbor, and grading."""
from __future__ import annotations

import dataclasses
import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from egoannot.bench import grader
from egoannot.bench.measure import FAMILIES, BenchParams, TakeData, find_tasks
from egoannot.bench.package import expected, instruction, write_task
from egoannot.bench.validate import check_mutants, check_structure, mutants, validate
from egoannot.stereo.hands3d import MONO, PALM, STEREO

STEP = 0.2


def _take(tmp: Path, n: int = 400, verdict: str = "OK", spike_at: int | None = None, mono_at: tuple = ()) -> Path:
    """A processed take with known measurements.

    left gap: blocks of 10 frames alternating 5 mm (touching) and 150 mm (apart) -> contact and timing tasks
    right gap: always 150 mm
    palms: left 0.40 m, right 0.55 m for the first half; swapped after -> depth answers left then right
    speed: frames 100-139 left 400 mm/s, right 20 mm/s; frames 300-339 the reverse; else both 60 -> motion
    aperture: blocks of 25 frames alternating 30 mm and 80 mm (both hands) -> grip
    """
    out = tmp / "take"
    out.mkdir()
    t = np.arange(n) * STEP
    k = np.arange(n) * 3
    gap_l = np.where((np.arange(n) // 10) % 2 == 0, 5.0, 150.0)
    if spike_at is not None:
        gap_l[spike_at] = 5.0                        # one noisy frame inside an "apart" block
    gap_r = np.full(n, 150.0)
    X = {}
    for side, (z1, z2) in (("left", (0.40, 0.55)), ("right", (0.55, 0.40))):
        x = np.full((n, 21, 3), np.nan)
        z = np.where(np.arange(n) < n // 2, z1, z2)
        x[:, PALM, 2] = z[:, None]
        x[:, PALM, 0] = 0.0
        x[:, PALM, 1] = 0.0
        X[side] = x
    sp_l, sp_r = np.full(n, 60.0), np.full(n, 60.0)
    sp_l[100:140], sp_r[100:140] = 400.0, 20.0
    sp_l[300:340], sp_r[300:340] = 20.0, 400.0
    ap = np.where((np.arange(n) // 25) % 2 == 0, 30.0, 80.0)
    mode_l = np.full(n, STEREO, np.int8)
    mode_r = np.full(n, STEREO, np.int8)
    for i in mono_at:
        mode_l[i] = MONO
    np.savez(out / "hands3d.npz", t=t, k=k, mode_left=mode_l, mode_right=mode_r, X_left=X["left"], X_right=X["right"])
    np.savez(out / "signals.npz", t=t, gap_left=gap_l, gap_right=gap_r, speed_left=sp_l, speed_right=sp_r,
             aperture_left=ap, aperture_right=ap.copy())
    (out / "calibration_used.json").write_text(json.dumps({"robophi": {"check": {"verdict": verdict, "before": {"median_px": 1.2}}}}))
    (out / "pipeline_state.json").write_text(json.dumps({"take_id": "synthetic-take0001"}))
    return out


def _by_time(td: TakeData, t: float) -> int:
    return int(np.argmin(np.abs(td.t - t)))


def test_every_selected_answer_matches_the_measurement(tmp_path):
    td = TakeData(_take(tmp_path))
    chosen, report = find_tasks(td, BenchParams(families=FAMILIES))
    assert all(chosen[f] for f in ("contact", "timing", "depth", "motion", "grip")), report
    for c in chosen["contact"]:
        g = td.gap[c.hand][_by_time(td, c.t[0])]
        assert (g < 15) if c.answer == "yes" else (g > 100)
    for c in chosen["timing"]:
        gaps = [td.gap[c.hand][_by_time(td, x)] for x in c.t]
        j = c.answer - 1
        before, after = gaps[:j], gaps[j:]
        assert 3 <= c.answer <= 7
        if c.variant == "touch":
            assert min(before) > 60 and max(after) < 25
        else:
            assert max(before) < 25 and min(after) > 60
    for c in chosen["depth"]:
        i = _by_time(td, c.t[0])
        dl, dr = td.palm_distance("left")[i], td.palm_distance("right")[i]
        assert c.answer == ("left" if dl < dr else "right")
    for c in chosen["motion"]:
        idx = [_by_time(td, x) for x in c.t]
        ml, mr = td.speed["left"][idx].mean(), td.speed["right"][idx].mean()
        assert max(ml, mr) >= 3 * min(ml, mr) and c.answer == ("left" if ml > mr else "right")
    for c in chosen["grip"]:
        a, b = (td.aperture[c.hand][_by_time(td, x)] for x in c.t)
        assert abs(a - b) >= 25 and c.answer == (1 if a > b else 2)


def test_answers_are_balanced_and_spaced(tmp_path):
    td = TakeData(_take(tmp_path))
    chosen, _ = find_tasks(td, BenchParams(families=FAMILIES))
    for fam in ("contact", "depth", "motion"):
        answers = [c.answer for c in chosen[fam]]
        assert len(set(answers)) == 2 and answers.count(answers[0]) == len(answers) / 2, (fam, answers)
    g = [c.answer for c in chosen["grip"]]
    assert abs(g.count(1) - g.count(2)) <= 1
    for fam, cands in chosen.items():
        for i, a in enumerate(cands):
            for b in cands[i + 1:]:
                if a.hand == b.hand:
                    assert min(abs(x - y) for x in a.t for y in b.t) >= 2.0 - 1e-9, fam


def test_selection_is_deterministic(tmp_path):
    td = TakeData(_take(tmp_path))
    a, _ = find_tasks(td, BenchParams(families=FAMILIES))
    b, _ = find_tasks(td, BenchParams(families=FAMILIES))
    assert {f: [(c.ks, c.answer) for c in v] for f, v in a.items()} == {f: [(c.ks, c.answer) for c in v] for f, v in b.items()}


def test_a_single_noisy_frame_never_makes_a_task(tmp_path):
    spike = 15                                       # inside the first "apart" block (frames 10-19)
    td = TakeData(_take(tmp_path, spike_at=spike))
    chosen, _ = find_tasks(td, BenchParams(families=FAMILIES, max_per_family=1000, min_spacing_s=0.0))
    spike_t = float(td.t[spike])
    assert not any(c.answer == "yes" and abs(c.t[0] - spike_t) < 1e-6 for c in chosen["contact"])
    # the spike's own neighbours are not clear-cut "apart" either
    assert not any(abs(c.t[0] - spike_t) < STEP * 1.01 for c in chosen["contact"] if c.hand == "left")


def test_frames_without_both_eyes_are_never_used(tmp_path):
    mono = tuple(range(40, 60))
    td = TakeData(_take(tmp_path, mono_at=mono))
    chosen, _ = find_tasks(td, BenchParams(families=FAMILIES, max_per_family=1000, min_spacing_s=0.0))
    bad = {float(td.t[i]) for i in mono}
    for fam, cands in chosen.items():
        for c in cands:
            if c.hand in ("left", None):
                assert not bad & set(c.t), fam


def test_failed_calibration_check_builds_nothing(tmp_path):
    td = TakeData(_take(tmp_path, verdict="RECALIBRATE"))
    chosen, report = find_tasks(td, BenchParams(families=FAMILIES))
    assert not any(chosen.values()) and "skipped" in report


def _jpeg() -> bytes:
    return cv2.imencode(".jpg", np.full((36, 64, 3), 128, np.uint8))[1].tobytes()


@pytest.mark.parametrize("views", ["L", "LR"])
def test_packaged_tasks_pass_structure_and_grader_checks(tmp_path, views):
    td = TakeData(_take(tmp_path))
    chosen, _ = find_tasks(td, BenchParams(families=FAMILIES, max_per_family=4))
    root = tmp_path / "tasks"
    eyes = 2 if views == "LR" else 1
    for fam, cands in chosen.items():
        c = cands[0]
        d = root / f"{fam}-001"
        write_task(d, f"robophi/test-{fam}", c, [[_jpeg()] * eyes for _ in c.ks], td.take_id, "abc123", views, td.calibration)
        assert check_structure(d) == []
        m = check_mutants(d)
        assert m["failed"] == [] and m["cases"] >= 8
        # nothing about the answer is in the agent's container
        env_text = (d / "environment" / "Dockerfile").read_text()
        assert "expected" not in env_text and "solution" not in env_text
        assert sorted(p.name for p in (d / "environment").iterdir()) == ["Dockerfile", "frames"]
        assert len(list((d / "environment" / "frames").glob("*.jpg"))) == len(c.ks) * eyes
        assert b"\r\n" not in (d / "tests" / "test.sh").read_bytes()
        # the question reads the same whatever the measured answer is
        other = dataclasses.replace(c, answer=(c.options[0] if c.answer != c.options[0] else c.options[1]) if c.kind == "choice"
                                    else (1 if c.answer != 1 else 2), measured={})
        assert instruction(other, views) == instruction(c, views)
    res = validate(root, run_docker=False, progress=lambda *_: None)
    assert res["valid"] and res["tasks"] == 5 and (root / "validation.json").exists()


def test_structure_check_catches_a_leak(tmp_path):
    td = TakeData(_take(tmp_path))
    chosen, _ = find_tasks(td, BenchParams(families=FAMILIES, max_per_family=2))
    c = chosen["depth"][0]
    d = tmp_path / "t"
    write_task(d, "robophi/x", c, [[_jpeg()]], td.take_id, "abc", "L", td.calibration)
    (d / "environment" / "expected.json").write_text("{}")
    assert any("unexpected file" in p for p in check_structure(d))


@pytest.mark.parametrize("exp", [{"kind": "choice", "answer": "yes", "options": ["yes", "no"]},
                                 {"kind": "choice", "answer": "left", "options": ["left", "right"]},
                                 {"kind": "index", "answer": 3, "n": 8},
                                 {"kind": "index", "answer": 1, "n": 2}])
def test_grader_gives_one_only_to_the_measured_answer(tmp_path, exp):
    for label, raw, want in mutants(exp):
        p = tmp_path / "answer.json"
        if p.exists():
            p.unlink()
        if raw is not None:
            p.write_text(raw)
        ans, problem = grader.read_answer(p)
        got = 0.0 if problem else grader.grade(ans, exp)[0]
        assert got == want, label


def test_grader_writes_reward_files(tmp_path):
    (tmp_path / "expected.json").write_text(json.dumps({"kind": "index", "answer": 2, "n": 2}))
    (tmp_path / "answer.json").write_text('{"answer": 2}')
    grader.main(["grade.py", str(tmp_path / "answer.json"), str(tmp_path / "expected.json"), str(tmp_path / "out")])
    assert json.loads((tmp_path / "out" / "reward.json").read_text()) == {"reward": 1.0}
    assert json.loads((tmp_path / "out" / "grade.json").read_text())["why"] == "correct"


def test_expected_matches_candidate(tmp_path):
    td = TakeData(_take(tmp_path))
    chosen, _ = find_tasks(td, BenchParams(families=FAMILIES, max_per_family=2))
    e = expected(chosen["timing"][0])
    assert e["kind"] == "index" and e["n"] == 8 and e["answer"] == chosen["timing"][0].answer


def test_a_raised_hand_is_never_an_apart_answer(tmp_path):
    """Gaps over the cap (a raised hand, often holding something; or far background at an edge) make no task."""
    td = TakeData(_take(tmp_path))
    from egoannot.bench.measure import FINDERS
    cands = FINDERS["contact"](td, BenchParams(families=FAMILIES, apart_max_mm=120.0))     # the synthetic "apart" gap is 150 mm
    assert cands and all(c.answer == "yes" for c in cands)
    assert FINDERS["timing"](td, BenchParams(families=FAMILIES, apart_max_mm=120.0)) == []


def test_a_fingertip_behind_its_surroundings_is_never_a_touch(tmp_path):
    td = TakeData(_take(tmp_path))
    td.gap["left"] = np.where(td.gap["left"] < 50, -200.0, td.gap["left"])     # every "touching" frame now -200 mm
    from egoannot.bench.measure import FINDERS
    assert not any(c.answer == "yes" for c in FINDERS["contact"](td, BenchParams(families=FAMILIES)))
    assert FINDERS["timing"](td, BenchParams(families=FAMILIES)) == []


def test_frames_during_a_fast_head_turn_are_never_used(tmp_path):
    out = _take(tmp_path)
    d = dict(np.load(out / "signals.npz"))
    d["imu_t"] = np.arange(0, 400 * STEP, 0.02)
    gyro = np.full(len(d["imu_t"]), 5.0)
    gyro[(d["imu_t"] > 20.0) & (d["imu_t"] < 40.0)] = 90.0          # a fast turn from 20 s to 40 s
    d["imu_gyro_dps"] = gyro
    np.savez(out / "signals.npz", **d)
    td = TakeData(out)
    chosen, report = find_tasks(td, BenchParams(families=FAMILIES, max_per_family=1000, min_spacing_s=0.0))
    assert report["blur_gate"]
    for fam, cands in chosen.items():
        for c in cands:
            assert not any(19.9 <= x <= 40.1 for x in c.t), fam
    assert sum(len(v) for v in chosen.values()) > 0


def test_default_families_leave_out_the_gap_tasks(tmp_path):
    chosen, _ = find_tasks(TakeData(_take(tmp_path)), BenchParams())
    assert set(chosen) == {"depth", "motion", "grip"}


# ---------------------------------------------------------------- evaluation summary
def _run(model, views, rows, take="synthetic-take0001"):
    return {"model": model, "folder": f"s_{views}", "views": views, "take_id": take, "rows": rows}


def _row(task, fam, expected, answer, crashed=False, t=1.0, measured=None):
    return {"task": task, "family": fam, "hand": None, "expected": expected, "answer": answer,
            "reward": None if crashed else (1.0 if answer == expected else 0.0), "crashed": crashed,
            "frame_times_s": [t], "measured": measured or {}}


def test_wilson_interval():
    from egoannot.bench.evaluate import wilson
    lo, hi = wilson(24, 48)
    assert lo < 0.5 < hi and abs((lo + hi) / 2 - 0.5) < 0.01
    assert wilson(0, 0) == (0.0, 1.0)


def test_summary_counts_crashes_apart_and_pairs_lenses(tmp_path):
    from egoannot.bench.evaluate import summarise
    runs = tmp_path / "runs"
    runs.mkdir()
    g = {"aperture_mm": [30.0, 80.0]}
    L = [_row("depth-001", "depth", "left", "left"), _row("depth-002", "depth", "right", "left"),
         _row("grip-001", "grip", 2, 2, measured=g), _row("grip-002", "grip", 1, None, crashed=True, measured=g)]
    LR = [_row("depth-001", "depth", "left", "left"), _row("depth-002", "depth", "right", "right"),
          _row("grip-001", "grip", 2, 1, measured=g), _row("grip-002", "grip", 1, 1, measured=g)]
    (runs / "m@L.json").write_text(json.dumps(_run("m", "L", L)))
    (runs / "m@LR.json").write_text(json.dumps(_run("m", "LR", LR)))
    s = summarise(tmp_path)
    one = next(r for r in s["runs"] if r["views"] == "L")
    assert one["overall"] == {**one["overall"], "n": 4, "scored": 3, "correct": 2, "crashed": 1}
    assert one["by_family"]["grip"]["crashed"] == 1 and one["by_family"]["grip"]["accuracy"] == 1.0
    p = s["one_vs_two_lenses"][0]
    assert p["tasks"] == 3 and p["correct_L"] == 2 and p["correct_LR"] == 2
    assert p["right_only_with_one_lens"] == 1 and p["right_only_with_both"] == 1
    assert (tmp_path / "summary.md").read_text(encoding="utf-8").startswith("# Model results")


def test_depth_height_check_uses_the_lower_palm(tmp_path):
    from egoannot.bench.evaluate import lower_hand
    out = tmp_path / "o"
    out.mkdir()
    kp_l = np.full((2, 21, 2), 0.5)
    kp_r = np.full((2, 21, 2), 0.5)
    kp_l[0, :, 1], kp_r[0, :, 1] = 0.9, 0.3        # frame 0: left palm lower in the image
    kp_l[1, :, 1], kp_r[1, :, 1] = 0.2, 0.7        # frame 1: right palm lower
    np.savez(out / "hands3d.npz", t=np.array([0.0, 1.0]), kpL_left=kp_l, kpL_right=kp_r)
    assert lower_hand(out, 0.0) == "left" and lower_hand(out, 1.0) == "right"


def test_agent_reply_cleaning():
    pytest.importorskip("harbor")
    from harbor_agents.gemini_vlm import _frame_key, clean_answer
    assert clean_answer('```json\n{"answer": "left"}\n```') == '{"answer": "left"}'
    assert clean_answer("left") == "left"                 # not JSON: written as-is, the grader scores it 0
    names = [Path(n) for n in ("2a.jpg", "1b.jpg", "10a.jpg", "1a.jpg")]
    assert [p.name for p in sorted(names, key=_frame_key)] == ["1a.jpg", "1b.jpg", "2a.jpg", "10a.jpg"]
