"""Running vision models on a folder of tasks through Harbor, and saying what they get right and wrong.

    egoannot bench evaluate bench_out/s7 --model gemini-3-flash-preview --model gemini-robotics-er-2-preview --out bench_out/eval

Each (model, task folder) pair is one Harbor job with the Gemini agent (harbor_agents/gemini_vlm.py); its per-task
results are kept in <out>/runs/<model>@<folder>.json, and <out>/summary.json + summary.md are rebuilt from every
run in <out> each time, so models can be added one at a time.

The summary reports, per model and task type: accuracy with a 95% interval (every task type is balanced, so
chance is 50%), and the trials that crashed (API errors: counted, never scored as right). With the take's stereo
output it also checks one specific suspicion on the depth tasks: whether a model answers "closer" for the hand
that is LOWER in the image (on a head-mounted camera the lower hand is often further away). Folders built from
the same take with different --views (L, LR) are compared task by task.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np

from .validate import find_harbor, read_job, run_harbor, task_dirs

AGENT = "harbor_agents.gemini_vlm:GeminiVLMAgent"
REPO = Path(__file__).resolve().parents[2]


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def _key_env() -> dict:
    from ..vlm import load_env_file
    env: dict = {}
    load_env_file(REPO / ".env", env)
    return {k: v for k, v in env.items() if k.startswith("GEMINI_API_KEY")}


def run_model(tasks: Path, model: str, out: Path, harbor: str | None = None, n_concurrent: int = 4) -> dict:
    hb = find_harbor(harbor)
    if not hb:
        raise RuntimeError("harbor not found")
    keys = _key_env()
    if not keys:
        raise RuntimeError("no GEMINI_API_KEY in .env")
    pp = str(REPO) + (os.pathsep + os.environ["PYTHONPATH"] if os.environ.get("PYTHONPATH") else "")
    r = run_harbor(tasks, AGENT, out / "jobs" / f"{model}@{tasks.name}", hb, n_concurrent, model=model, env_extra={**keys, "PYTHONPATH": pp},
                   timeout_s=6 * 3600)
    return collect(tasks, model, out, Path(r["job_dir"]), r["trials"])


def collect_partial(tasks: Path, model: str, out: Path) -> dict:
    """Write the run file from the trials a stopped or unfinished job has finished so far (marked incomplete)."""
    jobs = sorted(p for p in (out / "jobs" / f"{model}@{tasks.name}").iterdir() if p.is_dir())
    return collect(tasks, model, out, jobs[-1], read_job(jobs[-1]))


def collect(tasks: Path, model: str, out: Path, job_dir: Path, trials: dict) -> dict:
    manifest = json.loads((tasks / "manifest.json").read_text(encoding="utf-8"))
    by_name = {t["name"]: t for t in manifest["tasks"]}
    rows = []
    for name, tr in sorted(trials.items()):
        t = by_name.get(name)
        if t is None:
            continue
        d = Path(tr["trial_dir"])
        grade = _read(d / "verifier" / "grade.json")
        log = _read(d / "agent" / "gemini.json")
        rows.append({"task": t["dir"], "family": t["family"], "hand": t["hand"], "expected": t["answer"],
                     "measured": t["measured"], "frame_times_s": t["frame_times_s"],
                     "answer": grade.get("answer"), "reward": tr["reward"], "why": grade.get("why"),
                     "crashed": tr["reward"] is None, "exception": tr["exception"],
                     "reply": log.get("reply"), "error": log.get("error"),
                     "tokens_in": (log.get("usage") or {}).get("promptTokenCount"),
                     "tokens_think": (log.get("usage") or {}).get("thoughtsTokenCount")})
    run = {"model": model, "tasks_dir": str(tasks), "folder": tasks.name, "views": manifest.get("views"),
           "take_id": manifest.get("take_id"), "manifest_id": manifest.get("id"), "job_dir": str(job_dir),
           "tasks_in_folder": len(manifest["tasks"]), "rows": rows}
    (out / "runs").mkdir(parents=True, exist_ok=True)
    (out / "runs" / f"{model}@{tasks.name}.json").write_text(json.dumps(run, indent=1) + "\n", encoding="utf-8")
    return run


def _read(p: Path) -> dict:
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


# ---------------------------------------------------------------- analysis
def lower_hand(take_out: Path, t: float) -> str | None:
    """Which hand's palm is lower in the left image at time t (None if either is missing)."""
    h = np.load(take_out / "hands3d.npz")
    i = int(np.argmin(np.abs(h["t"] - t)))
    ys = {}
    for side in ("left", "right"):
        kp = h[f"kpL_{side}"][i]
        y = np.nanmean(kp[[0, 5, 9, 13, 17], 1]) if np.isfinite(kp[[0, 5, 9, 13, 17], 1]).any() else np.nan
        ys[side] = y
    if not all(np.isfinite(v) for v in ys.values()):
        return None
    return "left" if ys["left"] > ys["right"] else "right"


def _acc(rows: list[dict]) -> dict:
    scored = [r for r in rows if not r["crashed"]]
    k = sum(1 for r in scored if r["reward"] == 1.0)
    lo, hi = wilson(k, len(scored))
    return {"n": len(rows), "scored": len(scored), "correct": k, "crashed": len(rows) - len(scored),
            "accuracy": round(k / len(scored), 3) if scored else None, "ci95": [round(lo, 3), round(hi, 3)]}


def summarise(out: Path, take_out: Path | None = None) -> dict:
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((out / "runs").glob("*.json"))]
    summary: dict = {"runs": []}
    for run in runs:
        rows = run["rows"]
        fams = sorted({r["family"] for r in rows})
        entry = {"model": run["model"], "folder": run["folder"], "views": run["views"], "overall": _acc(rows),
                 "ran": f"{len(rows)}/{run.get('tasks_in_folder', len(rows))}",
                 "by_family": {f: _acc([r for r in rows if r["family"] == f]) for f in fams}}
        # the answer each model gives most: a model that always says one thing scores exactly 50%
        dist: dict = {}
        for r in rows:
            if not r["crashed"]:
                dist.setdefault(r["family"], {}).setdefault(str(r["answer"]), 0)
                dist[r["family"]][str(r["answer"])] += 1
        entry["answers_given"] = dist
        if take_out is not None:
            dep = [r for r in rows if r["family"] == "depth" and not r["crashed"]]
            cong, incong, follows_lower = [], [], 0
            for r in dep:
                lh = lower_hand(take_out, r["frame_times_s"][0])
                if lh is None:
                    continue
                (cong if lh == r["expected"] else incong).append(r)
                follows_lower += int(str(r["answer"]).lower() == lh)
            entry["depth_height_check"] = {
                "lower_hand_is_closer": _acc(cong), "lower_hand_is_further": _acc(incong),
                "answered_the_lower_hand": f"{follows_lower}/{len(cong) + len(incong)}"}
        grip = [r for r in rows if r["family"] == "grip" and not r["crashed"]]
        if grip:
            diff = lambda r: abs(r["measured"]["aperture_mm"][0] - r["measured"]["aperture_mm"][1])
            entry["grip_by_difference"] = {"25-40 mm": _acc([r for r in grip if diff(r) < 40]),
                                           "40+ mm": _acc([r for r in grip if diff(r) >= 40])}
        summary["runs"].append(entry)
    # paired comparison of the same moments with one lens vs both
    pairs = []
    for a in runs:
        for b in runs:
            if a["model"] == b["model"] and a["views"] == "L" and b["views"] == "LR" and a.get("take_id") == b.get("take_id"):
                ra = {r["task"]: r for r in a["rows"] if not r["crashed"]}
                rb = {r["task"]: r for r in b["rows"] if not r["crashed"]}
                common = sorted(set(ra) & set(rb))
                if not common or any(ra[t]["frame_times_s"] != rb[t]["frame_times_s"] for t in common):
                    continue
                only_l = sum(1 for t in common if ra[t]["reward"] == 1 and rb[t]["reward"] != 1)
                only_lr = sum(1 for t in common if ra[t]["reward"] != 1 and rb[t]["reward"] == 1)
                pairs.append({"model": a["model"], "tasks": len(common),
                              "correct_L": sum(1 for t in common if ra[t]["reward"] == 1),
                              "correct_LR": sum(1 for t in common if rb[t]["reward"] == 1),
                              "right_only_with_one_lens": only_l, "right_only_with_both": only_lr})
    summary["one_vs_two_lenses"] = pairs
    (out / "summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    (out / "summary.md").write_text(_markdown(summary), encoding="utf-8")
    return summary


def _fmt(a: dict) -> str:
    if not a or a["scored"] == 0:
        return "–"
    s = f"{a['accuracy'] * 100:.0f}% ({a['correct']}/{a['scored']}; {a['ci95'][0] * 100:.0f}–{a['ci95'][1] * 100:.0f})"
    return s + (f", {a['crashed']} crashed" if a["crashed"] else "")


def _markdown(s: dict) -> str:
    fams = sorted({f for r in s["runs"] for f in r["by_family"]})
    out = ["# Model results (chance = 50% for every task type)", "",
           "| Model | Views | Tasks run | Overall | " + " | ".join(fams) + " |", "|---|---|---|---|" + "---|" * len(fams)]
    for r in s["runs"]:
        out.append(f"| {r['model']} | {r['views']} | {r['ran']} | {_fmt(r['overall'])} | " +
                   " | ".join(_fmt(r["by_family"].get(f, {})) for f in fams) + " |")
    if any("depth_height_check" in r for r in s["runs"]):
        out += ["", "## Depth: does the model pick the lower hand?", "",
                "| Model | Views | Lower hand is closer | Lower hand is further | Answered the lower hand |", "|---|---|---|---|---|"]
        for r in s["runs"]:
            c = r.get("depth_height_check")
            if c:
                out.append(f"| {r['model']} | {r['views']} | {_fmt(c['lower_hand_is_closer'])} | "
                           f"{_fmt(c['lower_hand_is_further'])} | {c['answered_the_lower_hand']} |")
    if any("grip_by_difference" in r for r in s["runs"]):
        out += ["", "## Grip: by how much the two grips differ", "", "| Model | Views | 25–40 mm | 40+ mm |", "|---|---|---|---|"]
        for r in s["runs"]:
            g = r.get("grip_by_difference")
            if g:
                out.append(f"| {r['model']} | {r['views']} | {_fmt(g['25-40 mm'])} | {_fmt(g['40+ mm'])} |")
    if s["one_vs_two_lenses"]:
        out += ["", "## One lens vs both (same moments)", "",
                "| Model | Tasks | Right, one lens | Right, both lenses | Right only with one | Right only with both |",
                "|---|---|---|---|---|---|"]
        for p in s["one_vs_two_lenses"]:
            out.append(f"| {p['model']} | {p['tasks']} | {p['correct_L']} | {p['correct_LR']} | "
                       f"{p['right_only_with_one_lens']} | {p['right_only_with_both']} |")
    out += ["", "Accuracy is over scored trials; the bracket is the 95% Wilson interval. Crashed trials (API errors) "
                "are listed, never counted as right.", ""]
    return "\n".join(out)
