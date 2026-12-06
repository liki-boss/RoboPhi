"""Checking a folder of generated tasks before anyone runs a model on it.

  structure   every task has the files Harbor needs; the agent's container holds only its Dockerfile and the
              images; the images carry no metadata; scripts use LF line endings
  mutants     the task's own grader (tests/grade.py, run here on the host) gives 1 to the measured answer and 0 to
              every wrong one: each other option / image number, an empty or missing file, broken JSON, a wrong type
  harbor      `harbor run -a nop` must score 0.0 and `harbor run -a oracle` 1.0 on every task, in Docker
              (Harbor's own validation pair)

Results go to <tasks>/validation.json; the build is valid only if every check passes on every task.
"""
from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

REQUIRED = ("instruction.md", "task.toml", "environment/Dockerfile", "tests/Dockerfile", "tests/test.sh",
            "tests/grade.py", "tests/expected.json", "solution/solve.sh")


def task_dirs(root: Path) -> list[Path]:
    return sorted(p for p in root.iterdir() if p.is_dir() and (p / "task.toml").exists())


def check_structure(d: Path) -> list[str]:
    problems = [f"missing {f}" for f in REQUIRED if not (d / f).exists()]
    env = d / "environment"
    for p in env.rglob("*"):
        if p.is_file() and p.name != "Dockerfile" and not (p.parent.name == "frames" and p.suffix == ".jpg"):
            problems.append(f"unexpected file in the agent's container: {p.relative_to(d).as_posix()}")
        if p.is_file() and p.suffix == ".jpg":
            head = p.read_bytes()[:4096]
            if b"Exif" in head or b"<x:xmpmeta" in head:
                problems.append(f"{p.name} carries metadata")
    if not list((env / "frames").glob("*.jpg")):
        problems.append("no images")
    for f in ("tests/test.sh", "solution/solve.sh", "tests/grade.py"):
        if (d / f).exists() and b"\r\n" in (d / f).read_bytes():
            problems.append(f"{f} has CRLF line endings")
    df = (d / "environment" / "Dockerfile").read_text(encoding="utf-8") if (d / "environment" / "Dockerfile").exists() else ""
    if "expected" in df or "solution" in df or "tests" in df:
        problems.append("the agent's Dockerfile mentions the tests or the solution")
    return problems


def _load_grader(d: Path):
    spec = importlib.util.spec_from_file_location(f"grade_{d.name.replace('-', '_')}", d / "tests" / "grade.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def mutants(exp: dict) -> list[tuple[str, str | None, float]]:
    """(label, raw answer.json text or None for no file, the reward it must get)."""
    out = [("measured answer", json.dumps({"answer": exp["answer"]}), 1.0)]
    if exp["kind"] == "choice":
        out.append(("measured answer, other case", json.dumps({"answer": str(exp["answer"]).upper()}), 1.0))
        for o in exp["options"]:
            if o != exp["answer"]:
                out.append((f"wrong option {o!r}", json.dumps({"answer": o}), 0.0))
        out.append(("not an option", json.dumps({"answer": "maybe"}), 0.0))
        out.append(("number instead of text", json.dumps({"answer": 1}), 0.0))
    else:
        for i in range(1, int(exp["n"]) + 1):
            if i != int(exp["answer"]):
                out.append((f"wrong image {i}", json.dumps({"answer": i}), 0.0))
        out.append(("image 0", json.dumps({"answer": 0}), 0.0))
        out.append((f"image {int(exp['n']) + 1}", json.dumps({"answer": int(exp["n"]) + 1}), 0.0))
        out.append(("true instead of a number", json.dumps({"answer": True}), 0.0))
    out += [("no answer file", None, 0.0), ("empty file", "", 0.0), ("broken JSON", '{"answer": ', 0.0),
            ("no answer field", json.dumps({"result": exp["answer"]}), 0.0), ("a list", json.dumps([exp["answer"]]), 0.0)]
    return out


def check_mutants(d: Path) -> dict:
    grader = _load_grader(d)
    exp = json.loads((d / "tests" / "expected.json").read_text(encoding="utf-8"))
    failed, n = [], 0
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        for label, raw, want in mutants(exp):
            ans = tmp / "answer.json"
            if ans.exists():
                ans.unlink()
            if raw is not None:
                ans.write_text(raw, encoding="utf-8")
            outd = tmp / "out"
            with contextlib.redirect_stdout(io.StringIO()):
                grader.main(["grade.py", str(ans), str(d / "tests" / "expected.json"), str(outd)])
            got = json.loads((outd / "reward.json").read_text(encoding="utf-8"))["reward"]
            n += 1
            if got != want:
                failed.append({"case": label, "reward": got, "expected": want})
    # the oracle script must write exactly the measured answer
    sol = (d / "solution" / "solve.sh").read_text(encoding="utf-8")
    body = sol.split("<<'EOF'\n", 1)[-1].split("\nEOF", 1)[0]
    try:
        if json.loads(body).get("answer") != exp["answer"]:
            failed.append({"case": "solution/solve.sh", "reward": None, "expected": "writes the measured answer"})
    except ValueError:
        failed.append({"case": "solution/solve.sh", "reward": None, "expected": "valid JSON"})
    return {"cases": n, "failed": failed}


def find_harbor(explicit: str | None = None) -> str | None:
    for c in (explicit, os.environ.get("HARBOR"), shutil.which("harbor"),
              str(Path.home() / ".venvs" / "harbor" / "Scripts" / "harbor.exe"), str(Path.home() / ".venvs" / "harbor" / "bin" / "harbor")):
        if c and Path(c).exists():
            return c
    return None


def run_harbor(tasks: Path, agent: str, jobs: Path, harbor: str, n_concurrent: int = 4, timeout_s: int = 7200,
               model: str | None = None, env_extra: dict | None = None) -> dict:
    """One Harbor job over the whole folder with the given agent; {task name: reward or None (crashed)} + the job dir."""
    jobs.mkdir(parents=True, exist_ok=True)
    before = {p.name for p in jobs.iterdir()}
    env = dict(os.environ, PYTHONIOENCODING="utf-8", **(env_extra or {}))
    docker_bin = Path(r"C:\Program Files\Docker\Docker\resources\bin")
    if docker_bin.exists() and str(docker_bin) not in env.get("PATH", ""):
        env["PATH"] = str(docker_bin) + os.pathsep + env.get("PATH", "")
    cmd = [harbor, "run", "-p", str(tasks), "-a", agent, "-k", "1", "-n", str(n_concurrent), "-o", str(jobs), "--no-delete", "-y"]
    if model:
        cmd += ["-m", model]
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env, timeout=timeout_s)
    new = sorted(p for p in jobs.iterdir() if p.name not in before and p.is_dir())
    if not new:
        raise RuntimeError(f"harbor wrote no job (exit {proc.returncode}): {proc.stdout[-2000:]} {proc.stderr[-2000:]}")
    return {"job_dir": str(new[-1]), "exit_code": proc.returncode, "trials": read_job(new[-1])}


def read_job(job: Path) -> dict:
    """{task name: {reward (None if crashed), exception, trial_dir}} for every finished trial in a Harbor job dir."""
    rewards: dict = {}
    for r in job.glob("*/result.json"):
        d = json.loads(r.read_text(encoding="utf-8"))
        vr = d.get("verifier_result") or {}
        rew = (vr.get("rewards") or {}).get("reward")
        rewards[d.get("task_name") or r.parent.name] = {"reward": rew, "exception": (d.get("exception_info") or {}).get("exception_type")
                                                        if d.get("exception_info") else None, "trial_dir": str(r.parent)}
    return rewards


def validate(tasks: Path, harbor: str | None = None, run_docker: bool = True, n_concurrent: int = 4, jobs: Path | None = None,
             progress=print) -> dict:
    dirs = task_dirs(tasks)
    names = {}
    for d in dirs:
        line = next((l for l in (d / "task.toml").read_text(encoding="utf-8").splitlines() if l.startswith("name = ")), "")
        names[d.name] = json.loads(line.split("=", 1)[1].strip()) if line else d.name
    res: dict = {"tasks": len(dirs), "structure": {}, "mutants": {}, "harbor": {}}
    progress(f"Checking {len(dirs)} tasks: structure and grader mutants")
    for d in dirs:
        s = check_structure(d)
        if s:
            res["structure"][d.name] = s
        m = check_mutants(d)
        res["mutants"][d.name] = m
    res["mutant_cases"] = sum(m["cases"] for m in res["mutants"].values())
    res["mutant_failures"] = sum(len(m["failed"]) for m in res["mutants"].values())
    if run_docker:
        hb = find_harbor(harbor)
        if not hb:
            res["harbor"] = {"skipped": "harbor not found (pip install 'harbor==0.25.*')"}
        else:
            jobs = jobs or (tasks.parent / f"{tasks.name}_jobs")
            for agent, want in (("nop", 0.0), ("oracle", 1.0)):
                progress(f"Harbor: {agent} agent on {len(dirs)} tasks (expect reward {want})")
                r = run_harbor(tasks, agent, jobs, hb, n_concurrent)
                wrong = {}
                for d in dirs:
                    t = r["trials"].get(names[d.name])
                    if t is None or t["reward"] != want:
                        wrong[d.name] = t
                res["harbor"][agent] = {"expected": want, "job_dir": r["job_dir"], "trials": len(r["trials"]),
                                        "wrong": wrong}
    ok = not res["structure"] and res["mutant_failures"] == 0
    if run_docker and "skipped" not in res["harbor"]:
        ok = ok and all(not v["wrong"] for v in res["harbor"].values())
    res["valid"] = bool(ok)
    (tasks / "validation.json").write_text(json.dumps(res, indent=1) + "\n", encoding="utf-8")
    return res
