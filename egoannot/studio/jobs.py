"""Background jobs for the studio: each is one `egoannot` command run as a separate process.

Jobs run one at a time, in the order they were started, because each one already uses the
whole machine. A job's live progress comes from the JSON file the pipeline writes as it goes
(see egoannot/progress.py); its log is the process's own output.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path

NOISE = ("W0000", "I0000", "INFO:", "WARNING: All log messages before absl", "inference_feedback_manager",
         "Logging before InitGoogle")


@dataclass
class Job:
    id: str
    kind: str                     # annotate | slam | render
    title: str
    clip: str
    args: list[str]
    status: str = "queued"        # queued | running | done | failed | cancelled
    created: float = field(default_factory=time.time)
    started: float = 0.0
    finished: float = 0.0
    returncode: int | None = None
    error: str = ""


class JobRunner:
    def __init__(self, root: Path, jobs_dir: Path) -> None:
        self.root, self.dir = root, jobs_dir
        self.dir.mkdir(parents=True, exist_ok=True)
        self.jobs: dict[str, Job] = {}
        self._procs: dict[str, subprocess.Popen] = {}
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._load()
        threading.Thread(target=self._worker, daemon=True).start()

    # ---- persistence: finished jobs survive a restart of the studio
    def _load(self) -> None:
        for p in sorted(self.dir.glob("*.json")):
            if p.name.endswith(".progress.json"):
                continue
            try:
                j = Job(**json.loads(p.read_text(encoding="utf-8")))
            except (ValueError, TypeError):
                continue
            if j.status in ("queued", "running"):  # the studio stopped while it was going
                j.status, j.error = "failed", "The studio was closed while this job was running."
            self.jobs[j.id] = j

    def _save(self, j: Job) -> None:
        (self.dir / f"{j.id}.json").write_text(json.dumps(asdict(j)), encoding="utf-8")

    # ---- public
    def submit(self, kind: str, title: str, clip: str, args: list[str]) -> Job:
        j = Job(id=uuid.uuid4().hex[:10], kind=kind, title=title, clip=clip, args=args)
        with self._lock:
            self.jobs[j.id] = j
            self._save(j)
        self._wake.set()
        return j

    def cancel(self, jid: str) -> Job | None:
        with self._lock:
            j = self.jobs.get(jid)
            if j is None:
                return None
            if j.status == "queued":
                j.status, j.finished = "cancelled", time.time()
                self._save(j)
            elif j.status == "running":
                j.status = "cancelled"  # if its process has not started yet, _run stops it as soon as it does
                self._save(j)
                if jid in self._procs:
                    self._procs[jid].terminate()
        return j

    def progress(self, jid: str) -> dict:
        p = self.dir / f"{jid}.progress.json"
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    def log_tail(self, jid: str, lines: int = 40) -> list[str]:
        p = self.dir / f"{jid}.log"
        if not p.exists():
            return []
        with p.open("rb") as f:
            f.seek(max(0, p.stat().st_size - 64_000))
            text = f.read().decode("utf-8", errors="replace")
        keep = [ln.rstrip() for ln in text.splitlines() if ln.strip() and not any(n in ln for n in NOISE)]
        return keep[-lines:]

    @staticmethod
    def stages(j: Job) -> list[str]:
        """The stages this job goes through, in order, as the pipeline names them in its progress."""
        if j.kind == "slam":
            return ["Mapping the scene (SLAM)"]
        if j.kind == "render":
            return ["Finding faces to blur", "Rendering the annotated video"]
        if j.kind == "faces":
            return ["Finding faces to blur"]
        if j.kind == "lerobot":
            return ["Writing LeRobot episodes"]
        if j.kind == "mcap":
            return ["Finding faces to blur", "Writing the MCAP file"]
        a = j.args
        labelled = "--provider" not in a or a[a.index("--provider") + 1] != "none"
        return ["Tracking hands", "Finding faces to blur", *(["Describing the scene", "Labelling steps", "Checking flagged steps"] if labelled else ["Cutting steps"]),
                *(["Mapping the scene (SLAM)"] if "--slam" in a else [])]

    def view(self, j: Job, with_log: bool = False) -> dict:
        d = asdict(j)
        d["stages"] = self.stages(j)
        d.pop("args")
        d["progress"] = self.progress(j.id) if j.status == "running" else {}
        d["elapsed_s"] = round((j.finished or time.time()) - j.started, 1) if j.started else 0.0
        if with_log:
            d["log"] = self.log_tail(j.id)
        return d

    def active_for(self, clip: str) -> Job | None:
        return next((j for j in self.jobs.values() if j.clip == clip and j.status in ("queued", "running")), None)

    # ---- the worker
    def _next(self) -> Job | None:
        with self._lock:
            queued = sorted((j for j in self.jobs.values() if j.status == "queued"), key=lambda j: j.created)
            return queued[0] if queued else None

    def _worker(self) -> None:
        while True:
            j = self._next()
            if j is None:
                self._wake.wait(1.0)
                self._wake.clear()
                continue
            self._run(j)

    def _run(self, j: Job) -> None:
        cmd = [sys.executable, "-m", "egoannot.cli", *j.args, "--progress", str(self.dir / f"{j.id}.progress.json")]
        env = {**os.environ, "PYTHONUNBUFFERED": "1", "PYTHONIOENCODING": "utf-8"}
        with self._lock:
            if j.status != "queued":  # cancelled while waiting
                return
            j.status, j.started = "running", time.time()
            self._save(j)
        try:
            with (self.dir / f"{j.id}.log").open("w", encoding="utf-8") as log:
                proc = subprocess.Popen(cmd, cwd=self.root, stdout=log, stderr=subprocess.STDOUT, env=env,
                                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                with self._lock:
                    self._procs[j.id] = proc
                    if j.status == "cancelled":  # cancel arrived while the process was starting
                        proc.terminate()
                rc = proc.wait()
        except OSError as e:
            rc, j.error = -1, f"Could not start the job: {e}"
        with self._lock:
            self._procs.pop(j.id, None)
            j.returncode, j.finished = rc, time.time()
            if j.status != "cancelled":
                j.status = "done" if rc == 0 else "failed"
                if rc == 3:
                    j.error = "Gemini is out of quota for today on every key. Re-running later resumes from where it stopped."
                elif rc != 0 and not j.error:
                    tail = self.log_tail(j.id, 200)
                    cause = [ln for ln in tail if ln.startswith(("FAILED", "STOPPED", "Error", "Traceback")) or "Error:" in ln]
                    j.error = (cause[-1] if cause else tail[-1] if tail else f"The job stopped with code {rc}.")[:400]
            self._save(j)
