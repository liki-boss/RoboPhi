"""Progress reporting for long runs: which stage is running and how far through it.

The pipeline takes an optional `progress(stage, done, total)` callable. `ProgressFile` is one such
callable: it writes the latest state to a small JSON file that another process (the studio's job
runner) can read while the run is going.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path
from typing import Callable, Optional

Progress = Optional[Callable[[str, int, int], None]]


def report(progress: Progress, stage: str, done: int = 0, total: int = 0) -> None:
    if progress is not None:
        progress(stage, done, total)


class ProgressFile:
    """Writes {"stage", "done", "total", "updated"} to `path`, at most every `every_s` seconds
    unless the stage changes or finishes, replacing the file whole so a reader never sees half of it."""

    def __init__(self, path: str | Path, every_s: float = 0.5) -> None:
        self.path = Path(path)
        self.every_s = every_s
        self._last = 0.0
        self._stage = ""

    def __call__(self, stage: str, done: int = 0, total: int = 0) -> None:
        now = time.time()
        if stage == self._stage and now - self._last < self.every_s and not (total and done >= total):
            return
        self._stage, self._last = stage, now
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            tmp = self.path.with_suffix(".tmp")
            tmp.write_text(json.dumps({"stage": stage, "done": done, "total": total, "updated": now}), encoding="utf-8")
            os.replace(tmp, self.path)
        except OSError:
            # On Windows the file cannot be replaced while a reader has it open. Progress is only a
            # courtesy: skip this update rather than ever stopping the run; the next one will land.
            self._last = 0.0
