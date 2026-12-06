"""A Harbor agent that answers a Robo Phi task with a Gemini vision model (standard library + harbor only).

    harbor run -p bench_out/s7 -a harbor_agents.gemini_vlm:GeminiVLMAgent -m gemini-3.8-flash ...

It sees exactly what any agent sees: the instruction, and the images it copies out of the task container's
/app/frames/. One model call per task, no tools, no retries on a wrong answer. The reply goes into
/app/answer.json as the model wrote it (when it is not valid JSON the grader scores it 0, as for anyone else).
The raw request summary and reply are kept in the trial's agent log folder.

Keys come from GEMINI_API_KEY (and GEMINI_API_KEY_FALLBACK when the first is rate-limited); they are never logged.
"""
from __future__ import annotations

import asyncio
import base64
import json
import os
import re
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

from harbor.agents.base import BaseAgent
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

API = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
SYSTEM = ("You are being evaluated on a visual question about images from a head-mounted camera. Look at the images "
          "carefully, then reply with only the JSON object the task asks for, nothing else.")
DEFAULT_MODEL = "gemini-3.8-flash"


def _frame_key(p: Path):
    m = re.match(r"(\d+)([ab]?)$", p.stem)
    return (int(m.group(1)), m.group(2)) if m else (10 ** 6, p.stem)


def _keys() -> list[str]:
    return [k for k in (os.environ.get("GEMINI_API_KEY"), os.environ.get("GEMINI_API_KEY_FALLBACK")) if k]


def call_gemini(model: str, instruction: str, frames: list[Path], timeout_s: float = 180.0, attempts: int = 8) -> dict:
    parts: list[dict] = [{"text": instruction}]
    for f in frames:
        parts.append({"text": f"Image /app/frames/{f.name}:"})
        parts.append({"inline_data": {"mime_type": "image/jpeg", "data": base64.b64encode(f.read_bytes()).decode()}})
    body = json.dumps({
        "system_instruction": {"parts": [{"text": SYSTEM}]},
        "contents": [{"role": "user", "parts": parts}],
        "generationConfig": {"responseMimeType": "application/json", "maxOutputTokens": 4096},
    }).encode()
    keys = _keys()
    if not keys:
        raise RuntimeError("GEMINI_API_KEY is not set")
    last = ""
    for i in range(attempts):
        if not keys:
            break
        key = keys[i % len(keys)]
        req = urllib.request.Request(API.format(model=model), data=body, method="POST",
                                     headers={"Content-Type": "application/json", "x-goog-api-key": key})
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}: {e.read()[:300].decode(errors='replace')}"
            if e.code in (401, 403):            # this key is unusable: drop it, try the others at once
                keys.remove(key)
                continue
            if e.code not in (429, 500, 502, 503, 504):
                break
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            last = f"{type(e).__name__}: {e}"
        time.sleep(min(60.0, 8.0 * (2 ** min(i, 3))))
    raise RuntimeError(f"Gemini call failed: {last}")


def reply_text(resp: dict) -> str:
    try:
        parts = resp["candidates"][0]["content"]["parts"]
    except (KeyError, IndexError, TypeError):
        return ""
    return "".join(p.get("text", "") for p in parts if not p.get("thought")).strip()


def clean_answer(text: str) -> str:
    """The model's JSON object, unwrapped from a ```json fence if it added one; the text as-is otherwise."""
    t = text.strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", t, re.S)
    if m:
        t = m.group(1).strip()
    try:
        obj = json.loads(t)
    except ValueError:
        return t
    return json.dumps(obj)


class GeminiVLMAgent(BaseAgent):
    @staticmethod
    def name() -> str:
        return "robophi-gemini-vlm"

    def version(self) -> str:
        return "1.0.0"

    async def setup(self, environment: BaseEnvironment) -> None:
        return

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        model = (self.model_name or DEFAULT_MODEL).split("/")[-1]
        logs = Path(self.logs_dir)
        logs.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            await environment.download_dir("/app/frames", tmp / "frames")
            frames = sorted((tmp / "frames").rglob("*.jpg"), key=_frame_key)
            t0 = time.time()
            try:
                resp = await asyncio.to_thread(call_gemini, model, instruction, frames)
                text, error = reply_text(resp), ""
            except RuntimeError as e:
                resp, text, error = {}, "", str(e)
            answer = clean_answer(text) if text else ""
            usage = resp.get("usageMetadata", {}) if resp else {}
            (logs / "gemini.json").write_text(json.dumps({
                "model": model, "frames": [f.name for f in frames], "seconds": round(time.time() - t0, 2),
                "reply": text, "answer_written": answer, "error": error, "usage": usage,
                "finish_reason": (resp.get("candidates") or [{}])[0].get("finishReason") if resp else None,
                "model_version": resp.get("modelVersion") if resp else None}, indent=1), encoding="utf-8")
            out = tmp / "answer.json"
            out.write_text(answer + "\n", encoding="utf-8")
            if answer:
                await environment.upload_file(out, "/app/answer.json")
        context.n_input_tokens = usage.get("promptTokenCount")
        context.n_output_tokens = (usage.get("candidatesTokenCount") or 0) + (usage.get("thoughtsTokenCount") or 0)
        context.metadata = {"model": model, "error": error}
        if error:
            raise RuntimeError(error)
