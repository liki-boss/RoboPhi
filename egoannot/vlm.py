"""VLM access behind one small interface, with a content-addressed cache and a cost ledger.

The pipeline is provider-neutral on purpose: which model is best at this task changes every
few months, so the model is a config value and `egoannot eval` is how you choose it.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol

from pydantic import BaseModel, ValidationError

from .config import VLMConfig
from .schema import CostEntry


@dataclass
class VLMResult:
    data: BaseModel | None
    input_tokens: int = 0
    output_tokens: int = 0
    error: str = ""
    cached: bool = False
    transient: bool = False  # the failure is worth retrying (timeout, rate limit, server error)
    quota: bool = False      # the account's quota is used up; retrying today will not help
    retry_after: float = 0.0  # seconds the service asked us to wait, when it said


class QuotaExhausted(RuntimeError):
    """The model account has no quota left. Raised so a batch stops instead of writing unlabelled output."""


class VLMClient(Protocol):
    provider: str

    def generate(self, model: str, system: str, prompt: str, images: list[bytes],
                 schema: type[BaseModel], max_output_tokens: int) -> VLMResult: ...


def strict_schema(model: type[BaseModel]) -> dict:
    """JSON schema with $refs inlined and every object closed, as structured-output APIs require."""
    raw = model.model_json_schema()
    defs = raw.get("$defs", {})

    def walk(node):
        if isinstance(node, dict):
            if "$ref" in node:
                return walk(defs[node["$ref"].split("/")[-1]])
            out = {k: walk(v) for k, v in node.items() if k not in ("title", "default", "$defs")}
            if out.get("type") == "object":
                out["additionalProperties"] = False
                out["required"] = list(out.get("properties", {}).keys())
            return out
        if isinstance(node, list):
            return [walk(v) for v in node]
        return node

    return walk(raw)


def _parse(text: str, schema: type[BaseModel]) -> tuple[BaseModel | None, str]:
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text[text.find("{"):]
    try:
        return schema.model_validate_json(text), ""
    except ValidationError as e:
        return None, f"schema validation failed: {e.errors()[:2]}"
    except ValueError as e:
        return None, f"invalid JSON: {e}"


def classify_rate_limit(code, msg: str) -> tuple[bool, bool, float]:
    """(retry, daily, wait_s) for a failed call.

    A 429 is either a per-minute limit, which clears in under a minute and should be waited out,
    or a per-day quota, which will not clear today. The service says which in its message and
    in the wait it asks for; both kinds mention billing, so that word decides nothing.
    """
    wait = 0.0
    m = re.search(r"retry in (?:(\d+)h)?(?:(\d+)m)?([\d.]+)s", msg)
    if m:
        wait = int(m.group(1) or 0) * 3600 + int(m.group(2) or 0) * 60 + float(m.group(3))
    low = msg.lower()
    daily = code == 429 and ("per day" in low or "perday" in low or wait > 300)
    retry = not daily and (not isinstance(code, int) or code == 429 or code >= 500)
    return retry, daily, wait


def load_env_file(path: str | Path = ".env", env: dict | None = None) -> list[str]:
    """Read KEY=VALUE lines from a local file into the environment. Returns the names it set.

    A value in the file wins over one already in the environment. For GEMINI_API_KEY there is one
    extra rule: if the environment already holds a different key and no fallback is named anywhere,
    the old key becomes GEMINI_API_KEY_FALLBACK, so adding a new key never loses the old one.
    """
    env = os.environ if env is None else env
    path = Path(path)
    if not path.exists():
        return []
    pairs = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            pairs[k.strip()] = v.strip().strip('"').strip("'")
    new, old = pairs.get("GEMINI_API_KEY"), env.get("GEMINI_API_KEY")
    if new and old and new != old and "GEMINI_API_KEY_FALLBACK" not in pairs and not env.get("GEMINI_API_KEY_FALLBACK"):
        pairs["GEMINI_API_KEY_FALLBACK"] = old
    for k, v in pairs.items():
        if v:
            env[k] = v
    return [k for k, v in pairs.items() if v]


def gemini_keys(env: dict | None = None) -> list[str]:
    """Keys to try, in order: GEMINI_API_KEY (or GOOGLE_API_KEY), then GEMINI_API_KEY_FALLBACK."""
    env = os.environ if env is None else env
    keys = [env.get("GEMINI_API_KEY") or env.get("GOOGLE_API_KEY"), env.get("GEMINI_API_KEY_FALLBACK")]
    return list(dict.fromkeys(k for k in keys if k))


class GeminiClient:
    provider = "gemini"

    def __init__(self, timeout_s: float = 120.0, thinking_level: str = "") -> None:
        self._thinking_level = thinking_level
        from google import genai  # optional dependency
        from google.genai import types

        opts = types.HttpOptions(timeout=int(timeout_s * 1000))  # the SDK timeout is in milliseconds
        keys = gemini_keys()
        # one client per key; with no key set, the SDK looks for its own defaults and reports what is missing
        self._clients = [genai.Client(api_key=k, http_options=opts) for k in keys] or [genai.Client(http_options=opts)]
        self._active = 0  # index of the key in use; moves on when a key's daily quota is used up
        self._types = types

    def generate(self, model, system, prompt, images, schema, max_output_tokens) -> VLMResult:
        types = self._types
        parts = [types.Part.from_bytes(data=img, mime_type="image/jpeg") for img in images]
        while True:
            try:
                resp = self._clients[self._active].models.generate_content(
                    model=model,
                    contents=parts + [prompt],
                    config=types.GenerateContentConfig(
                        system_instruction=system, response_mime_type="application/json",
                        response_schema=schema, max_output_tokens=max_output_tokens,
                        thinking_config=types.ThinkingConfig(thinking_level=self._thinking_level)
                        if self._thinking_level else None),
                )
                break
            except Exception as e:  # google.genai.errors.APIError subclasses carry .code; transport errors do not
                code, msg = getattr(e, "code", None), str(e)
                retry, daily, wait = classify_rate_limit(code, msg)
                if daily and self._active + 1 < len(self._clients):
                    self._active += 1  # this key is out for the day: carry on with the next one
                    continue
                return VLMResult(None, error=f"{type(e).__name__}: {msg[:400]}", transient=retry, quota=daily, retry_after=wait)
        usage = resp.usage_metadata
        in_tok = getattr(usage, "prompt_token_count", 0) or 0
        out_tok = (getattr(usage, "candidates_token_count", 0) or 0) + (getattr(usage, "thoughts_token_count", 0) or 0)
        if not resp.text:
            return VLMResult(None, in_tok, out_tok, error="empty response (blocked or truncated)")
        data, err = _parse(resp.text, schema)
        return VLMResult(data, in_tok, out_tok, error=err)


class AnthropicClient:
    provider = "anthropic"

    def __init__(self, timeout_s: float = 120.0) -> None:
        import anthropic  # optional dependency

        self._anthropic = anthropic
        # ANTHROPIC_API_KEY or an `ant auth login` profile; the SDK timeout is in seconds
        self._client = anthropic.Anthropic(timeout=timeout_s)

    def generate(self, model, system, prompt, images, schema, max_output_tokens) -> VLMResult:
        import base64

        anthropic = self._anthropic
        content = [{"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                                "data": base64.standard_b64encode(img).decode("ascii")}}
                   for img in images]
        content.append({"type": "text", "text": prompt})
        kwargs = dict(
            model=model, max_tokens=max_output_tokens, system=system,
            messages=[{"role": "user", "content": content}],
            output_config={"format": {"type": "json_schema", "schema": strict_schema(schema)}},
        )
        try:
            if model.startswith(("claude-opus-5", "claude-sonnet-5-5", "claude-fable-5")):
                # these models can decline a request; let the API re-run it on its default fallback
                resp = self._client.beta.messages.create(
                    betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs)
            else:
                resp = self._client.messages.create(**kwargs)
        except anthropic.RateLimitError as e:
            return VLMResult(None, error=f"rate limited after retries: {e.message}")
        except anthropic.APIStatusError as e:
            return VLMResult(None, error=f"API error {e.status_code}: {e.message}")
        except anthropic.APIConnectionError as e:
            return VLMResult(None, error=f"connection error: {e}")
        in_tok, out_tok = resp.usage.input_tokens, resp.usage.output_tokens
        if resp.stop_reason == "refusal":
            return VLMResult(None, in_tok, out_tok, error="model declined the request")
        if resp.stop_reason == "max_tokens":
            return VLMResult(None, in_tok, out_tok, error="output truncated at max_tokens")
        text = next((b.text for b in resp.content if b.type == "text"), "")
        data, err = _parse(text, schema)
        return VLMResult(data, in_tok, out_tok, error=err)


class MockClient:
    """Deterministic stand-in for tests and dry runs. `responder(prompt, schema)` returns a dict."""
    provider = "mock"

    def __init__(self, responder: Callable[[str, type[BaseModel]], dict] | None = None) -> None:
        self.responder = responder
        self.calls: list[str] = []

    def generate(self, model, system, prompt, images, schema, max_output_tokens) -> VLMResult:
        self.calls.append(prompt)
        if self.responder is None:
            return VLMResult(None, error="mock client has no responder")
        try:
            return VLMResult(schema.model_validate(self.responder(prompt, schema)), 1000 * max(1, len(images)), 200)
        except ValidationError as e:
            return VLMResult(None, error=f"schema validation failed: {e.errors()[:2]}")


def make_client(provider: str, timeout_s: float = 120.0, thinking_level: str = "") -> VLMClient | None:
    if provider in ("", "none"):
        return None
    if provider == "gemini":
        return GeminiClient(timeout_s, thinking_level)
    if provider == "anthropic":
        return AnthropicClient(timeout_s)
    if provider == "mock":
        return MockClient()
    raise ValueError(f"unknown vlm.provider: {provider}")


class VLMRunner:
    """Wraps a client with a disk cache (re-runs cost nothing) and per-stage cost accounting."""

    def __init__(self, client: VLMClient, cfg: VLMConfig) -> None:
        self.client, self.cfg = client, cfg
        self.cache_dir = Path(cfg.cache_dir)
        self.ledger: dict[tuple[str, str], CostEntry] = {}
        self._last_call = 0.0
        self.live_calls = 0   # requests actually sent (cache hits are free)
        self.skipped = 0      # optional calls not made because the request budget was reached

    def call(self, stage: str, model: str, system: str, prompt: str, images: list[bytes],
             schema: type[BaseModel], optional: bool = False) -> VLMResult:
        h = hashlib.sha256()
        for part in (self.client.provider, model, system, prompt, schema.__name__,
                     json.dumps(schema.model_json_schema(), sort_keys=True)):
            h.update(part.encode("utf-8"))
            h.update(b"\x00")
        for img in images:
            h.update(hashlib.sha256(img).digest())
        path = self.cache_dir / f"{h.hexdigest()}.json"
        entry = self.ledger.setdefault((stage, model), CostEntry(stage=stage, model=model))

        if path.exists():
            try:
                res = VLMResult(schema.model_validate_json(path.read_text(encoding="utf-8")), cached=True)
                entry.cached_calls += 1
                return res
            except ValidationError:
                path.unlink()

        if optional and self.cfg.max_requests and self.live_calls >= self.cfg.max_requests:
            self.skipped += 1
            return VLMResult(None, error="request budget reached")
        price = self.cfg.prices.get(model)
        for attempt in range(self.cfg.max_retries + 1):
            pause = self.cfg.min_interval_s - (time.time() - self._last_call)
            if pause > 0:
                time.sleep(pause)
            res = self.client.generate(model, system, prompt, images, schema, self.cfg.max_output_tokens)
            self._last_call = time.time()
            self.live_calls += 1
            entry.calls += 1
            entry.input_tokens += res.input_tokens
            entry.output_tokens += res.output_tokens
            if price:
                entry.usd += self.cfg.batch_discount * (
                    res.input_tokens * price.input_per_mtok + res.output_tokens * price.output_per_mtok) / 1e6
            if res.quota:
                raise QuotaExhausted(res.error)
            if res.data is not None or not res.transient or attempt == self.cfg.max_retries:
                break
            wait = max(min(30.0, self.cfg.retry_backoff_s * 2 ** attempt), min(90.0, res.retry_after + 1 if res.retry_after else 0.0))
            if any(k in (res.error or "") for k in ("503", "UNAVAILABLE", "overloaded")):
                wait = max(wait, min(120.0, self.cfg.overload_backoff_s * 2 ** attempt))  # the model is busy: be patient
            time.sleep(wait)
        if res.data is not None and self.client.provider != "mock":
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            path.write_text(res.data.model_dump_json(), encoding="utf-8")
        return res

    def costs(self) -> list[CostEntry]:
        return [e.model_copy(update={"usd": round(e.usd, 6)}) for e in self.ledger.values()]
