"""Model gateway for sealed agent containers.

The agent container sits on a network with no internet. This gateway is its only route to the
model: it forwards OpenAI-compatible calls to UPSTREAM_URL and nothing else. Per slot (one slot
per agent container) it

- caps model calls per episode (MAX_CALLS, default 15: one call per kernel cell), answering
  further calls with a plain stop message so the agent ends its turn;
- records finish_reason per call, so a sweep with too many truncated or empty replies can be
  thrown away (a dead tunnel looks like a model that never answers);
- reports what the upstream is serving, so a sweep can refuse a wrong model;
- serves chat calls only on slots the driver registered with the admin key, so code inside
  the sealed network cannot mint itself fresh call budgets on made-up slots. Drivers use a
  random slot name per episode and close it afterwards;
- passes only plain requests: text and inline (data:) images, a fixed set of sampling fields,
  n = 1, and the model the driver pinned for the slot. vLLM (and most OpenAI-compatible
  servers) fetch remote media URLs, which would be a road to the web from the sealed network
  (Prime Intellect, "Uncovering a universal offline sandbox escape", 2026); a model field the
  agent controls would let its code call a stronger model behind an API upstream.

Admin routes need X-Admin-Key = GEO_RLM_ADMIN_KEY; the agent does not have it.

Run: uvicorn deploy.gateway:app --host 0.0.0.0 --port 9000
"""

import hmac
import json
import os
import threading
import time

import httpx
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse, Response, StreamingResponse

_lock = threading.Lock()
_slots: dict[str, dict] = {}  # only slots the driver registered (admin key) take model calls


def _fresh(model: str | None = None, overrides: dict | None = None) -> dict:
    return {"calls": 0, "finish": [], "capped": 0, "model": model, "overrides": overrides or {}, "transcript": None}


def _strip_images(messages: list) -> list:
    """The conversation for audit logs, with image bytes replaced by a placeholder."""
    out = []
    for m in messages:
        m = dict(m)
        if isinstance(m.get("content"), list):
            m["content"] = [{"type": "text", "text": "<image>"} if isinstance(p, dict) and p.get("type") == "image_url"
                            else p for p in m["content"]]
        out.append(m)
    return out


# Request fields passed upstream. Anything else (chat_template, mm_processor_kwargs,
# media_io_kwargs, documents, ...) is refused: several of them change what the server loads.
ALLOWED_FIELDS = {
    "model", "messages", "stream", "stream_options", "temperature", "top_p", "top_k", "min_p",
    "max_tokens", "max_completion_tokens", "stop", "seed", "presence_penalty", "frequency_penalty",
    "repetition_penalty", "tools", "tool_choice", "parallel_tool_calls", "n", "logprobs",
    "top_logprobs", "reasoning_effort", "user", "chat_template_kwargs", "skip_special_tokens",
    "include_stop_str_in_output", "store", "metadata",
}
ALLOWED_PARTS = {"text", "image_url"}
MAX_IMAGES = 64  # per request; matches deploy/serve_vllm.py --limit-mm-per-prompt


def check_request(body: dict) -> str | None:
    """Why `body` must not go upstream, or None if it may."""
    extra = sorted(set(body) - ALLOWED_FIELDS)
    if extra:
        return f"fields not allowed: {extra}"
    if body.get("n", 1) != 1:
        return "n must be 1"
    msgs = body.get("messages")
    if not isinstance(msgs, list):
        return "messages must be a list"
    for m in msgs:
        if not isinstance(m, dict):
            return "each message must be an object"
        content = m.get("content")
        if content is None or isinstance(content, str):
            continue
        if not isinstance(content, list):
            return "content must be a string or a list of parts"
        for part in content:
            kind = part.get("type") if isinstance(part, dict) else None
            if kind not in ALLOWED_PARTS:
                return f"content part type not allowed: {kind!r}"
            if kind == "image_url":
                img = part.get("image_url")
                url = img.get("url") if isinstance(img, dict) else None
                if not (isinstance(url, str) and url.startswith("data:image/")):
                    return "images must be inline data:image/... URLs"
    return None


def _cfg() -> tuple[str, int, str | None, str | None]:
    return (os.environ.get("UPSTREAM_URL", "http://127.0.0.1:8001/v1").rstrip("/"),
            int(os.environ.get("MAX_CALLS", "15")),
            os.environ.get("GEO_RLM_ADMIN_KEY"),
            os.environ.get("UPSTREAM_API_KEY"))


def _admin(key: str | None) -> None:
    """Admin routes need the key; with none configured they are refused (fail closed) unless
    GEO_RLM_INSECURE_NO_ADMIN=1 (local tests and dev only)."""
    _, _, expected, _ = _cfg()
    if expected is None:
        if os.environ.get("GEO_RLM_INSECURE_NO_ADMIN") != "1":
            raise HTTPException(status_code=403, detail="admin key not configured")
        return
    if not (key and hmac.compare_digest(key, expected)):
        raise HTTPException(status_code=403, detail="admin key required")


def _count_images(body: dict) -> int:
    return sum(1 for m in body.get("messages") or [] if isinstance(m.get("content"), list)
               for p in m["content"] if isinstance(p, dict) and p.get("type") == "image_url")


def _overflow(status: int, content: bytes) -> bool:
    """Upstream refused the request for length (context or image count): the model's own doing."""
    if status != 400:
        return False
    text = content.decode(errors="replace").lower()
    return any(k in text for k in ("context length", "maximum context", "too many", "limit_mm", "at most"))


def _stop_message(model: str, stream: bool,
                  text: str = "Model call limit for this round reached. The round is over.") -> Response:
    if not stream:
        return JSONResponse({"id": "cap", "object": "chat.completion", "created": int(time.time()), "model": model,
                             "choices": [{"index": 0, "finish_reason": "stop",
                                          "message": {"role": "assistant", "content": text}}],
                             "usage": {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}})

    def gen():
        for delta, fr in (({"role": "assistant", "content": text}, None), ({}, "stop")):
            d = {"id": "cap", "object": "chat.completion.chunk", "created": int(time.time()), "model": model,
                 "choices": [{"index": 0, "delta": delta, "finish_reason": fr}]}
            yield f"data: {json.dumps(d)}\n\n".encode()
        yield b"data: [DONE]\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")


def build_app(transport: httpx.AsyncBaseTransport | None = None) -> FastAPI:
    app = FastAPI(title="geo-rlm model gateway")

    def client() -> httpx.AsyncClient:
        upstream, _, _, api_key = _cfg()
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        return httpx.AsyncClient(base_url=upstream, timeout=600, transport=transport, headers=headers)

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/slot/{slot}/v1/models")
    async def models(slot: str):
        async with client() as c:
            r = await c.get("/models")
        return Response(r.content, status_code=r.status_code, media_type="application/json")

    @app.post("/slot/{slot}/v1/chat/completions")
    async def chat(slot: str, request: Request):
        body = await request.json()
        _, cap, _, _ = _cfg()
        if not isinstance(body, dict) or (why := check_request(body)) is not None:
            raise HTTPException(status_code=400, detail=why or "body must be an object")
        with _lock:
            st = _slots.get(slot)
            if st is None:
                raise HTTPException(status_code=404, detail="unknown slot")
            if st["model"]:
                body["model"] = st["model"]
            if st["overrides"]:
                if "max_completion_tokens" in st["overrides"] or "max_tokens" in st["overrides"]:
                    body.pop("max_tokens", None)
                    body.pop("max_completion_tokens", None)
                body.update(st["overrides"])
            if st["calls"] >= cap:
                st["capped"] += 1
                return _stop_message(body.get("model", ""), bool(body.get("stream")))
            if _count_images(body) > MAX_IMAGES:
                # Images added outside the skill's accounting (e.g. Prime Agent's attach_image).
                st["capped"] += 1
                st["finish"].append({"call": st["calls"] + 1, "finish_reason": "length"})
                return _stop_message(body.get("model", ""), bool(body.get("stream")),
                                     f"Image limit for this round reached ({MAX_IMAGES}). The round is over.")
            st["calls"] += 1
            call_no = st["calls"]
            st["transcript"] = _strip_images(body.get("messages") or [])

        def record(reason, usage=None):
            entry = {"call": call_no, "finish_reason": reason}
            if usage:  # token accounting for the efficiency comparison
                entry |= {k: usage.get(k) for k in ("prompt_tokens", "completion_tokens") if k in usage}
            with _lock:
                if slot in _slots:  # may have been closed while the call ran
                    _slots[slot]["finish"].append(entry)

        if not body.get("stream"):
            async with client() as c:
                r = await c.post("/chat/completions", json=body)
            reason = "length" if _overflow(r.status_code, r.content) else None
            usage = None
            try:
                d = r.json()
                usage = d.get("usage")
                reason = d["choices"][0].get("finish_reason")
            except Exception:  # noqa: BLE001 - an unparseable reply counts as missing finish_reason
                pass
            record(reason, usage)
            return Response(r.content, status_code=r.status_code, media_type="application/json")

        c = client()
        req = c.build_request("POST", "/chat/completions", json=body)
        r = await c.send(req, stream=True)
        early = None
        if r.status_code == 400:
            await r.aread()
            early = "length" if _overflow(400, r.content) else None

        async def relay():
            reason, usage = early, None
            if r.status_code == 400:
                try:
                    yield r.content
                finally:
                    record(reason)
                    await r.aclose()
                    await c.aclose()
                return
            buf = b""
            try:
                async for chunk in r.aiter_bytes():
                    buf += chunk
                    *lines, buf = buf.split(b"\n")
                    for line in lines:
                        if line.startswith(b"data: ") and line[6:].strip() not in (b"", b"[DONE]"):
                            try:
                                d = json.loads(line[6:])
                                usage = d.get("usage") or usage
                                for ch in d.get("choices", []):
                                    reason = ch.get("finish_reason") or reason
                            except ValueError:
                                pass
                    yield chunk
            finally:
                record(reason, usage)
                await r.aclose()
                await c.aclose()

        return StreamingResponse(relay(), status_code=r.status_code,
                                 media_type=r.headers.get("content-type", "text/event-stream"))

    @app.post("/admin/slot/{slot}/reset")
    async def reset_slot(slot: str, request: Request, x_admin_key: str | None = Header(default=None)):
        """Register `slot` (or zero it) and return its previous stats. Optional JSON body
        {"model": id, "overrides": {...}} pins the upstream model and sampling fields
        (temperature, token budget, chat_template_kwargs) for every call on the slot."""
        _admin(x_admin_key)
        raw = await request.body()
        cfg = (json.loads(raw) or {}) if raw else {}
        with _lock:
            prev = _slots.get(slot, _fresh())
            _slots[slot] = _fresh(cfg.get("model"), cfg.get("overrides"))
        return prev

    @app.post("/admin/slot/{slot}/close")
    def close_slot(slot: str, x_admin_key: str | None = Header(default=None)):
        """Unregister `slot` and return its stats; later calls on it get 404."""
        _admin(x_admin_key)
        with _lock:
            st = _slots.pop(slot, None)
        if st is None:
            raise HTTPException(status_code=404, detail="unknown slot")
        return st

    @app.get("/admin/slot/{slot}")
    def get_slot(slot: str, x_admin_key: str | None = Header(default=None)):
        _admin(x_admin_key)
        with _lock:
            st = _slots.get(slot)
        if st is None:
            raise HTTPException(status_code=404, detail="unknown slot")
        return dict(st)

    return app


app = build_app()
