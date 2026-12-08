import json

import httpx
import pytest
from fastapi.testclient import TestClient


def fake_upstream(finish="stop"):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "Qwen/Qwen3.5-4B"}]})
        body = json.loads(request.content)
        if body.get("stream"):
            chunks = [
                {"choices": [{"index": 0, "delta": {"content": "hi"}, "finish_reason": None}]},
                {"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]},
            ]
            raw = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
            return httpx.Response(200, content=raw.encode(), headers={"content-type": "text/event-stream"})
        return httpx.Response(200, json={"choices": [{"index": 0, "finish_reason": finish,
                                                      "message": {"role": "assistant", "content": "hi"}}]})
    return httpx.MockTransport(handler)


@pytest.fixture
def gw(monkeypatch):
    monkeypatch.setenv("UPSTREAM_URL", "http://upstream/v1")
    monkeypatch.setenv("MAX_CALLS", "3")
    monkeypatch.setenv("GEO_RLM_ADMIN_KEY", "k")
    from deploy import gateway

    gateway._slots.clear()
    c = TestClient(gateway.build_app(transport=fake_upstream()))
    for slot in ("0", "1"):
        c.post(f"/admin/slot/{slot}/reset", headers=ADMIN)
    return c


ADMIN = {"X-Admin-Key": "k"}


def call(c, stream=False, slot="0"):
    return c.post(f"/slot/{slot}/v1/chat/completions", json={"model": "m", "stream": stream, "messages": []})


def test_models_passthrough(gw):
    assert gw.get("/slot/0/v1/models").json()["data"][0]["id"] == "Qwen/Qwen3.5-4B"


def test_cap_per_slot(gw):
    for _ in range(3):
        assert "hi" in call(gw).text
    capped = call(gw)
    assert "limit" in capped.json()["choices"][0]["message"]["content"]
    assert "hi" in call(gw, slot="1").text  # other slot unaffected


def test_stream_records_finish_reason_and_capped_stream(gw):
    r = call(gw, stream=True)
    assert "data: [DONE]" in r.text
    stats = gw.get("/admin/slot/0", headers={"X-Admin-Key": "k"}).json()
    assert stats["finish"] == [{"call": 1, "finish_reason": "stop"}]
    call(gw, stream=True); call(gw, stream=True)
    assert "limit" in call(gw, stream=True).text


def test_admin_needs_key_and_reset_returns_stats(gw):
    call(gw)
    assert gw.get("/admin/slot/0").status_code == 403
    prev = gw.post("/admin/slot/0/reset", headers={"X-Admin-Key": "k"}).json()
    assert prev["calls"] == 1
    assert gw.get("/admin/slot/0", headers={"X-Admin-Key": "k"}).json()["calls"] == 0


def test_unregistered_slot_refused(gw):
    # agent code inside the sealed network could otherwise mint fresh 30-call budgets
    r = call(gw, slot="made-up")
    assert r.status_code == 404
    assert gw.get("/admin/slot/made-up", headers=ADMIN).status_code == 404


def test_close_returns_stats_and_unregisters(gw):
    call(gw)
    stats = gw.post("/admin/slot/0/close", headers=ADMIN).json()
    assert stats["calls"] == 1
    assert call(gw).status_code == 404
    assert gw.post("/admin/slot/0/close").status_code == 403


def chat(c, body, slot="0"):
    return c.post(f"/slot/{slot}/v1/chat/completions", json={"model": "m", "messages": [], **body})


@pytest.mark.parametrize("part", [
    {"type": "image_url", "image_url": {"url": "https://api.github.com/users/x/repos"}},
    {"type": "image_url", "image_url": {"url": "file:///etc/passwd"}},
    {"type": "image_url", "image_url": "http://example.com/a.jpg"},
    {"type": "video_url", "video_url": {"url": "https://example.com/v.mp4"}},
    {"type": "audio_url", "audio_url": {"url": "https://example.com/a.wav"}},
    {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}},
    {"type": "file", "file": {"file_url": "https://example.com/x.pdf"}},
    {"type": "input_file", "file_url": "https://example.com/x"},
])
def test_remote_media_and_unknown_parts_refused(gw, part):
    # vLLM fetches remote media URLs: an open path to the web from the sealed network
    # (cf. Prime Intellect, "Uncovering a universal offline sandbox escape").
    r = chat(gw, {"messages": [{"role": "user", "content": [part]}]})
    assert r.status_code == 400


def test_inline_images_and_text_pass(gw):
    parts = [{"type": "text", "text": "hi"},
             {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAAA"}}]
    r = chat(gw, {"messages": [{"role": "user", "content": parts},
                               {"role": "tool", "tool_call_id": "1", "content": parts}]})
    assert r.status_code == 200


@pytest.mark.parametrize("key", ["chat_template", "mm_processor_kwargs", "media_io_kwargs", "documents"])
def test_unlisted_request_fields_refused(gw, key):
    assert chat(gw, {key: "x"}).status_code == 400


def test_slot_model_is_pinned(gw, monkeypatch):
    seen = []
    from deploy import gateway

    def handler(request):
        seen.append(json.loads(request.content)["model"])
        return httpx.Response(200, json={"choices": [{"index": 0, "finish_reason": "stop",
                                                      "message": {"role": "assistant", "content": "hi"}}]})
    c = TestClient(gateway.build_app(transport=httpx.MockTransport(handler)))
    c.post("/admin/slot/p/reset", headers=ADMIN, json={"model": "Qwen/Qwen3.5-4B"})
    chat(c, {"model": "gpt-giant"}, slot="p")
    assert seen == ["Qwen/Qwen3.5-4B"]  # agent code can't switch to a stronger model upstream


def test_n_capped_to_one(gw):
    assert chat(gw, {"n": 8}).status_code == 400


def test_slot_sampling_overrides_win(gw):
    # The RLM arm can't set sampling itself (Prime Agent sends none); the driver pins it per
    # slot so both arms sample alike, and agent code can't change it.
    seen = []
    from deploy import gateway

    def handler(request):
        seen.append(json.loads(request.content))
        return httpx.Response(200, json={"choices": [{"index": 0, "finish_reason": "stop",
                                                      "message": {"role": "assistant", "content": "hi"}}]})
    c = TestClient(gateway.build_app(transport=httpx.MockTransport(handler)))
    over = {"temperature": 1.0, "max_completion_tokens": 4096, "chat_template_kwargs": {"enable_thinking": False}}
    c.post("/admin/slot/s/reset", headers=ADMIN, json={"model": "M", "overrides": over})
    chat(c, {"temperature": 0.0, "chat_template_kwargs": {"enable_thinking": True}, "max_tokens": 99}, slot="s")
    assert seen[0]["temperature"] == 1.0 and seen[0]["max_completion_tokens"] == 4096
    assert seen[0]["chat_template_kwargs"] == {"enable_thinking": False}
    assert "max_tokens" not in seen[0]  # one budget, the pinned one


def test_too_many_images_capped_not_missing(gw, monkeypatch):
    # Backstop for images added outside the skill (Prime Agent's own attach_image): a request
    # over the image limit ends the round like the call cap, recorded as "length", never as a
    # missing finish_reason (which would void the sweep).
    from deploy import gateway
    monkeypatch.setattr(gateway, "MAX_IMAGES", 3)
    img = {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAAA"}}
    r = chat(gw, {"messages": [{"role": "user", "content": [img] * 4}]})
    assert "limit" in r.json()["choices"][0]["message"]["content"]
    st = gw.get("/admin/slot/0", headers=ADMIN).json()
    assert st["finish"][-1]["finish_reason"] == "length" and st["capped"] == 1


def test_upstream_context_overflow_recorded_as_length(monkeypatch):
    from deploy import gateway
    monkeypatch.setenv("UPSTREAM_URL", "http://upstream/v1")
    monkeypatch.setenv("GEO_RLM_ADMIN_KEY", "k")
    gateway._slots.clear()

    def handler(request):
        return httpx.Response(400, json={"error": {"message": "This model's maximum context length is 32768 tokens"}})
    c = TestClient(gateway.build_app(transport=httpx.MockTransport(handler)))
    c.post("/admin/slot/s/reset", headers=ADMIN)
    chat(c, {}, slot="s")
    assert c.get("/admin/slot/s", headers=ADMIN).json()["finish"] == [{"call": 1, "finish_reason": "length"}]


def test_usage_recorded_per_call(gw, monkeypatch):
    from deploy import gateway

    def handler(request):
        return httpx.Response(200, json={"choices": [{"index": 0, "finish_reason": "stop",
                                                      "message": {"role": "assistant", "content": "hi"}}],
                                         "usage": {"prompt_tokens": 1200, "completion_tokens": 30}})
    c = TestClient(gateway.build_app(transport=httpx.MockTransport(handler)))
    c.post("/admin/slot/u/reset", headers=ADMIN)
    chat(c, {}, slot="u")
    f = c.get("/admin/slot/u", headers=ADMIN).json()["finish"][0]
    assert f["prompt_tokens"] == 1200 and f["completion_tokens"] == 30


def test_stream_usage_recorded(gw):
    from deploy import gateway

    def handler(request):
        chunks = [{"choices": [{"index": 0, "delta": {"content": "hi"}, "finish_reason": None}]},
                  {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]},
                  {"choices": [], "usage": {"prompt_tokens": 900, "completion_tokens": 12}}]
        raw = "".join(f"data: {json.dumps(x)}\n\n" for x in chunks) + "data: [DONE]\n\n"
        return httpx.Response(200, content=raw.encode(), headers={"content-type": "text/event-stream"})
    c = TestClient(gateway.build_app(transport=httpx.MockTransport(handler)))
    c.post("/admin/slot/v/reset", headers=ADMIN)
    chat(c, {"stream": True}, slot="v")
    f = c.get("/admin/slot/v", headers=ADMIN).json()["finish"][0]
    assert f == {"call": 1, "finish_reason": "stop", "prompt_tokens": 900, "completion_tokens": 12}


def test_close_returns_last_conversation_without_image_bytes(gw):
    # For auditing what code the model ran (reward-hack review): the last request carries the
    # whole conversation; image data is replaced by a placeholder.
    img = {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAAA"}}
    msgs = [{"role": "user", "content": [{"type": "text", "text": "go"}, img]},
            {"role": "assistant", "content": None, "tool_calls": [{"id": "1", "type": "function",
             "function": {"name": "python_repl", "arguments": "{\"code\": \"print(1)\"}"}}]},
            {"role": "tool", "tool_call_id": "1", "content": "1"}]
    chat(gw, {"messages": msgs})
    st = gw.post("/admin/slot/0/close", headers=ADMIN).json()
    t = json.dumps(st["transcript"])
    assert "print(1)" in t and "AAAA" not in t and "<image>" in t


def test_admin_fails_closed_without_key_or_dev_flag(monkeypatch):
    monkeypatch.delenv("GEO_RLM_INSECURE_NO_ADMIN")
    monkeypatch.setenv("UPSTREAM_URL", "http://upstream/v1")
    from deploy import gateway

    c = TestClient(gateway.build_app(transport=fake_upstream()))
    assert c.post("/admin/slot/z/reset").status_code == 403
