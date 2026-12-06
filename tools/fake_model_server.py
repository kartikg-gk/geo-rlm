"""Fake OpenAI-compatible model for smoke tests. Logs what the model saw.

Scripts (second argument, default "smoke"):
  smoke  one python_repl cell (look east, attach, status), then answers FAKE_OK.
  full   a whole game over five cells: a look loop, zoom + read + crop + attach, pin, move,
         a loop that runs past the 12-action budget, a cell that raises, then guess. Answers
         FAKE_DONE. Expected env actions: 4 look, zoom, pin, move, 5 look (= 12), then guess.

    python -I tools/fake_model_server.py <log.jsonl> [smoke|full]   # 127.0.0.1:8011
"""
import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer

LOG = sys.argv[1]
SCRIPT = sys.argv[2] if len(sys.argv) > 2 else "smoke"
CELLS = {
    "smoke": ["\n".join([
        "import geo_rlm_skill as geo",
        "v = await geo.look(90)",
        "print(v)",
        "print(await geo.attach(v, caption='east'))",
        "print(geo.status())",
    ])],
    "full": ["\n".join(c) for c in [
        ["import geo_rlm_skill as geo",
         "vs = [await geo.look(h) for h in (0, 90, 180, 270)]",
         "print([v.actions_left for v in vs])"],
        ["v = await geo.zoom(30)",
         "img = await geo.read(v)",
         "w, h = img.size",
         "print(await geo.attach(img.crop((0, 0, w // 2, h // 2)), caption='top-left'))",
         "print(await geo.pin(48.85, 2.35))",
         "print(await geo.move('forward'))"],
        ["for i in range(10):",
         "    r = await geo.look(i * 36)",
         "print(r)",
         "print(geo.status())"],
        ["raise ValueError('boom')"],
        ["g = await geo.guess(48.85, 2.35)",
         "print(g)",
         "print(geo.history()[-1])"],
    ]],
}[SCRIPT]
FINAL = {"smoke": "FAKE_OK", "full": "FAKE_DONE"}[SCRIPT]


def chunk(delta, finish=None):
    d = {"id": "x", "object": "chat.completion.chunk", "created": 0, "model": "fake-qwen",
         "choices": [{"index": 0, "delta": delta, "finish_reason": finish}]}
    return f"data: {json.dumps(d)}\n\n".encode()


class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def do_GET(self):
        body = json.dumps({"object": "list", "data": [{"id": "fake-qwen", "object": "model"}]}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        msgs = req.get("messages", [])
        raw = json.dumps(msgs)
        with open(LOG, "a", encoding="utf-8") as f:
            f.write(json.dumps({"n_msgs": len(msgs), "n_images": raw.count('"type": "image_url"'),
                                "system_has_skill": "geo_rlm_skill" in json.dumps(msgs[:2]),
                                "fields": sorted(req)}) + "\n")
        with open(LOG + ".last", "w", encoding="utf-8") as f:
            json.dump([{k: str(v)[:1500] for k, v in m.items()} for m in msgs[-3:]], f, indent=1)
        with open(LOG + ".first", "w", encoding="utf-8") as f:  # system prompt + first user turn
            json.dump([{k: str(v)[:20000] for k, v in m.items()} for m in msgs[:2]], f, indent=1)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.end_headers()
        done = sum(1 for m in msgs if m.get("role") == "tool")
        if done < len(CELLS):
            call = {"index": 0, "id": f"call_{done + 1}", "type": "function",
                    "function": {"name": "python_repl", "arguments": json.dumps({"code": CELLS[done]})}}
            self.wfile.write(chunk({"role": "assistant", "tool_calls": [call]}))
            self.wfile.write(chunk({}, "tool_calls"))
        else:
            self.wfile.write(chunk({"role": "assistant", "content": FINAL}))
            self.wfile.write(chunk({}, "stop"))
        self.wfile.write(b"data: [DONE]\n\n")


HTTPServer(("127.0.0.1", 8011), H).serve_forever()
