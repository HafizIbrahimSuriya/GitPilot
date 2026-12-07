"""A fake AI server for GitPilot's tests (standard library only).

It speaks the OpenAI chat API (also Anthropic's /v1/messages and Ollama's /api/tags) and can imitate the ways real
servers misbehave. Pick the behaviour with `server.mode`; every request it receives is kept in `server.log`.

Modes (several can be combined in one string, e.g. "auth strict_roles"):
  ok                 normal answer: "ready: <last user message>"
  empty400_temp      HTTP 400 with an EMPTY body when the request has "temperature"   (what the Groq screenshot looked like)
  empty400_max       HTTP 400 with an empty body when the request has "max_tokens"
  empty400_always    HTTP 400 with an empty body, always
  html400            HTTP 400 with an HTML page
  auth               401 unless the key is "good-key"
  strict_roles       500 when two messages in a row have the same role (Mistral/Gemma style templates)
  nosystem           500 when a "system" message is present
  ctxlimit           400 "exceeds the available context size" when the prompt is longer than 12000 characters
  model404           404 model not found (Ollama style)
  rate429            429 always
  badjson            200 with an HTML page
  think              answer wrapped in <think>...</think>
  reasoning_empty    empty content with finish_reason "length" (a reasoning model that ran out of tokens)
  groqtools          like Groq + gpt-oss: 400 'Tool choice is none, but model called a tool' unless the request declares `tools`;
                     with tools the model answers with a NATIVE tool_call, then plain text after the tool result
  notools            400 'does not support tools' when the request has `tools`
  toolcall           first answer is a ```tool block calling check_setup, then a plain answer once the tool result arrives
  commitjson         answers git-commit prompts with valid JSON
  pegfail            500 "The model produced output that does not match the expected peg-native format" when the request
                     has `tools` (llama-server + a tiny model); fine without tools
  truncate           the answer is cut off (finish_reason "length") in the middle of a word; when asked to continue it
                     repeats the last words and finishes
"""
from __future__ import annotations

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CUT_FULL = "Here is how it works: GitPilot reads your repos and example commands finish the job. Done."
CUT_AT = 43


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *a):          # keep the test output clean
        pass

    def _send(self, code: int, body: bytes = b"", ctype: str = "application/json") -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _json(self, code: int, obj) -> None:
        self._send(code, json.dumps(obj).encode())

    def do_GET(self):
        if self.path.endswith("/health"):
            return self._json(200, {"status": "ok"})
        if self.path.endswith("/models"):
            return self._json(200, {"data": [{"id": "local"}]})
        if self.path == "/api/tags":
            return self._json(200, {"models": [{"name": "llama3.1:latest"}, {"name": "qwen2.5:3b"}]})
        self._send(404)

    def do_POST(self):
        srv = self.server
        raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
        try:
            body = json.loads(raw)
        except ValueError:
            body = {"_raw": raw.decode("utf-8", "replace")}
        mode = srv.mode
        srv.log.append({"path": self.path, "headers": {k.lower(): v for k, v in self.headers.items()}, "body": body})
        msgs = body.get("messages") or []
        total = sum(len(str(m.get("content", ""))) for m in msgs)
        has = lambda name: name in mode.split()      # noqa: E731

        if has("empty400_always"):
            return self._send(400)
        if has("empty400_temp") and "temperature" in body:
            return self._send(400)
        if has("empty400_max") and "max_tokens" in body:
            return self._send(400)
        if has("auth") and self.headers.get("authorization") != "Bearer good-key":
            return self._json(401, {"error": {"message": "Invalid API Key", "type": "invalid_request_error"}})
        if has("strict_roles") and any(a.get("role") == b.get("role") for a, b in zip(msgs, msgs[1:])):
            return self._json(500, {"error": {"message": "Conversation roles must alternate user/assistant/user/assistant/..."}})
        if has("nosystem") and any(m.get("role") == "system" for m in msgs):
            return self._json(500, {"error": {"message": "System role not supported"}})
        if has("ctxlimit") and total > 12000:
            return self._json(400, {"error": {"message": "the request exceeds the available context size (n_ctx)"}})
        if has("html400"):
            return self._send(400, b"<html><body>Bad Request</body></html>", "text/html")
        if has("model404"):
            return self._json(404, {"error": {"message": "model 'x' not found, try pulling it first"}})
        if has("rate429"):
            return self._json(429, {"error": {"message": "rate limited"}})
        if has("badjson"):
            return self._send(200, b"<html>not json</html>", "text/html")
        if has("think"):
            return self._json(200, {"choices": [{"finish_reason": "stop", "message": {"role": "assistant",
                              "content": "<think>hmm, let me think</think>\nready"}}]})
        if has("reasoning_empty"):
            return self._json(200, {"choices": [{"finish_reason": "length", "message": {"role": "assistant",
                              "content": "", "reasoning": "thinking..."}}]})
        if self.path.endswith("/v1/messages"):      # Anthropic
            return self._json(200, {"content": [{"type": "text", "text": "ready (anthropic)"}]})

        last = next((str(m.get("content", "")) for m in reversed(msgs) if m.get("role") == "user"), "")
        if has("notools") and "tools" in body:
            return self._json(400, {"error": {"message": "registry.ollama.ai/library/tiny does not support tools"}})
        if has("groqtools"):
            if "tools" not in body:
                return self._json(400, {"error": {"message": "Tool choice is none, but model called a tool", "type": "invalid_request_error"}})
            if last.startswith("[tool_result"):
                return self._json(200, {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": "All done."}}]})
            return self._json(200, {"choices": [{"finish_reason": "tool_calls", "message": {"role": "assistant", "content": None,
                              "tool_calls": [{"id": "1", "type": "function", "function": {"name": "check_setup", "arguments": "{}"}}]}}]})
        if has("pegfail") and "tools" in body:
            return self._json(500, {"error": {"code": 500, "message": "The model produced output that does not match the expected peg-native format",
                                              "type": "server_error"}})
        if has("truncate"):
            if last.startswith("Your last message was cut off"):
                tail = last.split("<<", 1)[1].split(">>", 1)[0]
                return self._json(200, {"choices": [{"finish_reason": "stop", "message": {"role": "assistant",
                                  "content": tail + CUT_FULL[CUT_AT:]}}]})
            return self._json(200, {"choices": [{"finish_reason": "length", "message": {"role": "assistant",
                              "content": CUT_FULL[:CUT_AT]}}]})
        text = "ready: " + last[:40]
        if has("toolcall"):
            text = "All done." if last.startswith("[tool_result") else \
                'Checking.\n```tool\n{"tool": "check_setup", "args": {}}\n```'
        if has("commitjson") and "Groups:" in last:
            groups = json.loads(last.split("Groups:\n", 1)[1])
            text = json.dumps({"commits": [{"id": g["id"], "subject": f"feat: add {g['label'].strip('/')}", "body": ""}
                                           for g in groups]})
        self._json(200, {"choices": [{"finish_reason": "stop", "message": {"role": "assistant", "content": text}}]})


class MockServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, port: int = 0):
        super().__init__(("127.0.0.1", port), _Handler)
        self.mode = "ok"
        self.log: list = []
        self._thread = threading.Thread(target=self.serve_forever, daemon=True)

    @property
    def port(self) -> int:
        return self.server_address[1]

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.port}/v1"

    def start(self) -> "MockServer":
        self._thread.start()
        return self

    def stop(self) -> None:
        self.shutdown()
        self.server_close()

    def reset(self, mode: str = "ok") -> None:
        self.mode = mode
        self.log.clear()


if __name__ == "__main__":      # run by hand:  python tests/mock_server.py 8080   (also used as the fake llama-server)
    import sys
    import time

    port = int(sys.argv[sys.argv.index("--port") + 1]) if "--port" in sys.argv else (int(sys.argv[1]) if len(sys.argv) > 1 else 8080)
    if "--delay" in sys.argv:
        time.sleep(float(sys.argv[sys.argv.index("--delay") + 1]))
    print(f"mock AI server on http://127.0.0.1:{port}/v1", flush=True)
    MockServer(port).serve_forever()
