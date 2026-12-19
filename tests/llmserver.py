"""A real, minimal OpenAI-compatible model server for the review tests.

The reviewer talks to Ollama, llama.cpp, vLLM or LM Studio over HTTP. Rather
than patching the client, these tests run a genuine HTTP server on a loopback
port that implements the same two endpoints those harnesses expose, so the
client exercises real sockets, real JSON, real status codes and real timeouts.

The server is scriptable: each queued :class:`Reply` describes how the next
request is answered, which is how failure paths (timeouts, 5xx, JSON-mode
rejection, unparseable content) are reproduced faithfully.
"""

from __future__ import annotations

import json
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any


@dataclass
class Reply:
    """How the server answers one ``/chat/completions`` request."""

    content: str | None = None
    status: int = 200
    raw_body: str | None = None
    delay: float = 0.0
    reject_json_mode: bool = False
    #: Reject only ``response_format.type == "json_schema"``, the way a server
    #: that understands ``json_object`` but not full schemas does. Lets a test
    #: land on the middle rung of the downgrade ladder.
    reject_schema_mode: bool = False
    #: Return ``message.content`` as a list of parts, as some servers do.
    content_as_parts: bool = False
    #: Return a well-formed response with an empty ``choices`` array.
    empty_choices: bool = False
    model: str | None = None


DEFAULT_CONTENT = json.dumps(
    {
        "event_confirmed": True,
        "confidence": 0.82,
        "severity": "medium",
        "summary": "Two people walk across the driveway.",
        "objects_seen": ["person"],
        "rationale": "Both figures are clearly visible in consecutive frames.",
    }
)


@dataclass
class ModelServer:
    """Controls a running server instance."""

    host: str
    port: int
    model_ids: list[str]
    replies: deque[Reply] = field(default_factory=deque)
    requests: list[dict[str, Any]] = field(default_factory=list)
    lock: threading.Lock = field(default_factory=threading.Lock)
    concurrent_now: int = 0
    concurrent_peak: int = 0
    _httpd: ThreadingHTTPServer | None = None
    _thread: threading.Thread | None = None

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}/v1"

    def script(self, *replies: Reply) -> None:
        """Queue the answers to the next ``len(replies)`` requests."""
        with self.lock:
            self.replies.extend(replies)

    def next_reply(self) -> Reply:
        with self.lock:
            if self.replies:
                return self.replies.popleft()
        return Reply(content=DEFAULT_CONTENT)

    def record(self, entry: dict[str, Any]) -> None:
        with self.lock:
            self.requests.append(entry)

    def enter(self) -> None:
        with self.lock:
            self.concurrent_now += 1
            self.concurrent_peak = max(self.concurrent_peak, self.concurrent_now)

    def leave(self) -> None:
        with self.lock:
            self.concurrent_now -= 1

    @property
    def chat_requests(self) -> list[dict[str, Any]]:
        return [r for r in self.requests if r["path"].endswith("/chat/completions")]

    def shutdown(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
        if self._thread is not None:
            self._thread.join(5)


def _make_handler(state: ModelServer) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *_args: Any) -> None:  # keep test output clean
            return

        def _send(self, status: int, payload: str, content_type: str) -> None:
            encoded = payload.encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(encoded)))
            self.end_headers()
            self.wfile.write(encoded)

        def do_GET(self) -> None:  # noqa: N802 - stdlib naming
            state.record({"path": self.path, "method": "GET", "body": None})
            if self.path.endswith("/models"):
                payload = {
                    "object": "list",
                    "data": [{"id": name, "object": "model"} for name in state.model_ids],
                }
                self._send(200, json.dumps(payload), "application/json")
                return
            self._send(404, json.dumps({"error": "not found"}), "application/json")

        def do_POST(self) -> None:  # noqa: N802 - stdlib naming
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b""
            try:
                body = json.loads(raw) if raw else {}
            except ValueError:
                body = {"_unparseable": raw.decode("utf-8", "replace")}

            state.record(
                {
                    "path": self.path,
                    "method": "POST",
                    "body": body,
                    "headers": dict(self.headers),
                }
            )

            if not self.path.endswith("/chat/completions"):
                self._send(404, json.dumps({"error": "not found"}), "application/json")
                return

            reply = state.next_reply()
            state.enter()
            try:
                if reply.delay:
                    time.sleep(reply.delay)

                if reply.reject_json_mode and "response_format" in body:
                    self._send(
                        400,
                        json.dumps({"error": "response_format is not supported"}),
                        "application/json",
                    )
                    return

                if (
                    reply.reject_schema_mode
                    and (body.get("response_format") or {}).get("type") == "json_schema"
                ):
                    self._send(
                        400,
                        json.dumps({"error": "json_schema response_format is not supported"}),
                        "application/json",
                    )
                    return

                if reply.raw_body is not None:
                    self._send(reply.status, reply.raw_body, "text/plain")
                    return

                if reply.status >= 400:
                    self._send(
                        reply.status,
                        json.dumps({"error": f"status {reply.status}"}),
                        "application/json",
                    )
                    return

                content: Any = reply.content if reply.content is not None else DEFAULT_CONTENT
                if reply.content_as_parts:
                    content = [{"type": "text", "text": content}]

                choices = (
                    []
                    if reply.empty_choices
                    else [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": content},
                            "finish_reason": "stop",
                        }
                    ]
                )
                payload = {
                    "id": "chatcmpl-test",
                    "object": "chat.completion",
                    "model": reply.model or body.get("model") or "test-model",
                    "choices": choices,
                    "usage": {
                        "prompt_tokens": 128,
                        "completion_tokens": 64,
                        "total_tokens": 192,
                    },
                }
                self._send(200, json.dumps(payload), "application/json")
            finally:
                state.leave()

    return Handler


def start_model_server(*, model_ids: list[str] | None = None) -> ModelServer:
    """Start the server on an ephemeral loopback port."""
    state = ModelServer(
        host="127.0.0.1", port=0, model_ids=model_ids or ["qwen2.5vl:3b", "llava:7b"]
    )
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(state))
    httpd.daemon_threads = True
    state.port = httpd.server_address[1]
    state._httpd = httpd

    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    state._thread = thread
    return state


def free_port() -> int:
    """A port with nothing listening on it, for unreachable-server tests."""
    import socket

    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]
