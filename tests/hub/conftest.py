import importlib
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest


@pytest.fixture(autouse=True)
def hub_env(tmp_path, monkeypatch):
    for var in ("XDG_CACHE_HOME", "XDG_DATA_HOME", "XDG_CONFIG_HOME"):
        monkeypatch.setenv(var, str(tmp_path / var.lower()))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    (tmp_path / "home").mkdir()
    monkeypatch.setenv("AI_MEDIA_HUB_SELFTEST", "1")
    import ai_media.hub.adapters as adapters

    importlib.reload(adapters)  # registers the mock adapter for this process
    yield
    from ai_media.hub import jobs

    for st in jobs.list_jobs(status="active"):
        jobs.cancel(st["job_id"], wait=5)


class FakeLLM(BaseHTTPRequestHandler):
    """Speaks just enough of the Ollama and llama.cpp protocols; records what it was sent."""

    seen: list = []

    def log_message(self, *a):
        pass

    def _json(self, obj, code=200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/api/tags":
            self._json(
                {
                    "models": [
                        {
                            "name": "qwen3.8:27b",
                            "size": 17 * 1024**3,
                            "digest": "abc123def4567890",
                            "details": {
                                "quantization_level": "Q4_K_M",
                                "parameter_size": "27.8B",
                                "family": "qwen",
                            },
                        },
                        {
                            "name": "huihui-qwen3.8-27b-abliterated:latest",
                            "size": 17 * 1024**3,
                            "details": {},
                        },
                    ]
                }
            )
        elif self.path == "/v1/models":
            self._json(
                {
                    "data": [
                        {"id": "local-gguf", "meta": {"n_ctx_train": 131072, "size": 5 * 1024**3}}
                    ]
                }
            )
        elif self.path == "/props":
            self._json(
                {
                    "default_generation_settings": {"n_ctx": 16384},
                    "model_path": "/models/local.gguf",
                }
            )
        else:
            self._json({"error": "nope"}, 404)

    def do_POST(self):
        req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        FakeLLM.seen.append((self.path, req))
        self.send_response(200)
        self.send_header(
            "Content-Type",
            "application/x-ndjson" if self.path == "/api/chat" else "text/event-stream",
        )
        self.end_headers()

        def send(obj, sse=False):
            self.wfile.write(
                (("data: " if sse else "") + json.dumps(obj) + ("\n\n" if sse else "\n")).encode()
            )
            self.wfile.flush()

        if self.path == "/api/chat":
            if req.get("tools"):
                send(
                    {
                        "message": {
                            "content": "",
                            "tool_calls": [
                                {
                                    "function": {
                                        "name": "get_weather",
                                        "arguments": {"city": "Lisbon", "unit": "c"},
                                    }
                                }
                            ],
                        }
                    }
                )
            elif req.get("format"):
                send({"message": {"content": '{"name": "Ada", "age": 36, "languages": ["en"]}'}})
            else:
                for piece in ("Hel", "lo ", "wörld 🌌"):
                    send({"message": {"content": piece}})
            send(
                {
                    "done": True,
                    "done_reason": "stop",
                    "prompt_eval_count": 12,
                    "prompt_eval_duration": 60_000_000,
                    "eval_count": 30,
                    "eval_duration": 1_000_000_000,
                    "load_duration": 5_000_000,
                }
            )
        else:
            if req.get("tools"):
                send(
                    {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [
                                        {
                                            "index": 0,
                                            "function": {
                                                "name": "get_weather",
                                                "arguments": '{"city": "Lis',
                                            },
                                        }
                                    ]
                                }
                            }
                        ]
                    },
                    True,
                )
                send(
                    {
                        "choices": [
                            {
                                "delta": {
                                    "tool_calls": [{"index": 0, "function": {"arguments": 'bon"}'}}]
                                },
                                "finish_reason": "tool_calls",
                            }
                        ]
                    },
                    True,
                )
            else:
                for piece in ("stream", "ed"):
                    send({"choices": [{"delta": {"content": piece}}]}, True)
                send({"choices": [{"delta": {}, "finish_reason": "stop"}]}, True)
            send(
                {
                    "choices": [],
                    "usage": {"prompt_tokens": 9, "completion_tokens": 2},
                    "timings": {"prompt_per_second": 900.0, "predicted_per_second": 55.5},
                },
                True,
            )
            self.wfile.write(b"data: [DONE]\n\n")


@pytest.fixture
def fake_llm(tmp_path, monkeypatch):
    FakeLLM.seen = []
    server = ThreadingHTTPServer(("127.0.0.1", 0), FakeLLM)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{server.server_port}"
    cfg_dir = tmp_path / "xdg_config_home" / "ai-media"
    cfg_dir.mkdir(parents=True, exist_ok=True)
    (cfg_dir / "hub.toml").write_text(f'[llm_endpoints]\nollama = "{url}"\nllamacpp = "{url}"\n')
    yield FakeLLM
    server.shutdown()
