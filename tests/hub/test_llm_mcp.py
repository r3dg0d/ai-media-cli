"""Local LLM streaming and the MCP server: discovery, typed schemas, validation errors, a full job."""

import json

import pytest

from ai_media.hub import llm as L
from ai_media.hub.config import load_hub_config
from ai_media.hub.errors import InvalidRequest, NotRunnable, SecurityError


def test_discovery_lists_both_servers(fake_llm):
    d = L.discover()
    assert d["servers"]["ollama"]["up"] and d["servers"]["llamacpp"]["up"]
    refs = {m["ref"]: m for m in d["models"]}
    assert (
        refs["ollama:qwen3.8:27b"]["quantization"] == "Q4_K_M"
        and refs["llamacpp:local-gguf"]["context"] == 16384
    )


def test_ollama_stream_tokens_stats_and_real_context_and_offload_options(fake_llm):
    events = list(
        L.chat_stream(
            "ollama:qwen3.8:27b",
            [{"role": "user", "content": "hi"}],
            {"context": 8192, "gpu_layers": 20, "temperature": 0.2, "max_tokens": 64},
        )
    )
    assert [e["text"] for e in events if e["type"] == "token"] == ["Hel", "lo ", "wörld 🌌"]
    done = events[-1]
    assert done["type"] == "done" and done["text"] == "Hello wörld 🌌"
    s = done["stats"]
    assert (
        s["gen_tokens"] == 30
        and s["gen_tps"] == 30.0
        and s["prompt_tps"] == 200.0
        and s["ttft_s"] is not None
    )
    assert s["context"] == 8192 and s["gpu_layers"] == 20
    path, req = fake_llm.seen[-1]
    assert path == "/api/chat" and req["options"] == {
        "temperature": 0.2,
        "num_predict": 64,
        "num_ctx": 8192,
        "num_gpu": 20,
    }


def test_llamacpp_stream_tool_call_assembly_and_server_context(fake_llm):
    r = L.chat("llamacpp:local-gguf", [{"role": "user", "content": "hi"}], {"max_tokens": 8})
    assert (
        r["text"] == "streamed" and r["stats"]["gen_tps"] == 55.5 and r["stats"]["context"] == 16384
    )
    r = L.chat(
        "llamacpp:local-gguf", [{"role": "user", "content": "weather?"}], tools=[L.WEATHER_TOOL]
    )
    assert r["tool_calls"] == [{"name": "get_weather", "arguments": {"city": "Lisbon"}}]
    schema_req = None
    L.chat("llamacpp:local-gguf", [{"role": "user", "content": "json"}], schema=L.PERSON_SCHEMA)
    schema_req = fake_llm.seen[-1][1]
    assert schema_req["response_format"]["json_schema"]["schema"] == L.PERSON_SCHEMA


def test_benchmark_records_speed_structured_output_and_tool_calling(fake_llm):
    from ai_media.hub import bench

    r = L.benchmark("ollama:qwen3.8:27b")
    assert r["structured_output"]["pass"] and r["tool_calling"]["pass"] and r["gen_tps"] == 30.0
    assert r["fixture"] == "llm-v1" and r["settings"]["temperature"] == 0.0
    assert bench.rank({"models": []}, "llm", "throughput")[0]["model"] == "ollama:qwen3.8:27b"


@pytest.mark.parametrize(
    "messages,options,exc",
    [
        ([], None, InvalidRequest),
        ([{"role": "boss", "content": "x"}], None, InvalidRequest),
        ([{"role": "user", "content": 5}], None, InvalidRequest),
        ([{"role": "user", "content": "x"}], {"temperature": 9}, InvalidRequest),
        ([{"role": "user", "content": "x"}], {"top_k": 5}, InvalidRequest),
    ],
)
def test_chat_input_validation(fake_llm, messages, options, exc):
    with pytest.raises(exc):
        list(L.chat_stream("ollama:qwen3.8:27b", messages, options))


def test_remote_endpoints_are_refused_and_a_down_server_says_how_to_start_it():
    cfg = load_hub_config()
    cfg.data["llm_endpoints"]["ollama"] = "http://example.com:11434"
    with pytest.raises(SecurityError, match="not on this machine"):
        L.endpoint(cfg, "ollama")
    cfg.data["llm_endpoints"]["ollama"] = "http://127.0.0.1:9"
    with pytest.raises(NotRunnable) as err:
        L.chat("ollama:x", [{"role": "user", "content": "x"}], cfg=cfg)
    assert "ollama serve" in err.value.hint
    with pytest.raises(InvalidRequest):
        L.split_ref("openai:gpt")


def test_chat_cli_stream_json(fake_llm, capsys, monkeypatch):
    import io

    from ai_media.hub.cli import run

    monkeypatch.setattr(
        "sys.stdin",
        io.StringIO(
            json.dumps(
                {"messages": [{"role": "user", "content": "hi"}], "options": {"max_tokens": 32}}
            )
        ),
    )
    assert run(["chat", "ollama:qwen3.8:27b", "--stdin-json", "--stream-json"]) == 0
    lines = [json.loads(x) for x in capsys.readouterr().out.splitlines()]
    assert lines[0] == {"type": "token", "text": "Hel"} and lines[-1]["type"] == "done"


# ----------------------------------------------------------------- MCP
mcp = pytest.importorskip("mcp")


def _session(fn, *server_args):
    """One real stdio session with the server as a subprocess, like an MCP client would run it."""
    import os
    import sys

    import anyio
    from mcp.client.session import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client

    async def go():
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "ai_media.hub.mcp.server", *server_args],
            env=dict(os.environ),
        )
        with open(os.devnull, "w") as devnull:
            async with stdio_client(params, errlog=devnull) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    return await fn(session)

    return anyio.run(go)


def _payload(res):
    structured = getattr(res, "structured_content", None) or getattr(res, "structuredContent", None)
    return structured if structured is not None else res.content[0].text


def _is_error(res):
    return bool(getattr(res, "is_error", None) or getattr(res, "isError", None))


def _schema(tool):
    return getattr(tool, "input_schema", None) or tool.inputSchema


def test_mcp_lists_typed_tools_without_any_install_tool():
    async def go(s):
        return (await s.list_tools()).tools

    tools = {t.name: t for t in _session(go, "--include-music")}
    for name in (
        "media_capabilities",
        "media_models_list",
        "media_model_info",
        "media_benchmarks",
        "media_text_to_image",
        "media_image_to_image",
        "media_generate_3d",
        "media_edit_video",
        "media_generate_music",
        "llm_chat",
        "llm_models_list",
        "media_job_status",
        "media_job_cancel",
        "media_job_result",
        "media_jobs_list",
    ):
        assert name in tools, name
    assert (
        "music_generate" in tools and "music_job_status" in tools
    )  # the existing music server's tools, reused
    assert not [n for n in tools if "download" in n or "install" in n or "remove" in n]
    schema = _schema(tools["media_edit_video"])
    assert set(schema["required"]) == {"image_path", "driving_video_path"}
    assert schema["properties"]["replace"]["type"] == "boolean"
    cap = _schema(tools["media_models_list"])["properties"]["capability"]
    assert "video-edit" in json.dumps(cap)


def test_mcp_validation_errors_are_structured(tmp_path):
    cases = [
        (
            "media_text_to_image",
            {"prompt": "x", "model": "trellis.2-4b"},
            "invalid_request",
        ),  # wrong capability
        ("media_text_to_image", {"prompt": "x", "model": "nope"}, "not_found"),
        (
            "media_text_to_image",
            {"prompt": "x", "model": "selftest", "steps": 100000},
            "invalid_request",
        ),
        (
            "media_text_to_image",
            {"prompt": "x", "model": "selftest", "output_path": "/etc/x.png"},
            "security",
        ),
        (
            "media_image_to_image",
            {"prompt": "x", "image_path": "/etc/passwd", "model": "qwen-image-2.1-edit"},
            "security",
        ),
        ("media_job_status", {"job_id": "../../etc/passwd"}, "invalid_request"),
        ("media_job_result", {"job_id": "0123456789ab"}, "not_found"),
        (
            "llm_chat",
            {
                "model": "ollama:x",
                "messages": [{"role": "user", "content": "x"}],
                "max_tokens": 999999,
            },
            "invalid_request",
        ),
        ("media_generate_music", {"prompt": "x", "model": "qwen-image-2.1"}, "invalid_request"),
    ]

    async def go(s):
        for name, args, code in cases:
            res = await s.call_tool(name, args)
            assert _is_error(res), name
            assert f'"code": "{code}"' in res.content[0].text, (name, res.content[0].text)
        res = await s.call_tool("media_models_list", {"capability": "smell"})
        assert _is_error(res)  # rejected by the typed schema before any code runs

    _session(go)


def test_mcp_submit_poll_result_and_cancel():
    import anyio

    async def go(s):
        async def call(name, **args):
            return _payload(await s.call_tool(name, args))

        sub = await call("media_text_to_image", prompt="mock", model="selftest", steps=3)
        assert sub["status"] == "queued" and sub["local"] is True
        for _ in range(200):
            st = await call("media_job_status", job_id=sub["job_id"])
            if st["status"] in ("completed", "failed", "cancelled"):
                break
            await anyio.sleep(0.05)
        assert st["status"] == "completed" and st["mock"] is True
        out = await call("media_job_result", job_id=sub["job_id"])
        assert out["artifacts"][0]["uri"].startswith("file://") and "prompt" not in json.dumps(out)
        slow = await call("media_text_to_image", prompt="mock", model="selftest", steps=150)
        assert (await call("media_job_cancel", job_id=slow["job_id"]))["status"] == "cancelled"
        listed = await call("media_jobs_list", limit=5)
        assert {j["job_id"] for j in listed["jobs"]} >= {sub["job_id"], slow["job_id"]}
        res = await s.read_resource(f"media://job/{sub['job_id']}")
        assert '"completed"' in res.contents[0].text

    _session(go)


def test_mcp_llm_chat_and_model_listing(fake_llm):
    async def go(s):
        async def call(name, **args):
            return _payload(await s.call_tool(name, args))

        out = await call(
            "llm_chat", model="ollama:qwen3.8:27b", messages=[{"role": "user", "content": "hi"}]
        )
        assert (
            out["text"] == "Hello wörld 🌌"
            and out["local"] is True
            and out["stats"]["gen_tokens"] == 30
        )
        rows = await call("media_models_list", capability="llm", installed_only=True)
        assert [m["id"] for m in rows["models"]] == ["qwen3.8-27b"]
        info = await call("media_model_info", model="huihui-qwen3.5-27b-abliterated")
        assert info["release"]["base_model"] == "Qwen/Qwen3.5-27B" and len(info["benchmarks"]) == 2

    _session(go)
