"""Protocol harness: spawn ai-media-mcp over stdio with the official MCP client and call tools."""
import asyncio, json, os, sys
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

async def main():
    env = {**os.environ, "AI_MEDIA_HUB_SELFTEST": "1"}
    async with stdio_client(StdioServerParameters(command="ai-media-mcp", args=sys.argv[1:], env=env)) as (r, w):
        async with ClientSession(r, w) as s:
            init = await s.initialize()
            print("server:", init.server_info.name, init.server_info.version)
            tools = (await s.list_tools()).tools
            print("tools:", len(tools), [t.name for t in tools if not t.name.startswith("music_")])
            t = next(t for t in tools if t.name == "media_text_to_image")
            print("schema required:", t.input_schema.get("required"), "props:", sorted(t.input_schema["properties"]))
            async def call(name, **a):
                res = await s.call_tool(name, a)
                body = res.structured_content if res.structured_content is not None else res.content[0].text
                return res.is_error, body
            print("caps:", sorted((await call("media_capabilities"))[1]["capabilities"]))
            err, body = await call("media_models_list", capability="llm")
            print("llm models:", body["count"], "error" if err else "ok")
            print("bad capability ->", (await call("media_models_list", capability="smell"))[0])
            err, body = await call("media_text_to_image", prompt="x", model="qwen-image-2.1")
            print("not runnable ->", err, str(body)[:260])
            err, body = await call("media_image_to_image", prompt="x", image_path="/etc/passwd", model="selftest")
            print("path outside roots ->", err, str(body)[:200])
            err, body = await call("media_text_to_image", prompt="mock run", model="selftest", steps=6)
            print("submit ->", err, body)
            jid = body["job_id"]
            while True:
                st = (await call("media_job_status", job_id=jid))[1]
                if st["status"] in ("completed", "failed", "cancelled"): break
                await asyncio.sleep(0.2)
            print("final:", st["status"], st["progress"], "mock:", st["mock"])
            print("result:", json.dumps((await call("media_job_result", job_id=jid))[1])[:300])
            print("bad job id ->", (await call("media_job_status", job_id="../../etc"))[1][:120])
            err, body = await call("llm_chat", model="ollama:none", messages=[{"role": "user", "content": "hi"}])
            print("llm down ->", err, str(body)[:200])
asyncio.run(main())
