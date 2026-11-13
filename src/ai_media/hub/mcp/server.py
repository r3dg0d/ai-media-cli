"""ai-media-mcp: MCP server for every hub capability (stdio by default, Streamable HTTP optional).

A sibling of ``prompt2music-mcp`` rather than a replacement: that server keeps
its name, tools and behaviour for existing client registrations. This one
reuses its transport, authentication and error plumbing, and with
``--include-music`` also registers the complete prompt2music toolset so a
client needs only one server.

stdout carries only protocol messages in stdio mode. Tool calls are appended to
``~/.cache/ai-media/hub/audit.jsonl`` with prompts and message bodies replaced
by their lengths.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from typing import Any

from ai_media import __version__
from ai_media.hub.config import HubConfig, load_hub_config
from ai_media.hub.errors import HubError
from ai_media.hub.mcp.tools import State, make_tools, wrap
from ai_media.music.mcp.server import (
    BearerAuth,
    _http_app,
    _is_loopback,
    _server_class,
    _tool_error_class,
)

INSTRUCTIONS = """\
ai-media runs open-weight media and language models on this machine.
Workflow: media_models_list (see `runnable` and `missing`) -> media_text_to_image / media_image_to_image /
media_generate_3d / media_edit_video / media_generate_music (each returns a job_id) -> media_job_status until
completed -> media_job_result for local file paths. llm_models_list -> llm_chat for local LLMs.
Everything is local unless a model's `local` field is false; those require allow_hosted=true.
Input files must be inside the allowed input directories (media_system_info). Nothing here installs models.
"""
TOKEN_ENV = "AI_MEDIA_MCP_TOKEN"


def build_server(cfg: HubConfig, *, include_music: bool = False) -> Any:
    from mcp.types import ToolAnnotations

    cls = _server_class()
    try:
        server = cls(name="ai-media", instructions=INSTRUCTIONS, version=__version__)
    except TypeError:  # SDK v1 FastMCP has no version argument
        server = cls(name="ai-media", instructions=INSTRUCTIONS)
    tool_error = _tool_error_class()
    for tool in make_tools(State(cfg)):
        annotations = ToolAnnotations.model_validate(
            {
                "readOnlyHint": tool.read_only,
                "destructiveHint": tool.destructive,
                "openWorldHint": False,
            }
        )
        server.add_tool(
            wrap(tool, raise_as=tool_error),
            name=tool.name,
            description=tool.description,
            annotations=annotations,
            structured_output=True,
        )
    if include_music:
        from ai_media.music.config import load_music_config
        from ai_media.music.mcp import tools as music_tools

        mstate = music_tools.State(load_music_config(create=True))
        for tool in music_tools.make_tools(mstate):
            if tool.name in ("music_model_download", "music_model_remove"):
                continue  # this server never installs or removes models
            annotations = ToolAnnotations.model_validate(
                {
                    "readOnlyHint": tool.read_only,
                    "destructiveHint": tool.destructive,
                    "openWorldHint": False,
                }
            )
            server.add_tool(
                music_tools.wrap(mstate, tool, raise_as=tool_error),
                name=tool.name,
                description=tool.description,
                annotations=annotations,
                structured_output=True,
            )

    @server.resource(
        "media://job/{job_id}",
        name="job",
        mime_type="application/json",
        description="Status of an ai-media hub job",
    )
    def job_resource(job_id: str) -> str:
        from ai_media.hub import jobs as J

        return json.dumps(J.brief(J.read_state(job_id)), default=str)

    return server


def client_config(client: str = "generic", *, include_music: bool = False) -> str:
    args = ["--include-music"] if include_music else []
    entry = {"command": "ai-media-mcp", "args": args}
    if client == "claude":
        cmd = " ".join(["ai-media-mcp", *args])
        return (
            f"claude mcp add ai-media -- {cmd}\n"
            f"# project-scoped (.mcp.json): claude mcp add --scope project ai-media -- {cmd}"
        )
    if client == "opencode":
        return json.dumps(
            {
                "$schema": "https://opencode.ai/config.json",
                "mcp": {
                    "ai-media": {
                        "type": "local",
                        "command": ["ai-media-mcp", *args],
                        "enabled": True,
                    }
                },
            },
            indent=2,
        )
    if client == "vscode":
        return json.dumps({"servers": {"ai-media": {"type": "stdio", **entry}}}, indent=2)
    return json.dumps({"mcpServers": {"ai-media": entry}}, indent=2)


def serve(
    cfg: HubConfig,
    *,
    transport: str = "stdio",
    host: str = "127.0.0.1",
    port: int = 8766,
    include_music: bool = False,
) -> int:
    logging.basicConfig(
        stream=sys.stderr, level=logging.WARNING, format="[ai-media-mcp] %(levelname)s %(message)s"
    )
    server = build_server(cfg, include_music=include_music)
    if transport == "stdio":
        server.run("stdio")
        return 0
    token = os.environ.get(TOKEN_ENV, "")
    if not _is_loopback(host) and not token:
        raise HubError(
            f"refusing to listen on non-loopback address {host} without authentication",
            hint=f"export {TOKEN_ENV}=<long random token>",
        )
    app = _http_app(server, host, port)
    if token:
        app = BearerAuth(app, token)
    import uvicorn

    print(
        f"ai-media-mcp listening on http://{host}:{port}/mcp"
        + (" (bearer token required)" if token else " (loopback only)"),
        file=sys.stderr,
    )
    uvicorn.run(app, host=host, port=port, log_level="warning")
    return 0


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="ai-media-mcp",
        description="ai-media MCP server (stdio by default; HTTP binds to localhost)",
    )
    parser.add_argument("--version", action="version", version=f"ai-media-mcp {__version__}")
    parser.add_argument("--transport", choices=["stdio", "http"], default="stdio")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    parser.add_argument(
        "--include-music",
        action="store_true",
        help="also register the prompt2music tools (except download/remove)",
    )
    parser.add_argument(
        "--print-config",
        choices=["generic", "claude", "opencode", "cursor", "vscode"],
        help="print client configuration and exit",
    )
    args = parser.parse_args(argv)
    if args.print_config:
        print(client_config(args.print_config, include_music=args.include_music))
        sys.exit(0)
    try:
        sys.exit(
            serve(
                load_hub_config(),
                transport=args.transport,
                host=args.host,
                port=args.port,
                include_music=args.include_music,
            )
        )
    except (HubError, ValueError) as exc:
        print(
            f"ai-media-mcp: {exc}" + (f"\nhint: {exc.hint}" if getattr(exc, "hint", None) else ""),
            file=sys.stderr,
        )
        sys.exit(2)
    except KeyboardInterrupt:
        sys.exit(130)


if __name__ == "__main__":
    main()
