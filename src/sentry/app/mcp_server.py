"""The Sentry tools as an MCP server (official `mcp` package, FastMCP, stdio).

    python -m sentry.app.mcp_server --role agent --events data/events_long.jsonl --memory runs/a4/memory.json --space workshop --now 2026-10-20T08:30

The server registers only the tools of its role: `agent` gets search_events, get_event, list_corrections and propose_correction;
`alert` adds notify_owner. confirm_correction and delete_correction are never registered, so no MCP client can reach them: the
human-confirm node and the UI call them in-process. Anything a library prints goes to stderr; stdout belongs to the protocol.
"""
from __future__ import annotations

import argparse
import contextlib
import inspect
import os
import sys
import typing
from datetime import datetime
from pathlib import Path
from typing import Any

from mcp.server.fastmcp import FastMCP

from .tools import ROLE_TOOLS, TOOL_DOCS, TOOLS, ToolConfig, ToolContext


def _wrapper(ctx: ToolContext, name: str):
    """A function with the tool's own typed signature minus `ctx`, which is what FastMCP turns into the tool's JSON schema."""
    fn = TOOLS[name]
    hints = typing.get_type_hints(fn)
    sig = inspect.signature(fn)
    params = [p.replace(annotation=hints.get(p.name, Any)) for p in sig.parameters.values() if p.name != "ctx"]

    def tool(**kwargs: Any) -> dict[str, Any]:
        return fn(ctx, **kwargs)

    tool.__name__ = name
    tool.__doc__ = TOOL_DOCS.get(name) or fn.__doc__
    tool.__signature__ = sig.replace(parameters=params, return_annotation=dict[str, Any])  # type: ignore[attr-defined]
    tool.__annotations__ = {**{p.name: p.annotation for p in params}, "return": dict[str, Any]}
    return tool


def build_server(ctx: ToolContext, role: str) -> FastMCP:
    if role not in ROLE_TOOLS:
        raise ValueError(f"unknown role {role!r}; choose from {', '.join(ROLE_TOOLS)}")
    server = FastMCP(f"sentry-{role}")
    for name in ROLE_TOOLS[role]:
        server.add_tool(_wrapper(ctx, name), name=name, description=TOOL_DOCS.get(name) or TOOLS[name].__doc__)
    return server


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Sentry tools over MCP (stdio).")
    p.add_argument("--role", choices=sorted(ROLE_TOOLS), default="agent")
    p.add_argument("--events", type=Path, required=True)
    p.add_argument("--memory", type=Path, required=True)
    p.add_argument("--space", required=True)
    p.add_argument("--now", help="the app clock as an ISO time (default: the wall clock)")
    p.add_argument("--live", type=Path, help="JSONL of live events added by the UI")
    p.add_argument("--outbox", type=Path, help="where notify_owner writes (alert role)")
    p.add_argument("--embedder", default="auto")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
    config = ToolConfig(events_path=args.events, memory_path=args.memory, space_id=args.space,
                        now=datetime.fromisoformat(args.now) if args.now else None, live_path=args.live, outbox_path=args.outbox,
                        embedder=args.embedder)
    ctx = ToolContext(config)
    with contextlib.redirect_stdout(sys.stderr):  # model loading must not write to the protocol channel
        store = ctx.store  # build the index now, so the first call is fast
    print(f"sentry mcp server ready: role={args.role} space={args.space} embedder={store.embedder_name}", file=sys.stderr, flush=True)
    build_server(ctx, args.role).run(transport="stdio")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
