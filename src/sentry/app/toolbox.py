"""How the graph and the UI call the tools.

    McpToolbox       a persistent stdio session with one MCP server (one role), behind a synchronous call()
    LocalToolbox     the same tool functions called in-process (all seven, or a subset)
    FallbackToolbox  MCP first; if the server cannot start, stops answering or dies, the same call is served in-process.
                     Every result records its transport ("mcp", "local" or "local-fallback") and the reason for a fallback,
                     so a run can report what share of its tool calls the MCP server really served.

A tool-level error (a refused or invalid call) is an ordinary failed result with the transport that produced it; only a broken
channel triggers the fallback. confirm_correction and delete_correction exist only in LocalToolbox: the MCP server never has them.
"""
from __future__ import annotations

import asyncio
import concurrent.futures
import json
import os
import sys
import threading
import time
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

from .tools import ALL_TOOLS, ROLE_TOOLS, ToolConfig, ToolContext, ToolError, call_tool


class McpTransportError(RuntimeError):
    """The MCP channel itself failed (not started, timed out, closed). Not a tool-level error."""


@dataclass
class ToolResult:
    ok: bool
    data: dict[str, Any] | None = None
    error: str | None = None
    transport: str = "local"
    latency_s: float = 0.0
    fallback_reason: str | None = None


@dataclass
class ServerSpec:
    """Everything the MCP server needs, and the matching in-process config."""

    role: str
    events: Path
    memory: Path
    space: str
    now: str | None = None  # ISO time; None = the wall clock
    live: Path | None = None
    outbox: Path | None = None
    embedder: str = "auto"

    def args(self) -> list[str]:
        out = ["--role", self.role, "--events", str(self.events), "--memory", str(self.memory), "--space", self.space, "--embedder", self.embedder]
        for flag, value in (("--now", self.now), ("--live", self.live), ("--outbox", self.outbox)):
            if value:
                out += [flag, str(value)]
        return out

    def config(self) -> ToolConfig:
        return ToolConfig(events_path=Path(self.events), memory_path=Path(self.memory), space_id=self.space,
                          now=datetime.fromisoformat(self.now) if self.now else None, live_path=self.live, outbox_path=self.outbox,
                          embedder=self.embedder)


class LocalToolbox:
    transport = "local"

    def __init__(self, ctx: ToolContext, names: Sequence[str] = ALL_TOOLS) -> None:
        self.ctx = ctx
        self.names = tuple(names)

    def call(self, name: str, args: dict[str, Any] | None = None, *, transport: str | None = None, fallback_reason: str | None = None) -> ToolResult:
        t0 = time.perf_counter()
        used = transport or self.transport
        if name not in self.names:
            return ToolResult(False, error=f"tool {name!r} is not available here", transport=used, fallback_reason=fallback_reason)
        try:
            data = call_tool(self.ctx, name, args)
        except ToolError as exc:
            return ToolResult(False, error=str(exc), transport=used, latency_s=time.perf_counter() - t0, fallback_reason=fallback_reason)
        return ToolResult(True, data=data, transport=used, latency_s=time.perf_counter() - t0, fallback_reason=fallback_reason)

    def close(self) -> None:
        pass


def _parse_result(result: Any) -> tuple[bool, dict[str, Any] | None, str | None]:
    text = "".join(getattr(c, "text", "") for c in result.content if getattr(c, "type", "") == "text")
    if result.isError:
        return False, None, text.strip() or "the tool failed"
    structured = getattr(result, "structuredContent", None)
    if structured is not None:
        data = structured["result"] if set(structured) == {"result"} and isinstance(structured["result"], dict) else structured
        return True, data, None
    try:
        return True, json.loads(text), None
    except json.JSONDecodeError:
        return False, None, f"the server returned something that is not JSON: {text[:120]}"


class McpToolbox:
    """A persistent stdio session with one server process. call() is synchronous and safe to use from several threads."""

    transport = "mcp"

    def __init__(self, spec: ServerSpec, *, command: Sequence[str] | None = None, startup_timeout: float = 120.0, call_timeout: float = 60.0,
                 errlog_path: Path | None = None) -> None:
        self.spec = spec
        self.command = list(command) if command else [sys.executable, "-m", "sentry.app.mcp_server", *spec.args()]
        self.startup_timeout = startup_timeout
        self.call_timeout = call_timeout
        self.errlog_path = errlog_path
        self.tool_names: tuple[str, ...] = ()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._session: Any = None
        self._stop: asyncio.Event | None = None
        self._ready = threading.Event()
        self._error: BaseException | None = None
        self._dead: str | None = None

    # -- lifecycle ---------------------------------------------------------------------------------------
    def start(self) -> "McpToolbox":
        self._thread = threading.Thread(target=self._thread_main, name=f"mcp-{self.spec.role}", daemon=True)
        self._thread.start()
        if not self._ready.wait(self.startup_timeout + 10):
            self._dead = f"no answer from the MCP server within {self.startup_timeout:.0f}s"
            self.close()
            raise McpTransportError(self._dead)
        if self._session is None:
            reason = f"{type(self._error).__name__}: {self._error}" if self._error else "the MCP server exited before it answered"
            self._dead = reason
            self.close()
            raise McpTransportError(reason)
        return self

    def _thread_main(self) -> None:
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        try:
            self._loop.run_until_complete(self._run())
        finally:
            self._loop.close()

    def _env(self) -> dict[str, str]:
        env = {k: v for k, v in os.environ.items() if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN")}
        env.update({"PYTHONIOENCODING": "utf-8", "HF_HUB_DISABLE_PROGRESS_BARS": "1"})
        return env

    async def _run(self) -> None:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        self._stop = asyncio.Event()
        errlog = open(self.errlog_path or os.devnull, "a", encoding="utf-8")
        try:
            params = StdioServerParameters(command=self.command[0], args=self.command[1:], env=self._env())
            async with stdio_client(params, errlog=errlog) as (read, write):
                async with ClientSession(read, write) as session:
                    await asyncio.wait_for(session.initialize(), self.startup_timeout)
                    listed = await asyncio.wait_for(session.list_tools(), self.startup_timeout)
                    self.tool_names = tuple(t.name for t in listed.tools)
                    self._session = session
                    self._ready.set()
                    await self._stop.wait()
        except BaseException as exc:  # noqa: BLE001 - the thread must report, not die silently
            self._error = exc
        finally:
            self._session = None
            self._ready.set()
            errlog.close()

    @property
    def alive(self) -> bool:
        return self._session is not None and self._dead is None and bool(self._thread and self._thread.is_alive())

    @property
    def down_reason(self) -> str | None:
        if self._dead:
            return self._dead
        if self._error:
            return f"{type(self._error).__name__}: {self._error}"
        return None if self.alive else "the MCP server is not running"

    def close(self) -> None:
        loop, stop = self._loop, self._stop
        if loop is not None and stop is not None and not loop.is_closed():
            try:
                loop.call_soon_threadsafe(stop.set)
            except RuntimeError:
                pass
        if self._thread is not None:
            self._thread.join(timeout=15)

    # -- calls -------------------------------------------------------------------------------------------
    async def _call(self, name: str, args: dict[str, Any]) -> Any:
        session = self._session
        if session is None:
            raise McpTransportError("the MCP session is closed")
        return await asyncio.wait_for(session.call_tool(name, args), self.call_timeout)

    def call(self, name: str, args: dict[str, Any] | None = None) -> ToolResult:
        """A tool-level error comes back as ok=False; a broken channel raises McpTransportError."""
        if not self.alive:
            raise McpTransportError(self.down_reason or "the MCP server is not running")
        if name not in self.tool_names:
            return ToolResult(False, error=f"tool {name!r} is not offered by the {self.spec.role} MCP server", transport="mcp")
        t0 = time.perf_counter()
        future = asyncio.run_coroutine_threadsafe(self._call(name, dict(args or {})), self._loop)  # type: ignore[arg-type]
        try:
            raw = future.result(self.call_timeout + 5)
        except (concurrent.futures.TimeoutError, Exception) as exc:  # noqa: BLE001 - any failure of the channel
            self._dead = f"{type(exc).__name__}: {exc}"
            raise McpTransportError(self._dead) from exc
        ok, data, error = _parse_result(raw)
        return ToolResult(ok, data, error, "mcp", time.perf_counter() - t0)


class FallbackToolbox:
    """MCP first, in-process when the channel fails. `counts` is the number of results per transport."""

    def __init__(self, role: str, mcp: McpToolbox | None, local: LocalToolbox, start_error: str | None = None) -> None:
        self.role = role
        self.mcp = mcp
        self.local = local
        self.names = ROLE_TOOLS[role]
        self.start_error = start_error
        self.counts: Counter[str] = Counter()
        self._lock = threading.Lock()

    @classmethod
    def start(cls, spec: ServerSpec, *, command: Sequence[str] | None = None, startup_timeout: float = 120.0, call_timeout: float = 60.0,
              errlog_path: Path | None = None) -> "FallbackToolbox":
        local = LocalToolbox(ToolContext(spec.config()), names=ROLE_TOOLS[spec.role])
        toolbox = McpToolbox(spec, command=command, startup_timeout=startup_timeout, call_timeout=call_timeout, errlog_path=errlog_path)
        try:
            return cls(spec.role, toolbox.start(), local)
        except McpTransportError as exc:
            return cls(spec.role, None, local, start_error=str(exc))

    def call(self, name: str, args: dict[str, Any] | None = None) -> ToolResult:
        if name not in self.names:  # the role decides, here and again in the server
            result = ToolResult(False, error=f"tool {name!r} is not available to the {self.role} role", transport="blocked")
            self._count(result)
            return result
        reason = self.start_error
        if self.mcp is not None and self.mcp.alive:
            try:
                result = self.mcp.call(name, args)
                self._count(result)
                return result
            except McpTransportError as exc:
                reason = str(exc)
        elif self.mcp is not None:
            reason = self.mcp.down_reason
        result = self.local.call(name, args, transport="local-fallback", fallback_reason=reason or "the MCP server is not running")
        self._count(result)
        return result

    def _count(self, result: ToolResult) -> None:
        with self._lock:
            self.counts[result.transport] += 1

    def close(self) -> None:
        if self.mcp is not None:
            self.mcp.close()
