"""Client MCP integre (L3.3) : session stdio persistante + repli local controle."""
from __future__ import annotations

import asyncio
import atexit
import contextlib
import json
import os
import sys
import threading
from typing import Any

from . import maintenance
from .config import ROOT

TOOLS = {"get_equipment_history", "get_open_tickets", "create_ticket"}


def _parse_result(result: Any) -> dict:
    structured = getattr(result, "structuredContent", None)
    if isinstance(structured, dict):
        if "result" in structured and isinstance(structured["result"], dict) and len(structured) == 1:
            return structured["result"]
        return structured
    content = getattr(result, "content", None) or []
    for item in content:
        text = getattr(item, "text", None)
        if text:
            try:
                return json.loads(text)
            except json.JSONDecodeError:
                return {"ok": True, "text": text}
    return {"ok": False, "error": {"code": "empty_response", "message": "Reponse MCP vide."}}


class MCPClient:
    """Client synchrone sur un serveur MCP stdio (sous-processus Python)."""

    def __init__(self, allow_fallback: bool = True, timeout: float = 20.0):
        self.allow_fallback = allow_fallback
        self.timeout = timeout
        self._loop: asyncio.AbstractEventLoop | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.Lock()
        self._stack: contextlib.AsyncExitStack | None = None
        self._session = None
        self._connected = False
        self.last_transport = "unknown"

    # --- boucle et session ---
    def _ensure_loop(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, name="mcp-client-loop", daemon=True)
        self._thread.start()

    async def _connect(self) -> None:
        if self._session is not None:
            return
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        env = dict(os.environ)
        env["PYTHONPATH"] = str(ROOT) + os.pathsep + env.get("PYTHONPATH", "")
        env.setdefault("PYTHONIOENCODING", "utf-8")
        params = StdioServerParameters(
            command=sys.executable,
            args=["-m", "mcp_server.server"],
            cwd=str(ROOT),
            env=env,
        )
        self._stack = contextlib.AsyncExitStack()
        read, write = await self._stack.enter_async_context(stdio_client(params))
        self._session = await self._stack.enter_async_context(ClientSession(read, write))
        await self._session.initialize()
        self._connected = True

    async def _close(self) -> None:
        self._connected = False
        self._session = None
        if self._stack is not None:
            with contextlib.suppress(Exception):
                await self._stack.aclose()
            self._stack = None

    async def _call_async(self, name: str, arguments: dict) -> dict:
        await self._connect()
        result = await asyncio.wait_for(self._session.call_tool(name, arguments), timeout=self.timeout)
        return _parse_result(result)

    def _direct(self, name: str, arguments: dict) -> dict:
        arguments = dict(arguments)
        if name == "get_equipment_history":
            return maintenance.get_equipment_history(arguments["equipment_id"], arguments.get("actor_token", ""))
        if name == "get_open_tickets":
            return maintenance.get_open_tickets(arguments["equipment_id"], arguments.get("actor_token", ""))
        if name == "create_ticket":
            return maintenance.create_ticket(
                equipment_id=arguments["equipment_id"],
                title=arguments["title"],
                description=arguments["description"],
                approval_token=arguments["approval_token"],
                actor_token=arguments.get("actor_token", ""),
                idempotency_key=arguments.get("idempotency_key"),
            )
        return {"ok": False, "error": {"code": "unknown_tool", "message": f"Outil inconnu : {name}"}}

    def call_tool(self, name: str, arguments: dict) -> dict:
        if name not in TOOLS:
            return {"ok": False, "error": {"code": "tool_not_exposed", "message": f"Outil non expose : {name}"}}
        with self._lock:
            try:
                self._ensure_loop()
                future = asyncio.run_coroutine_threadsafe(self._call_async(name, arguments), self._loop)
                result = future.result(timeout=self.timeout + 5)
                self.last_transport = "stdio"
                return result
            except Exception as error:  # repli local documente
                if not self.allow_fallback:
                    return {
                        "ok": False,
                        "error": {"code": "mcp_unavailable", "message": f"Serveur MCP indisponible : {error}"},
                    }
                self.last_transport = "direct-fallback"
                result = self._direct(name, arguments)
                result.setdefault("transport_note", "repli local (serveur MCP indisponible)")
                return result

    def close(self) -> None:
        with self._lock:
            if self._loop is not None and self._thread is not None and self._thread.is_alive():
                with contextlib.suppress(Exception):
                    asyncio.run_coroutine_threadsafe(self._close(), self._loop).result(timeout=5)
                self._loop.call_soon_threadsafe(self._loop.stop)
            self._thread = None
            self._loop = None


_default_client: MCPClient | None = None
_default_lock = threading.Lock()


def get_mcp_client() -> MCPClient:
    global _default_client
    with _default_lock:
        if _default_client is None:
            allow_fallback = os.getenv("MAINTIDOC_MCP_FALLBACK", "1") != "0"
            _default_client = MCPClient(allow_fallback=allow_fallback)
            atexit.register(_default_client.close)
        return _default_client
