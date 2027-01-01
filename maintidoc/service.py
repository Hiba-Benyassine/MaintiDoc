"""Couche de service partagee par l'interface Streamlit, l'API FastAPI et le bot."""
from __future__ import annotations

import tempfile
from pathlib import Path

from . import reranker, ticket_flow
from .config import (
    LLM_MODEL,
    MAX_PROCESSING_SECONDS,
    SAFETY_NOTICE,
    VLM_MODEL,
    SESSIONS_DIR,
)
from .graph import Command, get_graph, new_thread_id
from .identities import resolve_token
from .mcp_client import get_mcp_client, get_mcp_client as _mcp
from .schemas import AnswerResponse


def _blocked(message: str) -> dict:
    return AnswerResponse(
        status="blocked",
        answer=message,
        uncertainties=["Authentification requise."],
        metadata={"safety_notice": SAFETY_NOTICE},
    ).model_dump()


def _extract_interrupt(result: dict) -> dict | None:
    interrupts = result.get("__interrupt__")
    if not interrupts:
        return None
    first = interrupts[0]
    value = getattr(first, "value", first)
    if isinstance(value, dict):
        return value
    return {"type": "ticket_approval", "raw": str(value)}


class MaintiDocService:
    def __init__(self):
        self.graph = get_graph()

    # --- workflow de question / photo / ticket ---
    def ask(
        self,
        actor_token: str,
        question: str,
        equipment_id: str | None = None,
        image_bytes: bytes | None = None,
        image_path: str | None = None,
        reranker_mode: str = "adapted",
        wants_ticket: bool = False,
        consult_history: bool = False,
        consult_tickets: bool = False,
        visual_override: dict | None = None,
        famille: str | None = None,
        thread_id: str | None = None,
    ) -> dict:
        user = resolve_token(actor_token)
        if user is None:
            return {"thread_id": thread_id, "interrupted": False, "final": _blocked("Authentification requise : identite invalide ou jeton absent.")}
        temp_file: Path | None = None
        if image_bytes is not None and not image_path:
            SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
            tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".img", dir=SESSIONS_DIR)
            tmp.write(image_bytes)
            tmp.close()
            temp_file = Path(tmp.name)
            image_path = str(temp_file)
        if reranker_mode not in reranker.MODES:
            reranker_mode = "initial"
        thread_id = thread_id or new_thread_id()
        state_input = {
            "actor_token": actor_token,
            "query": question or "",
            "equipment_id": equipment_id or None,
            "image_path": image_path,
            "image_bytes": image_bytes,
            "visual_override": visual_override,
            "reranker": reranker_mode,
            "famille": famille,
            "wants_ticket": wants_ticket,
            "consult_history": consult_history,
            "consult_tickets": consult_tickets,
            "thread_id": thread_id,
        }
        try:
            result = self.graph.invoke(state_input, config={"configurable": {"thread_id": thread_id}})
        finally:
            if temp_file is not None:
                try:
                    temp_file.unlink(missing_ok=True)
                except OSError:
                    pass
        return self._format_result(result, thread_id)

    def _format_result(self, result: dict, thread_id: str) -> dict:
        interrupt_payload = _extract_interrupt(result)
        if interrupt_payload is not None:
            return {
                "thread_id": thread_id,
                "interrupted": True,
                "interrupt": interrupt_payload,
                "final": None,
            }
        return {"thread_id": thread_id, "interrupted": False, "interrupt": None, "final": result.get("final")}

    def resume(
        self,
        thread_id: str,
        approved: bool,
        content_hash: str | None = None,
        actor_token: str | None = None,
    ) -> dict:
        decision = {"approved": bool(approved), "content_hash": content_hash, "actor_token": actor_token}
        result = self.graph.invoke(Command(resume=decision), config={"configurable": {"thread_id": thread_id}})
        return self._format_result(result, thread_id)

    # --- outils MCP (historique, tickets) ---
    def equipment_history(self, actor_token: str, equipment_id: str) -> dict:
        client = get_mcp_client()
        result = client.call_tool("get_equipment_history", {"equipment_id": equipment_id, "actor_token": actor_token})
        result["transport"] = client.last_transport
        return result

    def open_tickets(self, actor_token: str, equipment_id: str) -> dict:
        client = get_mcp_client()
        result = client.call_tool("get_open_tickets", {"equipment_id": equipment_id, "actor_token": actor_token})
        result["transport"] = client.last_transport
        return result

    # --- brouillons de tickets ---
    def prepare_draft(self, actor_token: str, equipment_id: str, title: str, description: str) -> dict:
        return ticket_flow.prepare_draft(actor_token, equipment_id, title, description)

    def approve_draft(self, actor_token: str, draft_id: str, content_hash: str | None) -> dict:
        return ticket_flow.approve_draft(actor_token, draft_id, content_hash)

    def cancel_draft(self, actor_token: str, draft_id: str) -> dict:
        return ticket_flow.cancel_draft(actor_token, draft_id)

    def system_info(self) -> dict:
        from .config import INDEX_VERSION
        from .prompts import prompt_versions
        from .store import index_exists, index_meta

        return {
            "llm_model": LLM_MODEL,
            "vision_model": VLM_MODEL,
            "index_version": INDEX_VERSION,
            "index": index_meta() if index_exists() else {"built": False},
            "prompts": prompt_versions(),
            "reranker": {
                "adapted": reranker.adapted_manifest(),
                "available_modes": reranker.available_modes(),
                "initial_model": reranker.INITIAL_RERANKER_MODEL,
            },
            "budgets": {"max_mcp_calls": 3, "max_model_calls": 6, "max_seconds": MAX_PROCESSING_SECONDS},
            "safety_notice": SAFETY_NOTICE,
        }


_service: MaintiDocService | None = None


def get_service() -> MaintiDocService:
    global _service
    if _service is None:
        _service = MaintiDocService()
    return _service
