"""L3.4-L3.5 : cycle de vie d'un brouillon de ticket et approbation humaine.

L'approbation est liee a l'utilisateur ET au contenu exact (hash). Le jeton signe est
verifie cote serveur MCP. Une cle d'idempotence (draft_id) empeche les doublons.
"""
from __future__ import annotations

from . import maintenance, security
from .identities import resolve_token
from .mcp_client import get_mcp_client


def _err(code: str, message: str) -> dict:
    return {"ok": False, "error": {"code": code, "message": message}}


def prepare_draft(actor_token: str, equipment_id: str, title: str, description: str) -> dict:
    return maintenance.create_ticket_draft(actor_token, equipment_id, title, description)


def approve_draft(
    actor_token: str,
    draft_id: str,
    content_hash: str | None,
    mcp_client=None,
) -> dict:
    draft = maintenance.get_ticket_draft(draft_id)
    if not draft:
        return _err("not_found", "Brouillon inconnu ou expire.")
    user = resolve_token(actor_token)
    if user is None:
        return _err("unauthorized", "Identite invalide ou jeton absent.")
    if draft.get("created_by") != user.user_id:
        return _err("forbidden", "Seul l'utilisateur qui a prepare le brouillon peut l'approuver.")
    if draft.get("status") == "cancelled":
        return _err("invalid_state", "Ce brouillon a ete annule.")
    recomputed = security.content_hash(
        draft["equipment_id"], draft["title"], draft["description"]
    )
    if recomputed != draft.get("content_hash"):
        return _err("content_changed", "Le contenu du brouillon a ete modifie : nouvelle validation requise.")
    if content_hash is not None and content_hash.strip() != draft["content_hash"]:
        return _err("content_mismatch", "Le hash approuve ne correspond pas au contenu exact du brouillon.")

    approval_token = security.mint_approval_token(
        actor=user.user_id,
        equipment_id=draft["equipment_id"],
        title=draft["title"],
        description=draft["description"],
        idempotency_key=draft_id,
    )
    client = mcp_client or get_mcp_client()
    result = client.call_tool(
        "create_ticket",
        {
            "equipment_id": draft["equipment_id"],
            "title": draft["title"],
            "description": draft["description"],
            "approval_token": approval_token,
            "actor_token": actor_token,
            "idempotency_key": draft_id,
        },
    )
    result["transport"] = client.last_transport
    if result.get("ok") and result.get("ticket"):
        maintenance.mark_draft_created(draft_id, result["ticket"]["id"])
        result["draft_id"] = draft_id
        result["draft_status"] = "created"
    return result


def cancel_draft(actor_token: str, draft_id: str) -> dict:
    return maintenance.cancel_ticket_draft(actor_token, draft_id)
