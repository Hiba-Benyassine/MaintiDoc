"""Outils de maintenance (etape 3) : historique, tickets ouverts, creation controlee.

Le serveur MCP expose ces fonctions. Toute autorisation est verifiee cote serveur :
identite valide, outil autorise pour le role, equipement dans le perimetre de l'utilisateur.
La creation de ticket exige un jeton d'approbation signe, lie a l'utilisateur et au
contenu exact, a usage unique, avec idempotence.
"""
from __future__ import annotations

import json
import threading
from pathlib import Path

from . import security
from .config import DRAFTS_PATH, PARC_PATH, RUNTIME_STATE_PATH, SESSIONS_DIR
from .identities import User, can_access_equipment, resolve_token

_LOCK = threading.RLock()
MAX_TITLE = 120
MAX_DESCRIPTION = 2000


class MaintenanceError(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code
        self.message = message

    def as_dict(self) -> dict:
        return {"ok": False, "error": {"code": self.code, "message": self.message}}


def load_parc() -> dict:
    """Parc de demonstration en lecture seule (jamais modifie)."""
    return json.loads(PARC_PATH.read_text(encoding="utf-8"))


def _empty_state() -> dict:
    return {"created_tickets": [], "used_jti": [], "idempotency": {}}


def _load_state() -> dict:
    if not RUNTIME_STATE_PATH.exists():
        return _empty_state()
    try:
        data = json.loads(RUNTIME_STATE_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return _empty_state()
    for key, value in _empty_state().items():
        data.setdefault(key, value)
    return data


def _save_state(state: dict) -> None:
    RUNTIME_STATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = RUNTIME_STATE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(RUNTIME_STATE_PATH)


def reset_runtime_state() -> None:
    with _LOCK:
        _save_state(_empty_state())


def _all_tickets(state: dict) -> list[dict]:
    parc = load_parc()
    return list(parc.get("tickets", [])) + list(state.get("created_tickets", []))


def _equipment(equipment_id: str) -> dict | None:
    for eq in load_parc().get("equipements", []):
        if eq.get("id") == equipment_id:
            return eq
    return None


def authorize_tool(actor_token: str | None, tool: str, equipment_id: str | None = None) -> tuple[User, dict | None]:
    user = resolve_token(actor_token)
    if user is None:
        raise MaintenanceError("unauthorized", "Identite invalide ou jeton absent.")
    if tool not in user.allowed_tools:
        raise MaintenanceError("forbidden", f"Le role '{user.role}' n'est pas autorise pour l'outil '{tool}'.")
    if equipment_id is None:
        return user, None
    equipment = _equipment(equipment_id)
    if equipment is None:
        raise MaintenanceError("not_found", f"Equipement inconnu : {equipment_id}.")
    if not can_access_equipment(user, equipment):
        raise MaintenanceError(
            "forbidden",
            f"Acces refuse : l'equipement {equipment_id} (site {equipment.get('site')}) est hors du perimetre de {user.user_id}.",
        )
    return user, equipment


def get_equipment_history(equipment_id: str, actor_token: str) -> dict:
    with _LOCK:
        try:
            user, equipment = authorize_tool(actor_token, "get_equipment_history", equipment_id)
        except MaintenanceError as error:
            return error.as_dict()
        interventions = [
            item
            for item in load_parc().get("interventions", [])
            if item.get("equipement") == equipment_id
        ]
        interventions.sort(key=lambda item: item.get("date", ""), reverse=True)
        return {
            "ok": True,
            "tool": "get_equipment_history",
            "actor": user.user_id,
            "equipment": equipment,
            "interventions": interventions,
            "count": len(interventions),
        }


def get_open_tickets(equipment_id: str, actor_token: str) -> dict:
    with _LOCK:
        try:
            user, equipment = authorize_tool(actor_token, "get_open_tickets", equipment_id)
        except MaintenanceError as error:
            return error.as_dict()
        state = _load_state()
        tickets = [
            ticket
            for ticket in _all_tickets(state)
            if ticket.get("equipement") == equipment_id and ticket.get("statut") == "ouvert"
        ]
        return {
            "ok": True,
            "tool": "get_open_tickets",
            "actor": user.user_id,
            "equipment": equipment,
            "tickets": tickets,
            "count": len(tickets),
        }


def create_ticket(
    equipment_id: str,
    title: str,
    description: str,
    approval_token: str,
    actor_token: str,
    idempotency_key: str | None = None,
) -> dict:
    with _LOCK:
        try:
            user, _equipment_record = authorize_tool(actor_token, "create_ticket", equipment_id)
        except MaintenanceError as error:
            return error.as_dict()
        if not user.can_create_ticket:
            return MaintenanceError("forbidden", "Ce role ne peut pas creer de ticket.").as_dict()
        title = (title or "").strip()
        description = (description or "").strip()
        if not title or not description:
            return MaintenanceError("invalid_request", "Titre et description obligatoires.").as_dict()
        if len(title) > MAX_TITLE or len(description) > MAX_DESCRIPTION:
            return MaintenanceError("invalid_request", "Titre ou description trop long.").as_dict()

        valid, message, payload = security.verify_approval_token(
            approval_token, user.user_id, equipment_id, title, description
        )
        if not valid or payload is None:
            return MaintenanceError("approval_invalid", message).as_dict()

        state = _load_state()
        key = idempotency_key or payload.get("idempotency_key")
        if key and key in state["idempotency"]:
            existing_id = state["idempotency"][key]
            existing = next((t for t in _all_tickets(state) if t.get("id") == existing_id), None)
            return {
                "ok": True,
                "tool": "create_ticket",
                "duplicate": True,
                "ticket": existing,
                "actor": user.user_id,
                "message": "Ticket deja cree pour cette approbation (idempotence).",
            }

        if payload.get("jti") in state["used_jti"]:
            return MaintenanceError("approval_reused", "Jeton d'approbation deja utilise.").as_dict()

        existing_ids = [t.get("id", "") for t in _all_tickets(state)]
        numbers = [int(t.split("-")[1]) for t in existing_ids if t.startswith("T-") and t.split("-")[1].isdigit()]
        next_number = max(numbers) + 1 if numbers else 1
        ticket = {
            "id": f"T-{next_number:04d}",
            "equipement": equipment_id,
            "titre": title,
            "description": description,
            "statut": "ouvert",
            "cree_par": user.user_id,
            "cree_le": security.utc_now(),
        }
        state["created_tickets"].append(ticket)
        state["used_jti"].append(payload.get("jti"))
        if key:
            state["idempotency"][key] = ticket["id"]
        _save_state(state)
        return {
            "ok": True,
            "tool": "create_ticket",
            "duplicate": False,
            "ticket": ticket,
            "actor": user.user_id,
            "message": "Ticket cree apres approbation humaine explicite.",
        }


# --- Brouillons de tickets (avant approbation humaine) -----------------------

def _load_drafts() -> dict:
    if not DRAFTS_PATH.exists():
        return {}
    try:
        return json.loads(DRAFTS_PATH.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return {}


def _save_drafts(drafts: dict) -> None:
    SESSIONS_DIR.mkdir(parents=True, exist_ok=True)
    tmp = DRAFTS_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(drafts, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(DRAFTS_PATH)


def create_ticket_draft(actor_token: str, equipment_id: str, title: str, description: str) -> dict:
    import uuid

    with _LOCK:
        try:
            user, _equipment_record = authorize_tool(actor_token, "create_ticket", equipment_id)
        except MaintenanceError as error:
            return error.as_dict()
        if not user.can_create_ticket:
            return MaintenanceError("forbidden", "Ce role ne peut pas creer de ticket.").as_dict()
        title = (title or "").strip()[:MAX_TITLE]
        description = (description or "").strip()[:MAX_DESCRIPTION]
        if not title or not description:
            return MaintenanceError("invalid_request", "Titre et description obligatoires.").as_dict()
        draft = {
            "draft_id": f"draft-{uuid.uuid4().hex[:12]}",
            "equipment_id": equipment_id,
            "title": title,
            "description": description,
            "created_by": user.user_id,
            "content_hash": security.content_hash(equipment_id, title, description),
            "status": "pending",
            "created_at": security.utc_now(),
            "ticket_id": None,
        }
        drafts = _load_drafts()
        drafts[draft["draft_id"]] = draft
        _save_drafts(drafts)
        return {"ok": True, "draft": draft}


def get_ticket_draft(draft_id: str) -> dict | None:
    with _LOCK:
        return _load_drafts().get(draft_id)


def mark_draft_created(draft_id: str, ticket_id: str) -> dict | None:
    with _LOCK:
        drafts = _load_drafts()
        draft = drafts.get(draft_id)
        if not draft:
            return None
        draft["status"] = "created"
        draft["ticket_id"] = ticket_id
        _save_drafts(drafts)
        return draft


def cancel_ticket_draft(actor_token: str, draft_id: str) -> dict:
    with _LOCK:
        user = resolve_token(actor_token)
        if user is None:
            return MaintenanceError("unauthorized", "Identite invalide ou jeton absent.").as_dict()
        drafts = _load_drafts()
        draft = drafts.get(draft_id)
        if not draft:
            return MaintenanceError("not_found", "Brouillon inconnu.").as_dict()
        if draft.get("created_by") != user.user_id:
            return MaintenanceError("forbidden", "Ce brouillon appartient a un autre utilisateur.").as_dict()
        if draft.get("status") == "created":
            return MaintenanceError("invalid_state", "Ticket deja cree : annulation impossible.").as_dict()
        draft["status"] = "cancelled"
        _save_drafts(drafts)
        return {"ok": True, "draft": draft}
