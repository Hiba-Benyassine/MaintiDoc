"""L4.2 : backend FastAPI MAINTiDOC (identites, workflow, MCP, approbation)."""
from __future__ import annotations

import base64
import hmac
import os

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from maintidoc.identities import User, resolve_telegram, resolve_token, token_for_user
from maintidoc.service import get_service


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    equipment_id: str | None = None
    reranker: str = "adapted"
    image_base64: str | None = None
    wants_ticket: bool = False
    consult_history: bool = False
    consult_tickets: bool = False
    famille: str | None = None
    thread_id: str | None = None


class AnalyzeRequest(BaseModel):
    image_base64: str
    question: str = "Que montre cette photographie ?"
    equipment_id: str | None = None
    reranker: str = "adapted"


class DraftRequest(BaseModel):
    equipment_id: str
    title: str = Field(min_length=1, max_length=120)
    description: str = Field(min_length=1, max_length=2000)


class ApproveRequest(BaseModel):
    draft_id: str
    content_hash: str


class CancelRequest(BaseModel):
    draft_id: str


class ResumeRequest(BaseModel):
    thread_id: str
    approved: bool
    content_hash: str | None = None


def _bot_token_valid(value: str | None) -> bool:
    expected = os.getenv("MAINTIDOC_BOT_TOKEN", "")
    return bool(expected) and bool(value) and hmac.compare_digest(expected, value)


def get_actor(
    authorization: str | None = Header(default=None),
    x_telegram_user_id: str | None = Header(default=None, alias="X-Telegram-User-Id"),
    x_bot_token: str | None = Header(default=None, alias="X-Bot-Token"),
) -> User:
    if authorization and authorization.lower().startswith("bearer "):
        token = authorization.split(" ", 1)[1].strip()
        user = resolve_token(token)
        if user is None:
            raise HTTPException(status_code=401, detail="Jeton d'API invalide.")
        return user
    if x_telegram_user_id:
        if not _bot_token_valid(x_bot_token):
            raise HTTPException(status_code=401, detail="Jeton du bot invalide.")
        user = resolve_telegram(x_telegram_user_id)
        if user is None:
            raise HTTPException(
                status_code=403,
                detail="Compte de messagerie non associe a une identite applicative autorisee.",
            )
        return user
    raise HTTPException(status_code=401, detail="Authentification requise (Bearer ou compte de messagerie lie).")


def _token_for(user: User) -> str:
    try:
        return token_for_user(user.user_id)
    except KeyError as error:
        raise HTTPException(status_code=500, detail=f"Configuration du jeton absente pour {user.user_id} : {error}")


def create_app() -> FastAPI:
    app = FastAPI(
        title="MAINTiDOC API",
        version="2.0.0",
        description="Assistant documentaire multimodal et agentique : RAG, MCP, approbation humaine.",
    )
    service = get_service()

    @app.get("/health")
    def health() -> dict:
        from maintidoc.config import LLM_MODEL, VLM_MODEL
        from maintidoc import llm, reranker
        from maintidoc.store import index_exists

        return {
            "status": "ok",
            "index_built": index_exists(),
            "ollama_available": llm.ollama_available(),
            "llm_model": LLM_MODEL,
            "vlm_model": VLM_MODEL,
            "reranker_modes": reranker.available_modes(),
        }

    @app.get("/me")
    def me(user: User = Depends(get_actor)) -> dict:
        return {
            "user_id": user.user_id,
            "display_name": user.display_name,
            "role": user.role,
            "sites": list(user.sites),
            "allowed_tools": list(user.allowed_tools),
            "can_create_ticket": user.can_create_ticket,
        }

    @app.post("/ask")
    def ask(payload: AskRequest, user: User = Depends(get_actor)) -> dict:
        image_bytes = None
        if payload.image_base64:
            try:
                image_bytes = base64.b64decode(payload.image_base64.split(",")[-1])
            except Exception:
                raise HTTPException(status_code=400, detail="Image base64 invalide.")
        return service.ask(
            actor_token=_token_for(user),
            question=payload.question,
            equipment_id=payload.equipment_id,
            image_bytes=image_bytes,
            reranker_mode=payload.reranker,
            wants_ticket=payload.wants_ticket,
            consult_history=payload.consult_history,
            consult_tickets=payload.consult_tickets,
            famille=payload.famille,
            thread_id=payload.thread_id,
        )

    @app.post("/analyze")
    def analyze(payload: AnalyzeRequest, user: User = Depends(get_actor)) -> dict:
        try:
            image_bytes = base64.b64decode(payload.image_base64.split(",")[-1])
        except Exception:
            raise HTTPException(status_code=400, detail="Image base64 invalide.")
        return service.ask(
            actor_token=_token_for(user),
            question=payload.question,
            equipment_id=payload.equipment_id,
            image_bytes=image_bytes,
            reranker_mode=payload.reranker,
        )

    @app.post("/workflow/resume")
    def resume(payload: ResumeRequest, user: User = Depends(get_actor)) -> dict:
        return service.resume(
            payload.thread_id,
            approved=payload.approved,
            content_hash=payload.content_hash,
            actor_token=_token_for(user),
        )

    @app.get("/history/{equipment_id}")
    def history(equipment_id: str, user: User = Depends(get_actor)) -> dict:
        return service.equipment_history(_token_for(user), equipment_id)

    @app.get("/tickets/{equipment_id}")
    def tickets(equipment_id: str, user: User = Depends(get_actor)) -> dict:
        return service.open_tickets(_token_for(user), equipment_id)

    @app.post("/tickets/draft")
    def draft(payload: DraftRequest, user: User = Depends(get_actor)) -> dict:
        return service.prepare_draft(_token_for(user), payload.equipment_id, payload.title, payload.description)

    @app.post("/tickets/approve")
    def approve(payload: ApproveRequest, user: User = Depends(get_actor)) -> dict:
        return service.approve_draft(_token_for(user), payload.draft_id, payload.content_hash)

    @app.post("/tickets/cancel")
    def cancel(payload: CancelRequest, user: User = Depends(get_actor)) -> dict:
        return service.cancel_draft(_token_for(user), payload.draft_id)

    return app


app = create_app()
