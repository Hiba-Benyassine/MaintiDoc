"""Tests de l'API FastAPI : authentification, rôles, endpoints, liaison Telegram."""
from __future__ import annotations

import base64

import pytest
from fastapi.testclient import TestClient

from api.main import app
from maintidoc import maintenance

client = TestClient(app)


def auth(token: str) -> dict:
    return {"Authorization": f"Bearer {token}"}


def test_health_and_auth_required():
    health = client.get("/health")
    assert health.status_code == 200 and health.json()["status"] == "ok"
    assert client.post("/ask", json={"question": "test"}).status_code == 401
    assert client.post("/ask", json={"question": "test"}, headers=auth("invalide")).status_code == 401


def test_me_returns_identity_and_permissions(tokens):
    me = client.get("/me", headers=auth(tokens["casa"])).json()
    assert me["user_id"] == "tech.casa" and me["role"] == "technicien"
    assert "create_ticket" in me["allowed_tools"]


def test_ask_endpoint(tokens):
    response = client.post(
        "/ask",
        json={"question": "Comment remplir les reservoirs d'encre de l'imprimante ET-2850 ?", "reranker": "none"},
        headers=auth(tokens["casa"]),
    )
    assert response.status_code == 200
    final = response.json()["final"]
    assert final["status"] == "answered"
    assert final["citations"]


def test_history_and_access_control(tokens):
    ok = client.get("/history/IMP-CASA-01", headers=auth(tokens["casa"])).json()
    assert ok["ok"] is True and ok["count"] >= 1
    denied = client.get("/history/P-103", headers=auth(tokens["casa"])).json()
    assert denied["ok"] is False and denied["error"]["code"] == "forbidden"
    tickets = client.get("/tickets/IMP-CASA-02", headers=auth(tokens["casa"])).json()
    assert tickets["ok"] is True


def test_ticket_draft_approve_flow(tokens):
    draft_response = client.post(
        "/tickets/draft",
        json={"equipment_id": "P-101", "title": "Fuite", "description": "Fuite legere a la garniture"},
        headers=auth(tokens["casa"]),
    )
    draft = draft_response.json()["draft"]
    refused = client.post(
        "/tickets/approve",
        json={"draft_id": draft["draft_id"], "content_hash": "mauvais"},
        headers=auth(tokens["casa"]),
    ).json()
    assert refused["ok"] is False
    approved = client.post(
        "/tickets/approve",
        json={"draft_id": draft["draft_id"], "content_hash": draft["content_hash"]},
        headers=auth(tokens["casa"]),
    ).json()
    assert approved["ok"] is True and approved["ticket"]["equipement"] == "P-101"
    assert len(maintenance._load_state()["created_tickets"]) == 1


def test_workflow_ticket_interrupt_and_resume(tokens):
    response = client.post(
        "/ask",
        json={"question": "Prépare un ticket pour la pompe P-101 : fuite a la garniture", "wants_ticket": True, "reranker": "none"},
        headers=auth(tokens["casa"]),
    ).json()
    assert response["interrupted"] is True
    draft = response["interrupt"]["draft"]
    resumed = client.post(
        "/workflow/resume",
        json={"thread_id": response["thread_id"], "approved": True, "content_hash": draft["content_hash"]},
        headers=auth(tokens["casa"]),
    ).json()
    assert resumed["final"]["metadata"]["ticket"]["equipement"] == "P-101"


def test_analyze_endpoint_falls_back_gracefully_offline(tokens):
    image = base64.b64encode(b"not-a-real-image").decode()
    response = client.post("/analyze", json={"image_base64": image}, headers=auth(tokens["casa"]))
    assert response.status_code == 200
    final = response.json()["final"]
    assert final["status"] == "needs_clarification"


def test_telegram_identity_binding(tokens):
    bot_headers = {"X-Telegram-User-Id": "1001", "X-Bot-Token": "bot-demo-token"}
    me = client.get("/me", headers=bot_headers)
    assert me.status_code == 200 and me.json()["user_id"] == "tech.casa"
    bad_bot = client.get("/me", headers={"X-Telegram-User-Id": "1001", "X-Bot-Token": "mauvais"})
    assert bad_bot.status_code == 401
    unlinked = client.get("/me", headers={"X-Telegram-User-Id": "9999", "X-Bot-Token": "bot-demo-token"})
    assert unlinked.status_code == 403
    denied = client.get("/history/P-103", headers=bot_headers).json()
    assert denied["ok"] is False


def test_bot_formatting_is_defined():
    from bot.telegram_bot import TelegramBot

    text = TelegramBot.format_answer(
        {
            "final": {
                "status": "answered",
                "answer": "Reponse test",
                "citations": [{"document_id": "doc", "page": 3, "element_id": "p3_c1"}],
                "uncertainties": ["Limite"],
                "clarification_question": None,
                "metadata": {},
            }
        }
    )
    assert "Reponse test" in text and "doc p.3" in text
