"""Tests du serveur MCP et du client integre (transport stdio)."""
from __future__ import annotations

import pytest

from maintidoc import security
from maintidoc.mcp_client import MCPClient


@pytest.fixture(scope="module")
def client():
    instance = MCPClient(allow_fallback=False, timeout=30)
    yield instance
    instance.close()


def test_mcp_history_via_stdio(client, tokens):
    result = client.call_tool("get_equipment_history", {"equipment_id": "IMP-CASA-01", "actor_token": tokens["casa"]})
    assert client.last_transport == "stdio"
    assert result["ok"] is True
    assert result["count"] >= 1
    assert result["equipment"]["id"] == "IMP-CASA-01"


def test_mcp_open_tickets(client, tokens):
    result = client.call_tool("get_open_tickets", {"equipment_id": "IMP-CASA-02", "actor_token": tokens["casa"]})
    assert result["ok"] is True
    assert any(ticket["id"] == "T-0001" for ticket in result["tickets"])


def test_mcp_denies_out_of_scope_equipment(client, tokens):
    result = client.call_tool("get_open_tickets", {"equipment_id": "P-103", "actor_token": tokens["casa"]})
    assert result["ok"] is False and result["error"]["code"] == "forbidden"


def test_mcp_create_ticket_requires_valid_approval(client, tokens):
    bad = client.call_tool(
        "create_ticket",
        {
            "equipment_id": "P-101",
            "title": "Fuite",
            "description": "Fuite legere",
            "approval_token": "invalide",
            "actor_token": tokens["casa"],
        },
    )
    assert bad["ok"] is False and bad["error"]["code"] == "approval_invalid"

    token = security.mint_approval_token("tech.casa", "P-101", "Fuite", "Fuite legere", idempotency_key="draft-1")
    created = client.call_tool(
        "create_ticket",
        {
            "equipment_id": "P-101",
            "title": "Fuite",
            "description": "Fuite legere",
            "approval_token": token,
            "actor_token": tokens["casa"],
            "idempotency_key": "draft-1",
        },
    )
    assert created["ok"] is True and created["duplicate"] is False
    assert created["ticket"]["statut"] == "ouvert"


def test_mcp_rejects_unknown_tool(client):
    result = client.call_tool("delete_equipment", {"equipment_id": "P-101"})
    assert result["ok"] is False and result["error"]["code"] == "tool_not_exposed"
