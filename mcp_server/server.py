"""Serveur MCP de demonstration MAINTiDOC (transport stdio).

Outils exposes :
  - get_equipment_history(equipment_id, actor_token)
  - get_open_tickets(equipment_id, actor_token)
  - create_ticket(equipment_id, title, description, approval_token, actor_token, idempotency_key=None)

Chaque appel est controle cote serveur (identite, role, perimetre site, approbation).
Lancement : python -m mcp_server.server
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(ROOT / ".env")

from mcp.server.fastmcp import FastMCP  # noqa: E402

from maintidoc import maintenance  # noqa: E402

mcp = FastMCP("maintidoc-maintenance")

_DEFAULT_ACTOR_ENV = "MAINTIDOC_MCP_ACTOR_TOKEN"


@mcp.tool()
def get_equipment_history(equipment_id: str, actor_token: str | None = None) -> dict:
    """Consulte l'historique des interventions d'un equipement (autorisation serveur)."""
    token = actor_token or os.getenv(_DEFAULT_ACTOR_ENV, "")
    return maintenance.get_equipment_history(equipment_id, token)


@mcp.tool()
def get_open_tickets(equipment_id: str, actor_token: str | None = None) -> dict:
    """Liste les tickets ouverts d'un equipement (autorisation serveur)."""
    token = actor_token or os.getenv(_DEFAULT_ACTOR_ENV, "")
    return maintenance.get_open_tickets(equipment_id, token)


@mcp.tool()
def create_ticket(
    equipment_id: str,
    title: str,
    description: str,
    approval_token: str,
    actor_token: str | None = None,
    idempotency_key: str | None = None,
) -> dict:
    """Cree un ticket uniquement avec un jeton d'approbation humaine valide et signe."""
    token = actor_token or os.getenv(_DEFAULT_ACTOR_ENV, "")
    return maintenance.create_ticket(
        equipment_id=equipment_id,
        title=title,
        description=description,
        approval_token=approval_token,
        actor_token=token,
        idempotency_key=idempotency_key,
    )


def main() -> None:
    mcp.run(transport="stdio")


if __name__ == "__main__":
    main()
