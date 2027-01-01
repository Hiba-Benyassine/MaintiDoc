"""Sorties structurees validees avec Pydantic."""
from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class Citation(BaseModel):
    document_id: str
    page: int | None = None
    element_id: str | None = None
    source_file: str | None = None
    title: str | None = None
    kind: Literal["text", "figure", "table", "mcp"] = "text"


class ProposedAction(BaseModel):
    action: Literal["create_ticket", "consult_history", "consult_tickets"]
    equipment_id: str | None = None
    title: str | None = None
    description: str | None = None
    draft_id: str | None = None
    content_hash: str | None = None


class AnswerResponse(BaseModel):
    status: Literal["answered", "needs_clarification", "insufficient", "blocked", "error"]
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)
    clarification_question: str | None = None
    proposed_action: ProposedAction | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("answer")
    @classmethod
    def _answer_not_empty(cls, value: str) -> str:
        return value.strip() or "Je ne peux pas repondre avec les sources disponibles."


class VisualAnalysis(BaseModel):
    description: str
    equipment_guess: str | None = None
    identifiable: bool = False
    observations: list[str] = Field(default_factory=list)
    visible_text: list[str] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)
    clarification_question: str | None = None


class TicketDraft(BaseModel):
    draft_id: str
    equipment_id: str
    title: str
    description: str
    created_by: str
    content_hash: str
    status: Literal["pending", "approved", "cancelled", "created", "rejected"] = "pending"
    created_at: str = ""
    ticket_id: str | None = None


class Ticket(BaseModel):
    id: str
    equipement: str
    titre: str
    description: str
    statut: str = "ouvert"
    cree_par: str
    cree_le: str


class RetrievedItem(BaseModel):
    item_id: str
    kind: Literal["text", "figure"]
    text: str
    score: float = 0.0
    document_id: str
    page: int | None = None
    element_id: str | None = None
    source_file: str | None = None
    title: str | None = None
    figure_path: str | None = None
    famille: str | None = None
    equipment_ids: list[str] = Field(default_factory=list)

    def citation(self) -> Citation:
        return Citation(
            document_id=self.document_id,
            page=self.page,
            element_id=self.element_id,
            source_file=self.source_file,
            title=self.title,
            kind=self.kind if self.kind == "text" else "figure",
        )
