"""L3.1 : workflow agentique LangGraph (etats, transitions, budgets, interruption humaine)."""
from __future__ import annotations

import re
import time
import uuid
from typing import Any, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt

from . import llm, maintenance, reranker, security, ticket_flow, vision
from .config import (
    INDEX_VERSION,
    LLM_MODEL,
    MAX_MCP_CALLS,
    MAX_MODEL_CALLS,
    MAX_PROCESSING_SECONDS,
    PROMPT_VERSION,
    VLM_MODEL,
)
from .identities import User, resolve_token
from .mcp_client import get_mcp_client
from .prompts import load_prompt
from .retrieval import MultimodalRetriever
from .schemas import AnswerResponse, Citation
from .store import IndexNotBuilt, get_store

EQUIPMENT_RE = re.compile(r"\b(P-\d{3}|IMP-[A-Z]+-\d{2})\b", re.IGNORECASE)
TICKET_REQUEST_RE = re.compile(
    r"(cr[ée]e[rz]?|ouvre[rz]?|pr[ée]pare[rz]?|g[ée]n[èe]re[rz]?|fais|faire|signale[rz]?|demande[rz]?|"
    r"create|open|prepare|draft)\s+(un\s+|a\s+|le\s+|the\s+)?(nouveau\s+|new\s+)?ticket|"
    r"ticket\s+de\s+maintenance|maintenance\s+ticket",
    re.IGNORECASE,
)
HISTORY_RE = re.compile(
    r"historique|interventions?|derni[èe]re\s+intervention|consult\w*|history|recent\s+work",
    re.IGNORECASE,
)
TICKETS_RE = re.compile(r"tickets?\s+(ouverts?|en\s+cours|open)|open\s+tickets?", re.IGNORECASE)


class GraphState(TypedDict, total=False):
    actor_token: str
    query: str
    equipment_id: str | None
    image_path: str | None
    image_bytes: bytes | None
    visual_override: dict | None
    reranker: str
    famille: str | None
    wants_ticket: bool
    consult_history: bool
    consult_tickets: bool
    thread_id: str
    # derives
    user: dict
    blocked: bool
    blocked_reason: str | None
    visual: dict | None
    visual_meta: dict
    retrieved: list[dict]
    retrieval_info: dict
    injection_flagged: list[str]
    mcp_context: str
    history_result: dict | None
    tickets_result: dict | None
    mcp_denied: str | None
    answer: dict | None
    answer_mode: str
    evidence: dict
    ticket_draft: dict | None
    ticket_result: dict | None
    proposed_action: dict | None
    approval_decision: dict | None
    tool_calls: int
    model_calls: int
    started_at: float
    errors: list[str]
    final: dict | None


def _user_from_state(state: GraphState) -> User | None:
    return resolve_token(state.get("actor_token"))


def verify_access(state: GraphState) -> dict:
    user = _user_from_state(state)
    if user is None:
        return {
            "blocked": True,
            "blocked_reason": "Authentification requise : identite invalide ou jeton absent.",
            "user": {},
            "tool_calls": 0,
            "model_calls": 0,
            "started_at": time.time(),
            "errors": [],
            "injection_flagged": [],
        }
    query = state.get("query") or ""
    return {
        "user": {"user_id": user.user_id, "role": user.role, "sites": list(user.sites)},
        "blocked": False,
        "blocked_reason": None,
        "tool_calls": 0,
        "model_calls": 0,
        "started_at": time.time(),
        "errors": [],
        "injection_flagged": security.detect_injection(query),
    }


def analyze_request(state: GraphState) -> dict:
    query = (state.get("query") or "").strip()
    updates: dict[str, Any] = {}
    visual = state.get("visual_override")
    visual_meta: dict = {"mode": "precomputed"} if visual else {}
    if state.get("image_path") and visual is None:
        analysis, visual_meta = vision.analyze_image(state["image_path"], query)
        visual = analysis.model_dump()
    updates["visual"] = visual
    updates["visual_meta"] = visual_meta or {}
    if visual:
        flagged = list(state.get("injection_flagged") or [])
        visual_text = " ".join(
            [visual.get("description") or "", *(visual.get("observations") or []), *(visual.get("visible_text") or [])]
        )
        for pattern in security.detect_injection(visual_text):
            if pattern not in flagged:
                flagged.append(pattern)
        updates["injection_flagged"] = flagged

    equipment_id = state.get("equipment_id")
    if not equipment_id:
        match = EQUIPMENT_RE.search(query)
        if match:
            equipment_id = match.group(1).upper()
        elif visual:
            haystack = " ".join(
                [visual.get("equipment_guess") or "", *(visual.get("visible_text") or []), visual.get("description") or ""]
            )
            match = EQUIPMENT_RE.search(haystack)
            if match:
                equipment_id = match.group(1).upper()
    updates["equipment_id"] = equipment_id
    updates["wants_ticket"] = bool(state.get("wants_ticket")) or bool(TICKET_REQUEST_RE.search(query))
    updates["consult_history"] = bool(state.get("consult_history")) or bool(HISTORY_RE.search(query))
    updates["consult_tickets"] = bool(state.get("consult_tickets")) or bool(TICKETS_RE.search(query))
    return updates


def retrieve(state: GraphState) -> dict:
    user = _user_from_state(state)
    if user is None:
        return {"retrieved": [], "retrieval_info": {}}
    query = state.get("query") or ""
    visual = state.get("visual") or None
    visual_text = None
    if visual:
        parts = [visual.get("description") or "", *(visual.get("observations") or [])]
        visual_text = " ".join(part for part in parts if part).strip() or None
    try:
        retriever = MultimodalRetriever(get_store())
        items, info = retriever.retrieve(
            query=query,
            allowed_levels=user.allowed_doc_levels,
            reranker_mode=state.get("reranker") or "adapted",
            top_k=5,
            include_images=True,
            visual_description=visual_text,
            image_bytes=state.get("image_bytes"),
            famille=state.get("famille"),
            equipment_id=state.get("equipment_id"),
        )
    except IndexNotBuilt as error:
        return {"retrieved": [], "retrieval_info": {"error": str(error)}}
    enriched = []
    flagged = list(state.get("injection_flagged") or [])
    for item in items:
        citation = {
            "document_id": item["document_id"],
            "page": item.get("page"),
            "element_id": item.get("element_id"),
            "source_file": item.get("source_file"),
            "title": item.get("title"),
            "kind": "figure" if item.get("kind") == "figure" else "text",
        }
        item["citation"] = citation
        item["figure_path"] = item.get("figure_path")
        for pattern in security.detect_injection(item.get("text")):
            if pattern not in flagged:
                flagged.append(pattern)
        enriched.append(item)
    info["injection_flagged_in_sources"] = bool(flagged)
    return {"retrieved": enriched, "retrieval_info": info, "injection_flagged": flagged}


def consult_mcp(state: GraphState) -> dict:
    user = _user_from_state(state)
    equipment_id = state.get("equipment_id")
    if user is None or not equipment_id:
        return {"mcp_context": "", "mcp_denied": None}
    wants_ticket = bool(state.get("wants_ticket"))
    consult_history = bool(state.get("consult_history")) or wants_ticket
    consult_tickets = bool(state.get("consult_tickets")) or wants_ticket
    if not (consult_history or consult_tickets):
        return {"mcp_context": "", "mcp_denied": None}

    client = get_mcp_client()
    tool_calls = int(state.get("tool_calls") or 0)
    actor_token = state.get("actor_token") or ""
    updates: dict[str, Any] = {}
    context_lines: list[str] = []
    denied: str | None = None

    if consult_history and tool_calls < MAX_MCP_CALLS:
        result = client.call_tool(
            "get_equipment_history", {"equipment_id": equipment_id, "actor_token": actor_token}
        )
        tool_calls += 1
        updates["history_result"] = result
        if result.get("ok"):
            lines = [
                f"- {item.get('date')} | {item.get('type')} | {item.get('resume')} ({item.get('intervenant')})"
                for item in result.get("interventions", [])
            ]
            context_lines.append("Historique des interventions :\n" + ("\n".join(lines) or "aucune intervention"))
        else:
            denied = (result.get("error") or {}).get("message", "Acces refuse.")
    if consult_tickets and tool_calls < MAX_MCP_CALLS:
        result = client.call_tool(
            "get_open_tickets", {"equipment_id": equipment_id, "actor_token": actor_token}
        )
        tool_calls += 1
        updates["tickets_result"] = result
        if result.get("ok"):
            lines = [
                f"- {ticket.get('id')} | {ticket.get('titre')} | {ticket.get('statut')} | {ticket.get('cree_le')}"
                for ticket in result.get("tickets", [])
            ]
            context_lines.append("Tickets ouverts :\n" + ("\n".join(lines) or "aucun ticket ouvert"))
        else:
            denied = denied or (result.get("error") or {}).get("message", "Acces refuse.")

    updates["tool_calls"] = tool_calls
    updates["mcp_context"] = security.sanitize_untrusted("\n\n".join(context_lines), 3000)
    updates["mcp_denied"] = denied
    return updates


def _build_context(retrieved: list[dict]) -> str:
    lines = []
    for item in retrieved:
        citation = item["citation"]
        label = f"{citation['document_id']}, p. {citation.get('page')}"
        if citation.get("element_id"):
            label += f", {citation['element_id']}"
        lines.append(f"[{item['item_id']}] ({label})\n{security.sanitize_untrusted(item.get('text'), 1200)}")
    return "\n\n".join(lines) or "(aucun extrait disponible)"


def _resolve_citations(raw: list | None, retrieved: list[dict]) -> tuple[list[dict], int]:
    resolved: list[dict] = []
    invalid = 0
    seen: set[tuple] = set()
    for entry in raw or []:
        if isinstance(entry, Citation):
            entry = entry.model_dump()
        if not isinstance(entry, dict):
            invalid += 1
            continue
        doc = str(entry.get("document_id") or entry.get("source") or "").strip()
        doc = re.sub(r"\.pdf$", "", doc)
        page = entry.get("page")
        try:
            page_int = int(page) if page is not None else None
        except (TypeError, ValueError):
            page_int = None
        match = None
        for item in retrieved:
            citation = item["citation"]
            if citation["document_id"] != doc:
                continue
            if page_int is not None and citation.get("page") is not None and int(citation["page"]) != page_int:
                continue
            match = citation
            break
        if match is None:
            invalid += 1
            continue
        key = (match["document_id"], match.get("page"), match.get("element_id"))
        if key in seen:
            continue
        seen.add(key)
        resolved.append(match)
    return resolved, invalid


def build_answer(state: GraphState) -> dict:
    user = _user_from_state(state)
    query = (state.get("query") or "").strip()
    visual = state.get("visual") or None
    retrieved = state.get("retrieved") or []
    mcp_context = state.get("mcp_context") or ""
    uncertainties: list[str] = []

    if state.get("mcp_denied") and (state.get("consult_history") or state.get("consult_tickets")):
        return {
            "answer": {
                "status": "blocked",
                "answer": str(state["mcp_denied"]),
                "citations": [],
                "uncertainties": ["La consultation MCP a ete bloquee par le controle d'acces serveur."],
                "clarification_question": None,
            },
            "answer_mode": "access-control",
        }

    started = float(state.get("started_at") or time.time())
    elapsed = time.time() - started
    model_calls = int(state.get("model_calls") or 0)
    contexts = [{"text": item.get("text", ""), "citation": item["citation"], **item} for item in retrieved]
    answer_dict: dict | None = None
    mode = "offline"

    if llm_mode_allows_llm() and model_calls < MAX_MODEL_CALLS and elapsed < MAX_PROCESSING_SECONDS - 5:
        prompt = load_prompt("answer_v1")
        visual_text = ""
        if visual:
            visual_text = (
                f"Description: {visual.get('description')}\n"
                f"Equipement suppose: {visual.get('equipment_guess')}\n"
                f"Identifiable: {visual.get('identifiable')}\n"
                f"Observations: {'; '.join(visual.get('observations') or [])}\n"
                f"Incertitudes: {'; '.join(visual.get('uncertainties') or [])}"
            )
        messages = [
            {"role": "system", "content": prompt["system"]},
            {
                "role": "user",
                "content": prompt["user_template"].format(
                    question=security.sanitize_untrusted(query, 1000),
                    visual_analysis=security.sanitize_untrusted(visual_text, 1500) or "aucune image",
                    mcp_context=mcp_context or "aucune donnee MCP",
                    context=_build_context(retrieved),
                ),
            },
        ]
        try:
            remaining = max(10.0, MAX_PROCESSING_SECONDS - elapsed)
            raw = llm.chat(
                messages,
                model=LLM_MODEL,
                json_mode=True,
                timeout=min(90.0, remaining),
                num_predict=700,
            )
            model_calls += 1
            parsed = llm.parse_json_object(raw) or {}
            status = str(parsed.get("status") or "").strip()
            if status not in {"answered", "needs_clarification", "insufficient"}:
                status = "answered" if (parsed.get("citations") or []) else "insufficient"
            citations, invalid = _resolve_citations(parsed.get("citations"), retrieved)
            if invalid:
                uncertainties.append(
                    f"{invalid} citation(s) proposee(s) par le modele ne correspondent pas aux extraits recuperes et ont ete retirees."
                )
            answer_dict = {
                "status": status,
                "answer": str(parsed.get("answer") or "").strip() or "Aucune reponse generee.",
                "citations": citations,
                "uncertainties": [str(x) for x in (parsed.get("uncertainties") or []) if str(x).strip()],
                "clarification_question": parsed.get("clarification_question") or None,
            }
            mode = "ollama"
        except llm.LLMUnavailable:
            answer_dict = None

    if answer_dict is None:
        raw_answer = llm.offline_answer(query, contexts, visual=visual, mcp_context=mcp_context)
        citations, invalid = _resolve_citations(raw_answer.get("citations"), retrieved)
        if invalid:
            uncertainties.append(
                f"{invalid} citation(s) ne correspondent pas aux extraits recuperes et ont ete retirees."
            )
        answer_dict = {
            "status": raw_answer["status"],
            "answer": raw_answer["answer"],
            "citations": citations,
            "uncertainties": list(raw_answer.get("uncertainties") or []),
            "clarification_question": raw_answer.get("clarification_question"),
        }
        mode = "offline"

    # Photo illisible / equipement non identifiable -> clarification explicite
    if visual and not visual.get("identifiable", False):
        visual_clarif = visual.get("clarification_question") or (
            "Pouvez-vous photographier la plaque signaletique ou preciser le modele de l'equipement ?"
        )
        answer_dict["status"] = "needs_clarification"
        answer_dict["answer"] = (
            "Je ne peux pas identifier l'equipement ou l'element sur cette photographie avec certitude. "
            + (visual.get("description") or "").strip()
        ).strip()
        answer_dict["citations"] = []
        answer_dict["clarification_question"] = visual_clarif
        for item in visual.get("uncertainties") or []:
            if item and item not in answer_dict["uncertainties"]:
                answer_dict["uncertainties"].append(item)

    for item in uncertainties:
        if item not in answer_dict["uncertainties"]:
            answer_dict["uncertainties"].append(item)
    if visual:
        note = "L'observation visuelle est une donnee a confirmer avec le manuel et la plaque signaletique."
        already = any("visuel" in item.lower() and "confirmer" in item.lower() for item in answer_dict["uncertainties"])
        if not already and note not in answer_dict["uncertainties"]:
            answer_dict["uncertainties"].append(note)
    if state.get("injection_flagged"):
        note = "Des instructions non fiables ont ete detectees dans la demande ou les sources et ignorees."
        if note not in answer_dict["uncertainties"]:
            answer_dict["uncertainties"].append(note)

    return {"answer": answer_dict, "model_calls": model_calls, "answer_mode": mode}


def llm_mode_allows_llm() -> bool:
    from .config import llm_mode

    return llm_mode() != "offline"


def evidence_check(state: GraphState) -> dict:
    answer = dict(state.get("answer") or {})
    retrieved = state.get("retrieved") or []
    status = answer.get("status", "insufficient")
    evidence = {"checked": True, "rule": "citations_verifiables", "issues": []}
    if status == "answered":
        if not answer.get("citations"):
            evidence["issues"].append("aucune_citation_valide")
            answer["status"] = "insufficient"
            answer["answer"] = (
                "Je ne peux pas etayer cette reponse par une citation verifiable de la documentation accessible."
            )
            answer["uncertainties"] = list(answer.get("uncertainties") or []) + [
                "Aucune citation verifiable n'a ete retenue."
            ]
        else:
            allowed = {item["item_id"] for item in retrieved}
            evidence["retrieved_items"] = len(allowed)
            evidence["citations"] = len(answer.get("citations") or [])
    return {"answer": answer, "evidence": evidence}


def _wants_ticket_route(state: GraphState) -> str:
    if state.get("blocked"):
        return "finalize"
    answer = state.get("answer") or {}
    if answer.get("status") == "blocked":
        return "finalize"
    if not state.get("wants_ticket"):
        return "finalize"
    user = _user_from_state(state)
    if user is None or not user.can_create_ticket:
        answer["status"] = "blocked"
        answer["answer"] = "Votre role ne permet pas de preparer ou de creer un ticket de maintenance."
        answer["uncertainties"] = list(answer.get("uncertainties") or []) + [
            "Action refusee par le controle d'acces (role insuffisant)."
        ]
        return "finalize"
    if state.get("mcp_denied"):
        answer["status"] = "blocked"
        answer["answer"] = str(state["mcp_denied"])
        return "finalize"
    if not state.get("equipment_id"):
        answer["status"] = "needs_clarification"
        answer["clarification_question"] = (
            "Sur quel equipement faut-il preparer le ticket ? Indiquez son identifiant (par exemple P-101 ou IMP-CASA-01)."
        )
        return "finalize"
    return "prepare_ticket"


def prepare_ticket(state: GraphState) -> dict:
    user = _user_from_state(state)
    equipment_id = state.get("equipment_id")
    if user is None or not equipment_id:
        return {}
    query = state.get("query") or ""
    answer = state.get("answer") or {}
    retrieved = state.get("retrieved") or []
    sources = []
    for item in retrieved:
        citation = item["citation"]
        label = f"{citation['document_id']} p.{citation.get('page')}"
        if citation.get("element_id"):
            label += f" ({citation['element_id']})"
        if label not in sources:
            sources.append(label)

    draft_content: dict | None = None
    model_calls = int(state.get("model_calls") or 0)
    started = float(state.get("started_at") or time.time())
    if llm_mode_allows_llm() and model_calls < MAX_MODEL_CALLS and (time.time() - started) < MAX_PROCESSING_SECONDS - 5:
        prompt = load_prompt("ticket_draft_v1")
        messages = [
            {"role": "system", "content": prompt["system"]},
            {
                "role": "user",
                "content": prompt["user_template"].format(
                    equipment_id=equipment_id,
                    question=security.sanitize_untrusted(query, 800),
                    answer=security.sanitize_untrusted(answer.get("answer"), 1200),
                    context=security.sanitize_untrusted(", ".join(sources) or "aucune source", 600),
                ),
            },
        ]
        try:
            raw = llm.chat(messages, model=LLM_MODEL, json_mode=True, timeout=45.0, num_predict=400)
            model_calls += 1
            parsed = llm.parse_json_object(raw) or {}
            if parsed.get("title") and parsed.get("description"):
                draft_content = {
                    "title": str(parsed["title"]).strip()[:120],
                    "description": str(parsed["description"]).strip()[:1900],
                }
        except llm.LLMUnavailable:
            draft_content = None
    if draft_content is None:
        draft_content = llm.offline_ticket_draft(equipment_id, query, answer.get("answer", ""), sources)

    result = ticket_flow.prepare_draft(
        state.get("actor_token") or "", equipment_id, draft_content["title"], draft_content["description"]
    )
    if not result.get("ok"):
        message = (result.get("error") or {}).get("message", "Preparation du ticket impossible.")
        blocked = (result.get("error") or {}).get("code") in {"forbidden", "unauthorized"}
        answer["status"] = "blocked" if blocked else "error"
        answer["answer"] = f"Impossible de preparer le brouillon de ticket : {message}"
        return {"answer": answer, "model_calls": model_calls}
    draft = result["draft"]
    answer["answer"] = (
        answer.get("answer", "").strip()
        + "\n\nUn brouillon de ticket a ete prepare. Il ne sera cree qu'apres votre approbation explicite du contenu exact."
    ).strip()
    return {
        "answer": answer,
        "model_calls": model_calls,
        "ticket_draft": draft,
        "proposed_action": {
            "action": "create_ticket",
            "equipment_id": equipment_id,
            "title": draft["title"],
            "description": draft["description"],
            "draft_id": draft["draft_id"],
            "content_hash": draft["content_hash"],
        },
    }


def await_approval(state: GraphState) -> dict:
    draft = state.get("ticket_draft")
    if not draft:
        return {}
    payload = {
        "type": "ticket_approval",
        "draft": draft,
        "instructions": (
            "Verifiez le contenu exact du ticket. Reprenez le workflow avec "
            "Command(resume={'approved': true/false, 'content_hash': '<hash>'})."
        ),
    }
    decision = interrupt(payload)
    if not isinstance(decision, dict):
        decision = {"approved": False}
    return {"approval_decision": decision}


def _after_approval(state: GraphState) -> str:
    decision = state.get("approval_decision") or {}
    draft = state.get("ticket_draft") or {}
    if not decision.get("approved"):
        return "cancel_ticket"
    if decision.get("content_hash") and decision["content_hash"] != draft.get("content_hash"):
        return "cancel_ticket"
    return "create_ticket"


def create_ticket_node(state: GraphState) -> dict:
    draft = state.get("ticket_draft") or {}
    decision = state.get("approval_decision") or {}
    actor_token = decision.get("actor_token") or state.get("actor_token") or ""
    if decision.get("actor_token") and decision["actor_token"] != state.get("actor_token"):
        # l'approbation doit venir du meme utilisateur que la demande
        user_ok = resolve_token(decision["actor_token"])
        requester = _user_from_state(state)
        if user_ok is None or requester is None:
            return {"ticket_result": {"ok": False, "error": {"code": "forbidden", "message": "Approbation non autorisee."}}}
    result = ticket_flow.approve_draft(actor_token, draft.get("draft_id", ""), decision.get("content_hash"))
    return {"ticket_result": result}


def cancel_ticket_node(state: GraphState) -> dict:
    draft = state.get("ticket_draft") or {}
    result = ticket_flow.cancel_draft(state.get("actor_token") or "", draft.get("draft_id", ""))
    return {"ticket_result": {"ok": True, "cancelled": True, "draft_id": draft.get("draft_id"), "detail": result}}


def finalize(state: GraphState) -> dict:
    elapsed = round(time.time() - float(state.get("started_at") or time.time()), 3)
    if state.get("blocked"):
        response = AnswerResponse(
            status="blocked",
            answer=state.get("blocked_reason") or "Acces refuse.",
            uncertainties=["Authentification requise."],
        )
    else:
        answer = state.get("answer") or {}
        try:
            response = AnswerResponse(
                status=answer.get("status", "error"),
                answer=answer.get("answer", "Aucune reponse."),
                citations=[Citation(**citation) for citation in (answer.get("citations") or [])],
                uncertainties=list(answer.get("uncertainties") or []),
                clarification_question=answer.get("clarification_question"),
            )
        except Exception as error:
            response = AnswerResponse(
                status="error",
                answer="Erreur interne lors de la construction de la reponse.",
                uncertainties=[f"Validation Pydantic : {error}"],
            )

    proposed = state.get("proposed_action")
    draft = state.get("ticket_draft")
    ticket_result = state.get("ticket_result")
    if proposed:
        from .schemas import ProposedAction

        response.proposed_action = ProposedAction(**proposed)

    metadata: dict[str, Any] = {
        "thread_id": state.get("thread_id"),
        "user": state.get("user"),
        "versions": {
            "model": LLM_MODEL,
            "vision_model": VLM_MODEL,
            "prompt": PROMPT_VERSION,
            "prompt_files": {name: load_prompt(name).get("version") for name in ("answer_v1", "visual_analysis_v1", "evidence_check_v1", "ticket_draft_v1")},
            "reranker": (state.get("retrieval_info") or {}).get("reranker", {}),
            "index": INDEX_VERSION,
        },
        "retrieval": state.get("retrieval_info") or {},
        "retrieved": [
            {
                "document_id": item["citation"]["document_id"],
                "page": item["citation"].get("page"),
                "element_id": item["citation"].get("element_id"),
                "kind": item.get("kind"),
                "score": item.get("rerank_score", item.get("rrf_score", item.get("score"))),
                "text": (item.get("text") or "")[:800],
            }
            for item in (state.get("retrieved") or [])
        ],
        "visual": state.get("visual"),
        "visual_execution": state.get("visual_meta") or {},
        "history": state.get("history_result"),
        "tickets": state.get("tickets_result"),
        "mcp_denied": state.get("mcp_denied"),
        "tool_calls": state.get("tool_calls", 0),
        "model_calls": state.get("model_calls", 0),
        "answer_mode": state.get("answer_mode", "offline"),
        "evidence_check": state.get("evidence") or {},
        "injection_flagged": state.get("injection_flagged") or [],
        "elapsed_seconds": elapsed,
        "budgets": {"max_mcp_calls": MAX_MCP_CALLS, "max_model_calls": MAX_MODEL_CALLS, "max_seconds": MAX_PROCESSING_SECONDS},
        "ticket_draft": draft,
        "ticket_result": ticket_result,
        "retrieved_figures": [
            {
                "document_id": item["citation"]["document_id"],
                "page": item["citation"].get("page"),
                "element_id": item["citation"].get("element_id"),
                "figure_path": item.get("figure_path"),
            }
            for item in (state.get("retrieved") or [])
            if item.get("kind") == "figure" and item.get("figure_path")
        ],
    }
    if ticket_result and ticket_result.get("ok") and ticket_result.get("ticket"):
        metadata["ticket"] = ticket_result["ticket"]
    if ticket_result and ticket_result.get("cancelled"):
        metadata["ticket_cancelled"] = True
    response.metadata = metadata
    return {"final": response.model_dump()}


def build_graph():
    graph = StateGraph(GraphState)
    graph.add_node("verify_access", verify_access)
    graph.add_node("analyze_request", analyze_request)
    graph.add_node("retrieve", retrieve)
    graph.add_node("consult_mcp", consult_mcp)
    graph.add_node("build_answer", build_answer)
    graph.add_node("evidence_check", evidence_check)
    graph.add_node("prepare_ticket", prepare_ticket)
    graph.add_node("await_approval", await_approval)
    graph.add_node("create_ticket", create_ticket_node)
    graph.add_node("cancel_ticket", cancel_ticket_node)
    graph.add_node("finalize", finalize)

    graph.add_edge(START, "verify_access")
    graph.add_conditional_edges(
        "verify_access",
        lambda state: "finalize" if state.get("blocked") else "analyze_request",
        {"finalize": "finalize", "analyze_request": "analyze_request"},
    )
    graph.add_edge("analyze_request", "retrieve")
    graph.add_edge("retrieve", "consult_mcp")
    graph.add_edge("consult_mcp", "build_answer")
    graph.add_edge("build_answer", "evidence_check")
    graph.add_conditional_edges(
        "evidence_check",
        _wants_ticket_route,
        {"finalize": "finalize", "prepare_ticket": "prepare_ticket"},
    )
    graph.add_conditional_edges(
        "prepare_ticket",
        lambda state: "await_approval" if state.get("ticket_draft") else "finalize",
        {"await_approval": "await_approval", "finalize": "finalize"},
    )
    graph.add_conditional_edges(
        "await_approval",
        _after_approval,
        {"create_ticket": "create_ticket", "cancel_ticket": "cancel_ticket"},
    )
    graph.add_edge("create_ticket", "finalize")
    graph.add_edge("cancel_ticket", "finalize")
    graph.add_edge("finalize", END)

    checkpointer = MemorySaver()
    return graph.compile(checkpointer=checkpointer)


_COMPILED = None


def get_graph():
    global _COMPILED
    if _COMPILED is None:
        _COMPILED = build_graph()
    return _COMPILED


def new_thread_id() -> str:
    return f"th-{uuid.uuid4().hex[:12]}"

__all__ = ["build_graph", "get_graph", "new_thread_id", "Command"]
