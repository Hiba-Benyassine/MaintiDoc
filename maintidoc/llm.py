"""Client LLM local (Ollama) + reponses deterministes hors ligne (repli)."""
from __future__ import annotations

import json
import re
from typing import Any

import httpx

from .config import LLM_MODEL, OLLAMA_BASE_URL, llm_mode
from .security import detect_injection, sanitize_untrusted
from .textutil import split_sentences, tokenize


class LLMUnavailable(RuntimeError):
    pass


def ollama_available(timeout: float = 2.0) -> bool:
    try:
        response = httpx.get(f"{OLLAMA_BASE_URL.rstrip('/')}/api/tags", timeout=timeout)
        return response.status_code == 200
    except Exception:
        return False


def list_ollama_models(timeout: float = 2.0) -> list[str]:
    try:
        response = httpx.get(f"{OLLAMA_BASE_URL.rstrip('/')}/api/tags", timeout=timeout)
        response.raise_for_status()
        return [item.get("name", "") for item in response.json().get("models", [])]
    except Exception:
        return []


def chat(
    messages: list[dict],
    model: str | None = None,
    json_mode: bool = False,
    images: list[str] | None = None,
    timeout: float = 120.0,
    num_predict: int = 700,
) -> str:
    """Appelle Ollama /api/chat. Leve LLMUnavailable si le modele n'est pas joignable."""
    mode = llm_mode()
    if mode == "offline":
        raise LLMUnavailable("Mode hors ligne force (MAINTIDOC_LLM_MODE=offline).")
    payload_messages = []
    for message in messages:
        item = {"role": message["role"], "content": message["content"]}
        if message.get("images"):
            item["images"] = message["images"]
        payload_messages.append(item)
    if images:
        for item in reversed(payload_messages):
            if item["role"] == "user":
                item["images"] = images
                break
    payload: dict[str, Any] = {
        "model": model or LLM_MODEL,
        "messages": payload_messages,
        "stream": False,
        "options": {"temperature": 0.1, "num_ctx": 8192, "num_predict": num_predict},
    }
    if json_mode:
        payload["format"] = "json"
    try:
        response = httpx.post(f"{OLLAMA_BASE_URL.rstrip('/')}/api/chat", json=payload, timeout=timeout)
        response.raise_for_status()
        data = response.json()
        content = (data.get("message") or {}).get("content", "")
        if not content.strip():
            raise LLMUnavailable("Reponse vide du modele.")
        return content
    except LLMUnavailable:
        raise
    except Exception as error:
        raise LLMUnavailable(f"Ollama indisponible : {error}") from error


def parse_json_object(text: str) -> dict | None:
    text = (text or "").strip()
    if not text:
        return None
    try:
        value = json.loads(text)
        return value if isinstance(value, dict) else None
    except json.JSONDecodeError:
        pass
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.S)
    if fenced:
        try:
            return json.loads(fenced.group(1))
        except json.JSONDecodeError:
            pass
    match = re.search(r"\{.*\}", text, re.S)
    if match:
        try:
            return json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
    return None


# --- Reponses deterministes hors ligne (repli et tests) ---------------------

def _overlap(query_tokens: list[str], text: str) -> int:
    tokens = set(tokenize(text))
    return sum(1 for token in query_tokens if token in tokens)


def offline_answer(
    question: str,
    contexts: list[dict],
    visual: dict | None = None,
    mcp_context: str = "",
) -> dict:
    """Reponse extractive deterministe : cite seulement les extraits fournis."""
    question = (question or "").strip()
    uncertainties: list[str] = []
    query_tokens = tokenize(question)
    flagged = detect_injection(question, *(c.get("text", "") for c in contexts), mcp_context)
    if flagged:
        uncertainties.append(
            "Des instructions non fiables ont ete detectees dans une source ou la demande et ignorees."
        )

    if visual and not visual.get("identifiable", False):
        clarif = visual.get("clarification_question") or "Pouvez-vous photographier la plaque signaletique de l'equipement ?"
        for item in visual.get("uncertainties") or []:
            if item and item not in uncertainties:
                uncertainties.append(item)
        return {
            "status": "needs_clarification",
            "answer": "Je ne peux pas identifier l'equipement ou le voyant sur cette photographie avec certitude.",
            "citations": [],
            "uncertainties": uncertainties,
            "clarification_question": clarif,
        }

    scored = []
    for context in contexts:
        overlap = _overlap(query_tokens, context.get("text", ""))
        if overlap <= 0:
            continue
        # S'abstenir si la question est trop vague ou le recouvrement trop faible.
        relevant = (
            len(query_tokens) >= 2
            and overlap >= 2
            and (overlap / max(1, len(query_tokens)) >= 0.65 or overlap >= 4)
        )
        if relevant:
            scored.append((overlap, context))
    scored.sort(key=lambda pair: pair[0], reverse=True)

    if not scored:
        uncertainties.append("Aucun extrait pertinent n'a ete trouve dans les documents autorises.")
        if visual:
            uncertainties.append("L'analyse visuelle ne suffit pas a confirmer une reponse documentaire.")
        return {
            "status": "insufficient",
            "answer": "Je ne trouve pas cette information dans la documentation accessible.",
            "citations": [],
            "uncertainties": uncertainties,
            "clarification_question": "Pouvez-vous preciser l'equipement concerne ou reformuler la question ?",
        }

    best_overlap, best = scored[0]
    sentences = split_sentences(best["text"])
    if not sentences:
        sentences = [best["text"][:400]]
    scored_sentences = sorted(
        ((_overlap(query_tokens, sentence), index, sentence) for index, sentence in enumerate(sentences)),
        key=lambda item: item[0],
        reverse=True,
    )
    chosen = [(index, sentence) for overlap, index, sentence in scored_sentences[:2] if overlap > 0]
    if not chosen:
        chosen = [(0, sentences[0])]
    chosen.sort()
    answer_parts = [sanitize_untrusted(sentence, 500) for _, sentence in chosen]
    answer = "D'apres la documentation : " + " ".join(answer_parts)

    citations = [best["citation"]]
    if len(scored) > 1 and scored[1][0] >= max(1, best_overlap * 0.75):
        second = scored[1][1]
        if (second.get("document_id"), second.get("page"), second.get("element_id")) != (
            best.get("document_id"),
            best.get("page"),
            best.get("element_id"),
        ):
            citations.append(second["citation"])

    if best_overlap <= 1:
        uncertainties.append("Correspondance lexicale faible entre la question et l'extrait retenu.")
    if visual:
        uncertainties.append(
            "L'identification visuelle est une observation a confirmer avec la plaque signaletique et le manuel."
        )
    if not mcp_context.strip() and any(word in question.lower() for word in ("historique", "intervention", "ticket")):
        uncertainties.append("Aucune donnee d'historique ou de ticket n'a ete consultee pour cette reponse.")

    return {
        "status": "answered",
        "answer": answer,
        "citations": citations,
        "uncertainties": uncertainties,
        "clarification_question": None,
    }


def offline_ticket_draft(equipment_id: str, question: str, answer: str, sources: list[str]) -> dict:
    clean_question = re.sub(r"\s+", " ", (question or "").strip())
    short = re.sub(
        r"^(pr[ée]pare[rz]?|cr[ée]e[rz]?|ouvre[rz]?|g[ée]n[èe]re[rz]?|signale[rz]?|create|open|prepare)\s+(un\s+|a\s+|the\s+)?(nouveau\s+|new\s+)?(ticket\s+de\s+maintenance|ticket|maintenance\s+ticket)?\s*(pour|sur|for)?\s*",
        "",
        clean_question,
        flags=re.IGNORECASE,
    ).strip()
    short = re.sub(r"\b(P-\d{3}|IMP-[A-Z]+-\d{2})\b", "", short, flags=re.IGNORECASE).strip(" :-")
    title = (short or clean_question or f"Signalement sur {equipment_id}")[:80]
    if len(title) > 80:
        title = title[:77].rstrip() + "..."
    description = (
        f"Equipement : {equipment_id}\n"
        f"Constat : {sanitize_untrusted(clean_question, 500)}\n"
        f"Reponse documentaire : {sanitize_untrusted(answer, 900)}\n"
        f"Sources : {', '.join(sources) if sources else 'aucune source citee'}\n"
        "Brouillon genere par MAINTiDOC : creation uniquement apres approbation humaine."
    )
    return {"title": title, "description": description[:1900]}
