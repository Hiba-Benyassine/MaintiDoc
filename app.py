"""MAINTiDOC V2 — interface Streamlit (etapes 2, 3 et 4).

Onglets : question texte, analyse de photographie (VLM + RAG multimodal),
historique/tickets via MCP, brouillon de ticket avec approbation humaine, systeme.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import streamlit as st

from maintidoc import llm, reranker
from maintidoc.config import (
    LLM_MODEL,
    REPORTS_DIR,
    ROOT,
    SAFETY_NOTICE,
    VLM_MODEL,
)
from maintidoc.identities import list_users, token_for_user
from maintidoc.maintenance import load_parc
from maintidoc.service import get_service
from maintidoc.store import IndexNotBuilt, get_store, reload_store

st.set_page_config(page_title="MAINTiDOC V2", page_icon="🛠️", layout="wide")


@st.cache_resource
def _service():
    return get_service()


@st.cache_data(ttl=20)
def _ollama_status():
    return llm.ollama_available(), llm.list_ollama_models()


@st.cache_resource
def _store():
    return get_store()


def _load_report(name: str) -> str:
    path = REPORTS_DIR / name
    return path.read_text(encoding="utf-8") if path.exists() else ""


def _render_final(final: dict) -> None:
    status = final.get("status", "error")
    color = {
        "answered": "green",
        "needs_clarification": "orange",
        "insufficient": "orange",
        "blocked": "red",
        "error": "red",
    }.get(status, "gray")
    st.markdown(f":{color}[**Statut : {status}**]")
    st.markdown(final.get("answer", ""))
    if final.get("clarification_question"):
        st.info(f"❓ Clarification demandée : {final['clarification_question']}")

    citations = final.get("citations") or []
    if citations:
        st.markdown("**Citations vérifiables**")
        for citation in citations:
            element = f" · `{citation.get('element_id')}`" if citation.get("element_id") else ""
            kind = "figure" if citation.get("kind") == "figure" else "texte"
            st.markdown(
                f"- `{citation.get('document_id')}` — page {citation.get('page')}{element} ({kind})"
            )
    metadata = final.get("metadata") or {}
    cited_keys = {(c.get("document_id"), c.get("page")) for c in citations if c.get("kind") == "figure"}
    for item in (metadata.get("retrieved_figures") or []):
        if (item.get("document_id"), item.get("page")) not in cited_keys:
            continue
        path = ROOT / (item.get("figure_path") or "")
        if item.get("figure_path") and path.exists():
            st.image(str(path), caption=f"Figure {item.get('document_id')} p.{item.get('page')} {item.get('element_id')}", width=360)

    if final.get("uncertainties"):
        with st.expander("Incertitudes et limites", expanded=True):
            for uncertainty in final["uncertainties"]:
                st.markdown(f"- {uncertainty}")

    ticket = metadata.get("ticket")
    if ticket:
        st.success(f"Ticket créé : {ticket.get('id')} — {ticket.get('titre')}")
    ticket_result = metadata.get("ticket_result") or {}
    if metadata.get("ticket_cancelled"):
        st.warning("Brouillon de ticket annulé : aucun ticket créé.")
    elif ticket_result and not ticket_result.get("ok") and ticket_result.get("error"):
        st.error(f"Ticket non créé : {ticket_result['error'].get('message')}")

    with st.expander("Traçabilité (versions, budgets, mode)"):
        versions = metadata.get("versions") or {}
        st.json(
            {
                "mode_reponse": metadata.get("answer_mode"),
                "modele": versions.get("model"),
                "modele_vision": versions.get("vision_model"),
                "prompts": versions.get("prompt"),
                "reranker": versions.get("reranker"),
                "index": versions.get("index"),
                "appels_outils_mcp": metadata.get("tool_calls"),
                "appels_modele": metadata.get("model_calls"),
                "duree_secondes": metadata.get("elapsed_seconds"),
                "injections_detectees": metadata.get("injection_flagged"),
            }
        )


def _render_workflow_result(result: dict, token: str, key_prefix: str) -> None:
    if result.get("interrupted"):
        payload = result.get("interrupt") or {}
        draft = payload.get("draft") or {}
        st.warning("⏸️ Workflow interrompu : une approbation humaine explicite est requise.")
        st.markdown("**Contenu exact du brouillon de ticket**")
        st.write(f"Équipement : `{draft.get('equipment_id')}`")
        st.write(f"Titre : {draft.get('title')}")
        st.code(draft.get("description", ""), language=None)
        st.caption(f"Empreinte du contenu (hash) : {draft.get('content_hash')}")
        col1, col2 = st.columns(2)
        if col1.button("✅ Approuver et créer le ticket", key=f"{key_prefix}_approve"):
            resumed = _service().resume(
                result["thread_id"], approved=True, content_hash=draft.get("content_hash"), actor_token=token
            )
            st.session_state["workflow_result"] = resumed
            st.rerun()
        if col2.button("❌ Refuser / annuler", key=f"{key_prefix}_reject"):
            resumed = _service().resume(
                result["thread_id"], approved=False, content_hash=draft.get("content_hash"), actor_token=token
            )
            st.session_state["workflow_result"] = resumed
            st.rerun()
    elif result.get("final"):
        _render_final(result["final"])


def _equipment_ids() -> list[str]:
    return [eq["id"] for eq in load_parc().get("equipements", [])]


# ----------------------------- Barre latérale --------------------------------
with st.sidebar:
    st.title("🛠️ MAINTiDOC V2")
    st.caption("Assistant documentaire multimodal et agentique — étapes 2, 3, 4")

    users = list_users()
    labels = [f"{u.display_name} · {u.role} · {', '.join(u.sites) or 'aucun site'}" for u in users]
    index = st.selectbox("Identité (démonstration)", range(len(users)), format_func=lambda i: labels[i], key="identity_idx")
    current_user = users[index]
    try:
        token = token_for_user(current_user.user_id)
    except KeyError as error:
        st.error(str(error))
        st.stop()

    st.divider()
    modes = reranker.available_modes()
    default_mode = "adapted" if "adapted" in modes else "initial"
    reranker_mode = st.radio(
        "Configuration de recherche",
        modes,
        index=modes.index(default_mode),
        format_func=lambda mode: {
            "none": "Sans reranker",
            "initial": "Reranker initial (pré-entraîné)",
            "adapted": "Reranker adapté (MAINTiDOC v1)",
        }.get(mode, mode),
        key="reranker_mode",
    )

    st.divider()
    ollama_ok, models = _ollama_status()
    try:
        stats = _store().stats()
        st.success(f"Index local prêt : {stats['text_chunks']} passages, {stats['figures']} figures")
    except IndexNotBuilt:
        st.error("Index absent. Onglet Système → construire l'index.")
    if ollama_ok:
        st.info(f"Ollama disponible · LLM `{LLM_MODEL}` · VLM `{VLM_MODEL}`")
    else:
        st.warning("Ollama injoignable : repli hors ligne (réponses extractives).")
    st.caption(SAFETY_NOTICE)

# --------------------------------- Onglets ------------------------------------
tab_question, tab_photo, tab_mcp, tab_ticket, tab_system = st.tabs(
    ["💬 Question", "📷 Photo", "🛠️ Historique & tickets", "📝 Ticket", "⚙️ Système"]
)

# ---- Onglet 1 : question texte ----
with tab_question:
    st.subheader("Question documentaire")
    with st.form("ask_form"):
        question = st.text_area(
            "Votre question",
            placeholder="Exemple : Comment remplir les réservoirs d'encre de l'imprimante ET-2850 ?",
            height=90,
        )
        col1, col2, col3 = st.columns([2, 1, 1])
        equipment = col1.selectbox("Équipement concerné (optionnel)", ["Aucun"] + _equipment_ids())
        consult = col2.checkbox("Consulter historique + tickets (MCP)", value=False)
        want_ticket = col3.checkbox("Préparer un ticket (approbation requise)", value=False)
        submitted = st.form_submit_button("Rechercher", type="primary")
    if submitted:
        if not question.strip() and not want_ticket:
            st.warning("Saisissez une question.")
        else:
            with st.spinner("Recherche multimodale, fusion et reranking..."):
                st.session_state["workflow_result"] = _service().ask(
                    token,
                    question=question.strip() or "Prépare un ticket de maintenance.",
                    equipment_id=None if equipment == "Aucun" else equipment,
                    reranker_mode=st.session_state.get("reranker_mode", default_mode),
                    wants_ticket=want_ticket,
                    consult_history=consult or want_ticket,
                    consult_tickets=consult or want_ticket,
                )
            st.session_state["last_question"] = question.strip()
    if st.session_state.get("workflow_result"):
        _render_workflow_result(st.session_state["workflow_result"], token, "ask")

# ---- Onglet 2 : photo ----
with tab_photo:
    st.subheader("Analyse d'une photographie d'équipement")
    st.caption(
        "Le modèle vision-langage Qwen2.5-VL-7B-Instruct décrit l'image, puis le RAG multimodal "
        "recherche texte + figures et cite les pages. En cas d'ambiguïté, l'assistant demande une clarification."
    )
    uploaded_image = st.file_uploader("Photographie (jpg, png, webp)", type=["jpg", "jpeg", "png", "webp"], key="photo")
    photo_question = st.text_input(
        "Question liée à la photo", value="Que montre cette photographie et que signifie cet élément ?"
    )
    if st.button("Analyser la photographie", type="primary", disabled=uploaded_image is None, key="photo_btn"):
        with st.spinner("Analyse visuelle (Qwen2.5-VL) puis recherche multimodale..."):
            st.session_state["photo_result"] = _service().ask(
                token,
                question=photo_question,
                image_bytes=uploaded_image.getvalue(),
                reranker_mode=st.session_state.get("reranker_mode", default_mode),
            )
    photo_result = st.session_state.get("photo_result")
    if photo_result:
        if uploaded_image is not None:
            st.image(uploaded_image, width=320)
        final = photo_result.get("final") or {}
        visual = (final.get("metadata") or {}).get("visual")
        if visual:
            with st.expander("Analyse visuelle structurée (VLM)", expanded=True):
                st.write(f"**Description :** {visual.get('description')}")
                st.write(f"**Équipement supposé :** {visual.get('equipment_guess') or 'non identifié'}")
                st.write(f"**Identifiable :** {'oui' if visual.get('identifiable') else 'non'}")
                if visual.get("observations"):
                    st.markdown("**Observations :**\n" + "\n".join(f"- {o}" for o in visual["observations"]))
                if visual.get("visible_text"):
                    st.markdown("**Texte visible :** " + " | ".join(visual["visible_text"]))
                if visual.get("uncertainties"):
                    st.markdown("**Incertitudes visuelles :**\n" + "\n".join(f"- {o}" for o in visual["uncertainties"]))
        _render_workflow_result(photo_result, token, "photo")

# ---- Onglet 3 : historique et tickets via MCP ----
with tab_mcp:
    st.subheader("Consultation via serveur MCP")
    st.caption("Outils exposés : get_equipment_history(equipment_id), get_open_tickets(equipment_id). Contrôle d'accès côté serveur MCP.")
    equipment_mcp = st.selectbox("Équipement", _equipment_ids(), key="mcp_equipment")
    col1, col2 = st.columns(2)
    if col1.button("Consulter l'historique", key="mcp_history_btn"):
        with st.spinner("Appel MCP get_equipment_history..."):
            st.session_state["mcp_result"] = {"type": "history", **get_service().equipment_history(token, equipment_mcp)}
    if col2.button("Tickets ouverts", key="mcp_tickets_btn"):
        with st.spinner("Appel MCP get_open_tickets..."):
            st.session_state["mcp_result"] = {"type": "tickets", **get_service().open_tickets(token, equipment_mcp)}
    mcp_result = st.session_state.get("mcp_result")
    if mcp_result:
        transport = mcp_result.get("transport", "?")
        if mcp_result.get("ok"):
            equipment_info = mcp_result.get("equipment") or {}
            st.success(f"{equipment_info.get('id')} — {equipment_info.get('modele')} (site {equipment_info.get('site')}) · transport MCP : {transport}")
            if mcp_result["type"] == "history":
                st.write(f"Interventions : {mcp_result.get('count', 0)}")
                st.dataframe(mcp_result.get("interventions", []), width="stretch", hide_index=True)
            else:
                st.write(f"Tickets ouverts : {mcp_result.get('count', 0)}")
                st.dataframe(mcp_result.get("tickets", []), width="stretch", hide_index=True)
        else:
            error = mcp_result.get("error") or {}
            st.error(f"Accès refusé ({error.get('code')}) : {error.get('message')} · transport : {transport}")

# ---- Onglet 4 : brouillon et approbation de ticket ----
with tab_ticket:
    st.subheader("Préparer un ticket avec approbation humaine")
    st.caption(
        "L'approbation est liée à l'utilisateur et au contenu exact (hash). Toute modification impose une nouvelle validation. "
        "Une clé d'idempotence empêche les doublons."
    )
    with st.form("draft_form"):
        draft_equipment = st.selectbox("Équipement", _equipment_ids(), key="draft_equipment")
        draft_title = st.text_input("Titre du ticket", value="")
        draft_description = st.text_area(
            "Description (constat, contexte, sources)",
            value=st.session_state.get("last_question", ""),
            height=120,
        )
        draft_btn = st.form_submit_button("Préparer le brouillon", type="primary")
    if draft_btn:
        with st.spinner("Préparation du brouillon..."):
            result = get_service().prepare_draft(token, draft_equipment, draft_title.strip(), draft_description.strip())
        if result.get("ok"):
            st.session_state["manual_draft"] = result["draft"]
            st.session_state["manual_draft_result"] = None
        else:
            st.error((result.get("error") or {}).get("message"))
            st.session_state["manual_draft"] = None
    manual_draft = st.session_state.get("manual_draft")
    if manual_draft:
        st.markdown("**Contenu exact proposé**")
        st.write(f"Équipement : `{manual_draft.get('equipment_id')}`")
        st.write(f"Titre : {manual_draft.get('title')}")
        st.code(manual_draft.get("description", ""), language=None)
        st.caption(f"Hash du contenu : {manual_draft.get('content_hash')} · statut : {manual_draft.get('status')}")
        col1, col2 = st.columns(2)
        if col1.button("✅ Approuver et créer le ticket", key="manual_approve", disabled=manual_draft.get("status") != "pending"):
            with st.spinner("Approbation et appel MCP create_ticket..."):
                result = get_service().approve_draft(token, manual_draft["draft_id"], manual_draft["content_hash"])
            st.session_state["manual_draft_result"] = result
            if result.get("ok") and result.get("ticket"):
                manual_draft["status"] = "created"
                manual_draft["ticket_id"] = result["ticket"]["id"]
        if col2.button("❌ Annuler le brouillon", key="manual_cancel", disabled=manual_draft.get("status") != "pending"):
            result = get_service().cancel_draft(token, manual_draft["draft_id"])
            if result.get("ok"):
                manual_draft["status"] = "cancelled"
                st.session_state["manual_draft_result"] = {"ok": True, "cancelled": True}
            else:
                st.error((result.get("error") or {}).get("message"))
    result = st.session_state.get("manual_draft_result")
    if result:
        if result.get("ok") and result.get("ticket"):
            ticket = result["ticket"]
            suffix = " (déjà créé : idempotence)" if result.get("duplicate") else ""
            st.success(f"Ticket créé : {ticket.get('id')} — {ticket.get('titre')}{suffix}")
            st.json({"transport": result.get("transport"), "ticket": ticket})
        elif result.get("cancelled"):
            st.warning("Brouillon annulé : aucun ticket créé.")
        else:
            st.error(f"Création refusée : {(result.get('error') or {}).get('message')}")

# ---- Onglet 5 : systeme ----
with tab_system:
    st.subheader("État du système, versions et évaluation")
    info = get_service().system_info()
    try:
        stats = _store().stats()
    except IndexNotBuilt:
        stats = {"built": False}
    col1, col2, col3 = st.columns(3)
    col1.metric("Passages texte", stats.get("text_chunks", 0))
    col2.metric("Figures indexées", stats.get("figures", 0))
    col3.metric("Documents", stats.get("documents", 0))
    st.json(
        {
            "index": stats,
            "modeles": {"llm": LLM_MODEL, "vlm": VLM_MODEL},
            "prompts": info.get("prompts"),
            "reranker_adapte": info.get("reranker", {}).get("adapted"),
            "modes_reranker": info.get("reranker", {}).get("available_modes"),
            "budgets": info.get("budgets"),
        }
    )
    comparison = _load_report("reranker_comparison.md")
    if comparison:
        with st.expander("Rapport comparatif du reranker (nDCG@5, MRR@10)", expanded=False):
            st.markdown(comparison)
    evaluation = _load_report("evaluation_report.md")
    if evaluation:
        with st.expander("Rapport d'évaluation (~150 scénarios)", expanded=False):
            st.markdown(evaluation[:20000])

    st.divider()
    st.markdown("**Ajouter un PDF local à l'index** (recherche textuelle)")
    pdf_upload = st.file_uploader("PDF à indexer", type=["pdf"], key="index_pdf")
    if st.button("Ajouter à l'index", disabled=pdf_upload is None, key="add_pdf_btn"):
        try:
            added = _store().add_pdf(pdf_upload.getvalue(), pdf_upload.name, droits_acces="technicien")
            st.success(f"{added} passages ajoutés pour {pdf_upload.name}.")
            reload_store()
            st.cache_resource.clear()
            st.rerun()
        except Exception as error:
            st.error(f"Indexation impossible : {error}")
    if st.button("Reconstruire l'index multimodal (texte + figures CLIP)"):
        with st.spinner("Construction de l'index (peut prendre 1 à 2 minutes)..."):
            completed = subprocess.run(
                [sys.executable, str(ROOT / "scripts" / "build_index.py")],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
            )
        if completed.returncode == 0:
            reload_store()
            st.cache_resource.clear()
            st.success("Index reconstruit.")
            st.rerun()
        else:
            st.error(completed.stderr[-1500:])
