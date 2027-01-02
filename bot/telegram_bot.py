"""L4.1 : bot Telegram MAINTiDOC (long polling HTTP via httpx, relie a FastAPI).

Commandes : /start /ask /analyze /history /tickets /create_ticket /approve /cancel
L'identite applicative est resolue cote serveur a partir de l'identifiant Telegram lie
(data/identities.json) ; les actions non autorisees sont bloquees par l'API.

Lancement : TELEGRAM_BOT_TOKEN=... API_BASE_URL=http://127.0.0.1:8000 python -m bot.telegram_bot
"""
from __future__ import annotations

import base64
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logging.getLogger("httpx").setLevel(logging.WARNING)
logger = logging.getLogger("maintidoc.telegram")

load_dotenv(Path(__file__).resolve().parents[1] / ".env")

TELEGRAM_API = "https://api.telegram.org"
API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
BOT_TOKEN_ENV = "MAINTIDOC_BOT_TOKEN"
PENDING: dict[int, dict] = {}

HELP = (
    "MAINTiDOC — commandes disponibles :\n"
    "/start — initialiser la session\n"
    "/ask <question> — question documentaire\n"
    "/analyze — envoyer une photographie avec une legende\n"
    "/history <equipement> — historique d'un equipement\n"
    "/tickets <equipement> — tickets ouverts\n"
    "/create_ticket <equipement> <description> — preparer un ticket\n"
    "/approve — approuver le contenu exact affiche\n"
    "/cancel — annuler l'action en attente"
)


class TelegramBot:
    def __init__(self, token: str, api_base: str = API_BASE_URL, shared_token: str | None = None):
        self.token = token
        self.api_base = api_base.rstrip("/")
        self.shared_token = shared_token or os.getenv(BOT_TOKEN_ENV, "")
        self.client = httpx.Client(timeout=40.0)
        self.offset = 0

    # --- Telegram Bot API ---
    def _tg(self, method: str, **kwargs: Any) -> dict:
        response = self.client.post(f"{TELEGRAM_API}/bot{self.token}/{method}", json=kwargs, timeout=60.0)
        response.raise_for_status()
        return response.json()

    def send(self, chat_id: int, text: str) -> None:
        for start in range(0, len(text), 3900):
            self._tg("sendMessage", chat_id=chat_id, text=text[start : start + 3900])

    def download_photo(self, file_id: str) -> bytes:
        file_path = self._tg("getFile", file_id=file_id)["result"]["file_path"]
        response = self.client.get(f"{TELEGRAM_API}/file/bot{self.token}/{file_path}", timeout=60.0)
        response.raise_for_status()
        return response.content

    # --- API MAINTiDOC (identite liee cote serveur) ---
    def _api(self, method: str, path: str, telegram_user_id: int, payload: dict | None = None) -> dict:
        headers = {"X-Telegram-User-Id": str(telegram_user_id), "X-Bot-Token": self.shared_token}
        response = self.client.request(method, f"{self.api_base}{path}", headers=headers, json=payload, timeout=240.0)
        if response.status_code >= 400:
            try:
                detail = response.json().get("detail", response.text)
            except Exception:
                detail = response.text
            return {"ok": False, "error": {"code": str(response.status_code), "message": str(detail)}}
        return response.json()

    # --- mise en forme ---
    @staticmethod
    def format_answer(result: dict) -> str:
        if result.get("interrupted"):
            draft = (result.get("interrupt") or {}).get("draft") or {}
            return (
                "Brouillon de ticket a approuver :\n\n"
                f"Equipement : {draft.get('equipment_id')}\n"
                f"Titre : {draft.get('title')}\n"
                f"Description :\n{draft.get('description')}\n\n"
                f"Empreinte du contenu : {draft.get('content_hash')}\n\n"
                "Repondez /approve pour creer ce ticket exact, ou /cancel pour annuler."
            )
        final = result.get("final") or {}
        lines = [f"[{final.get('status', '?').upper()}] {final.get('answer', '')}"]
        citations = final.get("citations") or []
        if citations:
            lines.append("\nSources :")
            for citation in citations:
                element = f", {citation.get('element_id')}" if citation.get("element_id") else ""
                lines.append(f"- {citation.get('document_id')} p.{citation.get('page')}{element}")
        if final.get("uncertainties"):
            lines.append("\nIncertitudes :")
            for item in final["uncertainties"]:
                lines.append(f"- {item}")
        if final.get("clarification_question"):
            lines.append(f"\nClarification : {final['clarification_question']}")
        ticket = (final.get("metadata") or {}).get("ticket")
        if ticket:
            lines.append(f"\nTicket cree : {ticket.get('id')} — {ticket.get('titre')}")
        return "\n".join(lines)

    @staticmethod
    def format_history(result: dict) -> str:
        if not result.get("ok"):
            return f"Acces refuse : {(result.get('error') or {}).get('message')}"
        equipment = result.get("equipment") or {}
        lines = [f"Historique de {result.get('equipment', {}).get('id', '?')} ({equipment.get('modele', '')}) :"]
        if not result.get("interventions"):
            lines.append("Aucune intervention enregistree.")
        for item in result.get("interventions", []):
            lines.append(f"- {item.get('date')} | {item.get('type')} | {item.get('resume')}")
        return "\n".join(lines)

    @staticmethod
    def format_tickets(result: dict) -> str:
        if not result.get("ok"):
            return f"Acces refuse : {(result.get('error') or {}).get('message')}"
        lines = [f"Tickets ouverts pour {result.get('equipment', {}).get('id', '?')} :"]
        if not result.get("tickets"):
            lines.append("Aucun ticket ouvert.")
        for ticket in result.get("tickets", []):
            lines.append(f"- {ticket.get('id')} | {ticket.get('titre')} | {ticket.get('cree_le')}")
        return "\n".join(lines)

    # --- gestion des messages ---
    def handle_message(self, message: dict) -> None:
        chat_id = message["chat"]["id"]
        user_id = message["from"]["id"]
        text = (message.get("text") or "").strip()

        if message.get("photo") and (not text or text.startswith("/")):
            photo = message["photo"][-1]
            caption = message.get("caption") or "Que montre cette photographie ?"
            self.send(chat_id, "Analyse de la photographie en cours...")
            image_bytes = self.download_photo(photo["file_id"])
            result = self._api(
                "POST",
                "/analyze",
                user_id,
                {"image_base64": base64.b64encode(image_bytes).decode("ascii"), "question": caption},
            )
            self.send(chat_id, self.format_answer(result) if "final" in result or result.get("interrupted") else f"Erreur : {(result.get('error') or {}).get('message')}")
            return

        if not text:
            self.send(chat_id, HELP)
            return

        command, _, argument = text.partition(" ")
        command = command.split("@")[0].lower()
        argument = argument.strip()

        if command in {"/start", "/help"}:
            me = self._api("GET", "/me", user_id)
            if me.get("ok") is False:
                self.send(
                    chat_id,
                    f"Compte de messagerie non associe (votre ID Telegram : {user_id}). "
                    "Contactez l'administrateur pour lier votre compte Telegram a une identite autorisee.",
                )
                return
            self.send(
                chat_id,
                f"Bonjour {me.get('display_name')} (role : {me.get('role')}, sites : {', '.join(me.get('sites') or []) or 'aucun'}).\n\n{HELP}",
            )
        elif command == "/ask":
            if not argument:
                self.send(chat_id, "Usage : /ask <question>")
                return
            result = self._api("POST", "/ask", user_id, {"question": argument})
            self.send(chat_id, self.format_answer(result) if ("final" in result or result.get("interrupted")) else f"Erreur : {(result.get('error') or {}).get('message')}")
        elif command == "/analyze":
            self.send(chat_id, "Envoyez une photographie avec une legende (question) pour lancer l'analyse.")
        elif command == "/history":
            if not argument:
                self.send(chat_id, "Usage : /history <equipement_id>")
                return
            result = self._api("GET", f"/history/{argument.split()[0]}", user_id)
            self.send(chat_id, self.format_history(result))
        elif command == "/tickets":
            if not argument:
                self.send(chat_id, "Usage : /tickets <equipement_id>")
                return
            result = self._api("GET", f"/tickets/{argument.split()[0]}", user_id)
            self.send(chat_id, self.format_tickets(result))
        elif command == "/create_ticket":
            parts = argument.split(maxsplit=1)
            if len(parts) < 2:
                self.send(chat_id, "Usage : /create_ticket <equipement_id> <description>")
                return
            equipment_id, description = parts[0], parts[1]
            title = description[:80]
            result = self._api(
                "POST",
                "/tickets/draft",
                user_id,
                {"equipment_id": equipment_id, "title": title, "description": description},
            )
            if not result.get("ok"):
                self.send(chat_id, f"Erreur : {(result.get('error') or {}).get('message')}")
                return
            draft = result["draft"]
            PENDING[chat_id] = draft
            self.send(
                chat_id,
                "Brouillon de ticket :\n\n"
                f"Equipement : {draft['equipment_id']}\n"
                f"Titre : {draft['title']}\n"
                f"Description :\n{draft['description']}\n\n"
                f"Empreinte du contenu : {draft['content_hash']}\n\n"
                "Repondez /approve pour creer ce ticket exact, ou /cancel pour annuler.",
            )
        elif command == "/approve":
            draft = PENDING.get(chat_id)
            if not draft:
                self.send(chat_id, "Aucun brouillon en attente. Utilisez /create_ticket.")
                return
            result = self._api(
                "POST",
                "/tickets/approve",
                user_id,
                {"draft_id": draft["draft_id"], "content_hash": draft["content_hash"]},
            )
            if result.get("ok") and result.get("ticket"):
                PENDING.pop(chat_id, None)
                ticket = result["ticket"]
                suffix = " (deja cree : idempotence)" if result.get("duplicate") else ""
                self.send(chat_id, f"Ticket cree : {ticket['id']} — {ticket['titre']}{suffix}")
            else:
                self.send(chat_id, f"Creation refusee : {(result.get('error') or {}).get('message')}")
        elif command == "/cancel":
            draft = PENDING.pop(chat_id, None)
            if not draft:
                self.send(chat_id, "Aucune action en attente.")
                return
            result = self._api("POST", "/tickets/cancel", user_id, {"draft_id": draft["draft_id"]})
            self.send(chat_id, "Action annulee." if result.get("ok") else f"Erreur : {(result.get('error') or {}).get('message')}")
        else:
            result = self._api("POST", "/ask", user_id, {"question": text})
            self.send(chat_id, self.format_answer(result) if ("final" in result or result.get("interrupted")) else f"Erreur : {(result.get('error') or {}).get('message')}")

    def run(self) -> None:
        logger.info("Bot Telegram MAINTiDOC demarre (API %s)", self.api_base)
        while True:
            try:
                updates = self._tg("getUpdates", offset=self.offset, timeout=25).get("result", [])
                for update in updates:
                    self.offset = update["update_id"] + 1
                    message = update.get("message") or update.get("edited_message")
                    if message:
                        try:
                            self.handle_message(message)
                        except Exception as error:  # une erreur ne coupe pas le bot
                            logger.exception("Erreur de traitement : %s", error)
                            self.send(message["chat"]["id"], f"Erreur interne : {error}")
            except KeyboardInterrupt:
                break
            except Exception as error:
                logger.warning("Erreur Telegram : %s", error)
                time.sleep(3)


def main() -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
    if not token:
        raise SystemExit("TELEGRAM_BOT_TOKEN absent : renseignez-le dans .env pour lancer le bot.")
    TelegramBot(token).run()


if __name__ == "__main__":
    main()
