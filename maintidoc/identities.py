"""Identites applicatives, jetons d'API, liaison Telegram et controles d'acces."""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from functools import lru_cache

from .config import IDENTITIES_PATH

READ_ROLES = {"technicien", "chef_equipe"}
ALL_ROLES = {"technicien", "chef_equipe", "lecteur"}


@dataclass(frozen=True)
class User:
    user_id: str
    display_name: str
    role: str
    sites: tuple[str, ...]
    telegram_user_id: int | None = None

    @property
    def allowed_tools(self) -> tuple[str, ...]:
        return tuple(ROLES.get(self.role, {}).get("tools", []))

    @property
    def allowed_doc_levels(self) -> tuple[str, ...]:
        return tuple(ROLES.get(self.role, {}).get("doc_access", []))

    @property
    def can_create_ticket(self) -> bool:
        return bool(ROLES.get(self.role, {}).get("can_create_ticket", False))


@lru_cache(maxsize=1)
def _config() -> dict:
    if not IDENTITIES_PATH.exists():
        raise FileNotFoundError(f"Fichier d'identites introuvable : {IDENTITIES_PATH}")
    data = json.loads(IDENTITIES_PATH.read_text(encoding="utf-8"))
    return data


ROLES = _config().get("roles", {})


def _to_user(user_id: str, record: dict) -> User:
    tg = record.get("telegram_user_id")
    return User(
        user_id=user_id,
        display_name=record.get("display_name", user_id),
        role=record.get("role", "lecteur"),
        sites=tuple(record.get("sites", [])),
        telegram_user_id=int(tg) if tg is not None else None,
    )


def list_users() -> list[User]:
    return [_to_user(uid, rec) for uid, rec in _config().get("users", {}).items()]


def get_user(user_id: str) -> User | None:
    rec = _config().get("users", {}).get(user_id)
    return _to_user(user_id, rec) if rec else None


def token_for_user(user_id: str) -> str:
    """Jeton de demonstration pour l'interface locale (jamais journalise)."""
    rec = _config().get("users", {}).get(user_id)
    if not rec:
        raise KeyError(f"Utilisateur inconnu : {user_id}")
    token = os.getenv(rec.get("token_env", ""), "")
    if not token:
        raise KeyError(f"Jeton absent de l'environnement : {rec.get('token_env')}")
    return token


def resolve_token(token: str | None) -> User | None:
    if not token:
        return None
    digest = hashlib.sha256(token.strip().encode()).hexdigest()
    for uid, rec in _config().get("users", {}).items():
        if rec.get("token_sha256") == digest:
            return _to_user(uid, rec)
    return None


def resolve_telegram(telegram_user_id: int | str | None) -> User | None:
    if telegram_user_id is None:
        return None
    try:
        tg = int(telegram_user_id)
    except (TypeError, ValueError):
        return None
    for uid, rec in _config().get("users", {}).items():
        if rec.get("telegram_user_id") is not None and int(rec["telegram_user_id"]) == tg:
            return _to_user(uid, rec)
    return None


def can_access_equipment(user: User, equipment: dict | None) -> bool:
    if equipment is None:
        return False
    if user.role == "chef_equipe":
        return True
    if user.role not in READ_ROLES:
        return False
    return equipment.get("site") in user.sites


def can_access_document(user: User, droits_acces: str | None) -> bool:
    level = droits_acces or "technicien"
    return level in user.allowed_doc_levels
