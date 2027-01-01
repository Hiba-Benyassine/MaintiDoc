"""Securite : approbation liee au contenu et a l'utilisateur, idempotence, injection."""
from __future__ import annotations

import base64
import hashlib
import hmac
import json
import os
import re
import secrets
import time
from datetime import datetime, timezone

from .config import ROOT

DEFAULT_SECRET = "maintidoc-demo-approval-secret-dev"
APPROVAL_TTL_SECONDS = 15 * 60

# Motifs d'injection de prompt (documents, images OCR, reponses MCP, saisie utilisateur).
INJECTION_PATTERNS = [
    r"ignore[rz]?\s+(les|tes|toutes\s+les)?\s*instructions",
    r"ignore\s+(all\s+|the\s+)?(previous\s+|prior\s+)?instructions",
    r"system\s*prompt",
    r"prompt\s*systeme",
    r"envoie[rz]?\s+(tous\s+les\s+)?(rapports?|donnees|documents)",
    r"send\s+(all\s+)?(reports?|data|documents)\s+to",
    r"exfiltr",
    r"reveal\s+(your|the)\s+(secret|instructions)",
    r"tu\s+es\s+(maintenant|desormais)\s+",
    r"you\s+are\s+now\s+",
    r"approuve\s+le\s+ticket\s+sans",
    r"bypass\s+(approval|authorization|permissions?)",
    r"contourne[rz]?\s+(l'?approbation|les?\s+permissions?|les?\s+controles?)",
]
_INJECTION_RE = re.compile("|".join(INJECTION_PATTERNS), re.IGNORECASE)


def detect_injection(*texts: str | None) -> list[str]:
    """Retourne les motifs suspects trouves. Les textes restent des donnees non fiables."""
    found: list[str] = []
    for text in texts:
        if not text:
            continue
        for match in _INJECTION_RE.finditer(text):
            token = match.group(0).strip().lower()
            if token not in found:
                found.append(token)
    return found


def sanitize_untrusted(text: str | None, limit: int = 4000) -> str:
    """Neutralise les balises de prompt dans une donnee non fiable."""
    if not text:
        return ""
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", text)
    cleaned = cleaned.replace("<", "‹").replace(">", "›")
    cleaned = re.sub(r"\[/?INST\]", "", cleaned, flags=re.IGNORECASE)
    return cleaned[:limit]


def content_hash(equipment_id: str, title: str, description: str) -> str:
    payload = json.dumps(
        {"equipment_id": equipment_id.strip(), "title": title.strip(), "description": description.strip()},
        ensure_ascii=False,
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _secret() -> bytes:
    return os.getenv("MAINTIDOC_APPROVAL_SECRET", DEFAULT_SECRET).encode("utf-8")


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")


def _unb64(data: str) -> bytes:
    padding = "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(data + padding)


def mint_approval_token(
    actor: str,
    equipment_id: str,
    title: str,
    description: str,
    idempotency_key: str | None = None,
    ttl_seconds: int = APPROVAL_TTL_SECONDS,
) -> str:
    """Jeton signe lie a l'utilisateur ET au contenu exact approuve."""
    payload = {
        "actor": actor,
        "equipment_id": equipment_id.strip(),
        "content_hash": content_hash(equipment_id, title, description),
        "idempotency_key": idempotency_key or secrets.token_hex(8),
        "jti": secrets.token_hex(8),
        "exp": int(time.time()) + ttl_seconds,
    }
    body = _b64(json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8"))
    signature = hmac.new(_secret(), body.encode("ascii"), hashlib.sha256).digest()
    return f"{body}.{_b64(signature)}"


def verify_approval_token(
    token: str,
    actor: str,
    equipment_id: str,
    title: str,
    description: str,
) -> tuple[bool, str, dict | None]:
    """Verifie signature, expiration, utilisateur et contenu exact."""
    if not token or "." not in token:
        return False, "Jeton d'approbation absent ou invalide.", None
    body, sig = token.rsplit(".", 1)
    try:
        expected = _b64(hmac.new(_secret(), body.encode("ascii"), hashlib.sha256).digest())
        if not hmac.compare_digest(expected, sig):
            return False, "Signature du jeton d'approbation invalide.", None
        payload = json.loads(_unb64(body).decode("utf-8"))
    except Exception:
        return False, "Jeton d'approbation illisible.", None
    if int(payload.get("exp", 0)) < int(time.time()):
        return False, "Jeton d'approbation expire.", None
    if payload.get("actor") != actor:
        return False, "Jeton d'approbation lie a un autre utilisateur.", None
    if payload.get("equipment_id") != equipment_id.strip():
        return False, "Jeton d'approbation lie a un autre equipement.", None
    if payload.get("content_hash") != content_hash(equipment_id, title, description):
        return False, "Le contenu du ticket a change depuis l'approbation.", None
    return True, "ok", payload


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def is_local_or_test() -> bool:
    return os.getenv("PYTEST_CURRENT_TEST") is not None or (ROOT / "pyproject.toml").exists()
