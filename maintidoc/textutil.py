"""Utilitaires texte : normalisation, tokenisation, decoupage en passages."""
from __future__ import annotations

import re
import unicodedata

STOPWORDS = {
    # francais
    "le", "la", "les", "un", "une", "des", "de", "du", "au", "aux", "et", "ou", "a", "en", "dans",
    "sur", "pour", "par", "avec", "sans", "ce", "cet", "cette", "ces", "il", "elle", "ils", "elles",
    "je", "tu", "nous", "vous", "on", "est", "sont", "etre", "avoir", "que", "qui", "quoi", "dont",
    "comment", "pourquoi", "quand", "quel", "quelle", "quels", "quelles", "ne", "pas", "plus", "se",
    "sa", "son", "ses", "mon", "ma", "mes", "leur", "leurs", "y", "d", "l", "s", "n", "c", "j", "qu",
    "si", "tout", "tous", "toute", "toutes", "meme", "aussi", "mais", "donc", "car", "peut", "doit",
    # anglais
    "the", "a", "an", "of", "to", "in", "on", "for", "with", "and", "or", "is", "are", "be", "how",
    "what", "which", "why", "when", "do", "does", "i", "you", "it", "this", "that", "from", "by", "at",
    "as", "can", "my", "me", "we", "they", "there", "their",
}

_WORD_RE = re.compile(r"[a-z0-9]+")


def strip_accents(text: str) -> str:
    normalized = unicodedata.normalize("NFD", text)
    return "".join(ch for ch in normalized if unicodedata.category(ch) != "Mn")


def tokenize(text: str) -> list[str]:
    text = strip_accents((text or "").lower())
    tokens: list[str] = []
    for word in _WORD_RE.findall(text):
        if len(word) < 2 or word in STOPWORDS:
            continue
        if len(word) > 4 and word.endswith("s") and not word.endswith("ss"):
            word = word[:-1]
        tokens.append(word)
    return tokens


def chunk_text(text: str, size: int = 900, overlap: int = 120) -> list[str]:
    text = re.sub(r"[ \t]+\n", "\n", text or "")
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not text:
        return []
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + size)
        if end < len(text):
            window_start = start + size // 2
            cut = max(text.rfind("\n\n", window_start, end), text.rfind(". ", window_start, end))
            if cut > start:
                end = cut + 1
        piece = text[start:end].strip()
        if len(piece) >= 30:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text or "")
    return [part.strip() for part in parts if len(part.strip()) >= 20]
