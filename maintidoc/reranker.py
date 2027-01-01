"""L2.4 : reranker multilingue versionne (sans / initial / adapte)."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from .config import ADAPTED_RERANKER_DIR, INITIAL_RERANKER_MODEL

MODES = ("none", "initial", "adapted")


def adapted_manifest() -> dict | None:
    path = ADAPTED_RERANKER_DIR / "manifest.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None


@lru_cache(maxsize=1)
def _initial_model():
    from sentence_transformers import CrossEncoder

    return CrossEncoder(INITIAL_RERANKER_MODEL, max_length=256)


@lru_cache(maxsize=1)
def _adapted_model():
    manifest = adapted_manifest()
    if not manifest:
        return None
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    directory = Path(manifest["model_dir"]) if manifest.get("model_dir") else ADAPTED_RERANKER_DIR
    if not directory.is_absolute():
        directory = ADAPTED_RERANKER_DIR.parents[1] / directory
    if not directory.exists():
        directory = ADAPTED_RERANKER_DIR
    tokenizer = AutoTokenizer.from_pretrained(str(directory))
    model = AutoModelForSequenceClassification.from_pretrained(str(directory))
    model.eval()
    return tokenizer, model


def _score_adapted(query: str, texts: list[str]) -> list[float]:
    import torch

    loaded = _adapted_model()
    if loaded is None:
        raise RuntimeError("Reranker adapte absent")
    tokenizer, model = loaded
    scores: list[float] = []
    batch_size = 16
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        encoded = tokenizer(
            [query] * len(batch),
            batch,
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        )
        with torch.no_grad():
            logits = model(**encoded).logits.view(-1)
            probabilities = torch.sigmoid(logits)
        scores.extend(float(value) for value in probabilities)
    return scores


def score_pairs(mode: str, query: str, texts: list[str]) -> list[float] | None:
    """Retourne les scores du reranker, ou None si mode 'none'."""
    if not texts:
        return []
    if mode == "none":
        return None
    if mode == "adapted":
        if _adapted_model() is not None:
            return _score_adapted(query, texts)
        mode = "initial"  # repli documente si le modele adapte est absent
    pairs = [(query, text) for text in texts]
    return [float(value) for value in _initial_model().predict(pairs)]


def info(mode: str) -> dict:
    if mode == "none":
        return {"mode": "none", "name": None, "version": "sans-reranker"}
    if mode == "adapted":
        manifest = adapted_manifest()
        if manifest:
            return {
                "mode": "adapted",
                "name": manifest.get("name", "maintidoc-reranker"),
                "version": manifest.get("version", "adapted"),
                "base_model": manifest.get("base_model"),
                "sha256": manifest.get("sha256"),
            }
        return {"mode": "initial", "name": INITIAL_RERANKER_MODEL, "version": "fallback-initial", "note": "modele adapte absent"}
    return {"mode": "initial", "name": INITIAL_RERANKER_MODEL, "version": "pretrained-initial"}


def available_modes() -> list[str]:
    modes = ["none", "initial"]
    # On ne charge pas les poids ici : seul le manifeste est verifie (demarrage leger).
    if adapted_manifest() is not None:
        modes.append("adapted")
    return modes
