"""Chargement des prompts versionnes (fichiers YAML suivis dans Git)."""
from __future__ import annotations

import hashlib
from functools import lru_cache
from pathlib import Path

import yaml

from .config import PROMPTS_DIR


@lru_cache(maxsize=16)
def load_prompt(name: str) -> dict:
    path = PROMPTS_DIR / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"Prompt introuvable : {path}")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    data["_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    data["_file"] = str(path.relative_to(PROMPTS_DIR.parent))
    return data


def prompt_versions() -> dict[str, dict]:
    versions: dict[str, dict] = {}
    for path in sorted(PROMPTS_DIR.glob("*.yaml")):
        data = load_prompt(path.stem)
        versions[path.stem] = {
            "version": data.get("version"),
            "sha256": data.get("_sha256"),
            "model": data.get("model"),
        }
    return versions
