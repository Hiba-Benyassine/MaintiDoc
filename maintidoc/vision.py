"""L2.1 : module d'analyse d'images avec VLM a poids ouverts (Qwen2.5-VL-7B via Ollama)."""
from __future__ import annotations

import base64
import io
from pathlib import Path

from PIL import Image

from . import llm
from .config import MAX_IMAGE_BYTES, VLM_MODEL
from .prompts import load_prompt
from .schemas import VisualAnalysis
from .security import sanitize_untrusted


def _prepare_image(image: bytes | str | Path) -> bytes:
    if isinstance(image, (str, Path)):
        data = Path(image).read_bytes()
    else:
        data = image
    if not data:
        raise ValueError("Image vide.")
    if len(data) > MAX_IMAGE_BYTES:
        raise ValueError("Image trop volumineuse (limite 5 Mo).")
    with Image.open(io.BytesIO(data)) as img:
        rgb = img.convert("RGB")
        rgb.thumbnail((1024, 1024))
        buffer = io.BytesIO()
        rgb.save(buffer, format="JPEG", quality=88)
        return buffer.getvalue()


def _fallback(reason: str, clarification: str | None = None) -> VisualAnalysis:
    return VisualAnalysis(
        description="Analyse visuelle indisponible.",
        equipment_guess=None,
        identifiable=False,
        observations=[],
        visible_text=[],
        uncertainties=[reason],
        clarification_question=clarification
        or "Pouvez-vous decrire l'equipement ou photographier sa plaque signaletique ?",
    )


def analyze_image(image: bytes | str | Path, question: str = "", use_vlm: bool = True) -> tuple[VisualAnalysis, dict]:
    """Analyse une photographie. Retourne l'analyse structuree et les metadonnees d'execution."""
    prompt = load_prompt("visual_analysis_v1")
    metadata = {
        "prompt_version": prompt.get("version"),
        "prompt_sha256": prompt.get("_sha256"),
        "model": VLM_MODEL,
        "mode": "offline",
    }
    try:
        prepared = _prepare_image(image)
    except Exception as error:
        analysis = _fallback(f"Photographie illisible ou invalide : {error}")
        return analysis, metadata

    if not use_vlm:
        analysis = _fallback("Analyse VLM desactivee.")
        return analysis, metadata

    encoded = base64.b64encode(prepared).decode("ascii")
    messages = [
        {"role": "system", "content": prompt["system"]},
        {
            "role": "user",
            "content": prompt["user_template"].format(question=sanitize_untrusted(question, 500) or "Aucune question."),
        },
    ]
    try:
        raw = llm.chat(messages, model=VLM_MODEL, json_mode=True, images=[encoded], timeout=180.0, num_predict=700)
        metadata["mode"] = "ollama-vlm"
    except llm.LLMUnavailable as error:
        analysis = _fallback(
            f"Le modele vision-langage {VLM_MODEL} n'est pas disponible : {error}",
            "Pouvez-vous decrire l'equipement ou verifier que le service Ollama est demarre ?",
        )
        return analysis, metadata

    data = llm.parse_json_object(raw)
    if not data:
        analysis = VisualAnalysis(
            description=sanitize_untrusted(raw, 1200),
            identifiable=False,
            uncertainties=["Sortie du modele vision non structuree ; a confirmer."],
            clarification_question="Pouvez-vous preciser l'element a identifier sur la photographie ?",
        )
        return analysis, metadata

    try:
        analysis = VisualAnalysis(
            description=sanitize_untrusted(str(data.get("description") or ""), 1500)
            or "Aucune description disponible.",
            equipment_guess=(str(data.get("equipment_guess")).strip() if data.get("equipment_guess") else None),
            identifiable=bool(data.get("identifiable", False)),
            observations=[sanitize_untrusted(str(x), 300) for x in (data.get("observations") or [])][:10],
            visible_text=[sanitize_untrusted(str(x), 200) for x in (data.get("visible_text") or [])][:10],
            uncertainties=[sanitize_untrusted(str(x), 300) for x in (data.get("uncertainties") or [])][:10],
            clarification_question=(str(data.get("clarification_question")) if data.get("clarification_question") else None),
        )
    except Exception:
        analysis = _fallback("Sortie du modele vision invalide.")
    return analysis, metadata
