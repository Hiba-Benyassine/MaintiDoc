"""Configuration centralisee de MAINTiDOC (etapes 2, 3 et 4)."""
from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

# Les modeles CLIP et le reranker initial sont deja en cache local.
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

DATA_DIR = ROOT / "data"
PDF_DIR = DATA_DIR / "pdfs"
FINE_TUNING_PDFS = PDF_DIR / "fine_tuning_sources"
FICHES_DIR = DATA_DIR / "fiches_internes"
DATASET_DIR = DATA_DIR / "datasets" / "fine_tuning"
RERANKER_DATASET_DIR = DATA_DIR / "datasets" / "reranker"
INDEX_DIR = DATA_DIR / "processed" / "index"
FIGURES_DIR = DATA_DIR / "processed" / "figures"
SESSIONS_DIR = DATA_DIR / "sessions"
MAINTENANCE_DIR = DATA_DIR / "maintenance"
EVAL_DIR = DATA_DIR / "eval"
PROMPTS_DIR = ROOT / "prompts"
MODELS_DIR = ROOT / "models" / "reranker"
REPORTS_DIR = ROOT / "reports"

PARC_PATH = MAINTENANCE_DIR / "parc_demo.json"
RUNTIME_STATE_PATH = MAINTENANCE_DIR / "runtime_state.json"
DRAFTS_PATH = SESSIONS_DIR / "ticket_drafts.json"
IDENTITIES_PATH = DATA_DIR / "identities.json"
MANIFEST_PATH = DATA_DIR / "documents" / "manifest.csv"

# Modeles (poids ouverts, executes localement)
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434")
LLM_MODEL = os.getenv("MAINTIDOC_LLM_MODEL", "qwen2.5:7b")
VLM_MODEL = os.getenv("MAINTIDOC_VLM_MODEL", "qwen2.5vl:7b")  # Qwen2.5-VL-7B-Instruct
CLIP_IMAGE_MODEL = "clip-ViT-B-32"
CLIP_TEXT_MODEL = "clip-ViT-B-32-multilingual-v1"
INITIAL_RERANKER_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
ADAPTED_RERANKER_DIR = MODELS_DIR / "current"

# Version des composants (tracee dans chaque reponse)
INDEX_VERSION = "index_v1"
PROMPT_VERSION = {
    "answer": "answer_v1",
    "visual_analysis": "visual_analysis_v1",
    "evidence_check": "evidence_check_v1",
    "ticket_draft": "ticket_draft_v1",
}

# Budgets du prototype (appliques par le code)
MAX_MCP_CALLS = 3
MAX_MODEL_CALLS = 6
MAX_PROCESSING_SECONDS = 60
MAX_IMAGE_BYTES = 5 * 1024 * 1024
CHUNK_CHARS = 900
CHUNK_OVERLAP = 120
RERANK_CANDIDATES = 20

LLM_MODE = os.getenv("MAINTIDOC_LLM_MODE", "auto")  # auto | ollama | offline


def llm_mode() -> str:
    return os.getenv("MAINTIDOC_LLM_MODE", LLM_MODE).strip().lower()


# Les agents ne pilotent jamais de machine et ne fournissent aucun diagnostic garanti.
SAFETY_NOTICE = (
    "Assistant documentaire : pas de pilotage machine ni de diagnostic garanti. "
    "Toute creation de ticket exige une approbation humaine explicite."
)
