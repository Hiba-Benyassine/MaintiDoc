"""Configuration des tests : mode hors ligne deterministe, etat isole."""
from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ["MAINTIDOC_LLM_MODE"] = "offline"
os.environ.setdefault("MAINTIDOC_APPROVAL_SECRET", "test-approval-secret")
os.environ.setdefault("MAINTIDOC_TOKEN_TECH_CASA", "tech-casa-demo-token")
os.environ.setdefault("MAINTIDOC_TOKEN_TECH_RABAT", "tech-rabat-demo-token")
os.environ.setdefault("MAINTIDOC_TOKEN_CHEF", "chef-demo-token")
os.environ.setdefault("MAINTIDOC_TOKEN_LECTEUR", "lecteur-demo-token")
os.environ.setdefault("MAINTIDOC_BOT_TOKEN", "bot-demo-token")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from maintidoc import maintenance  # noqa: E402
from maintidoc.config import DRAFTS_PATH, RUNTIME_STATE_PATH  # noqa: E402


@pytest.fixture(autouse=True)
def clean_runtime_state():
    for path in (RUNTIME_STATE_PATH, DRAFTS_PATH):
        if path.exists():
            path.unlink()
    maintenance.reset_runtime_state()
    yield
    for path in (RUNTIME_STATE_PATH, DRAFTS_PATH):
        if path.exists():
            path.unlink()
    maintenance.reset_runtime_state()


@pytest.fixture
def tokens():
    return {
        "casa": os.environ["MAINTIDOC_TOKEN_TECH_CASA"],
        "rabat": os.environ["MAINTIDOC_TOKEN_TECH_RABAT"],
        "chef": os.environ["MAINTIDOC_TOKEN_CHEF"],
        "lecteur": os.environ["MAINTIDOC_TOKEN_LECTEUR"],
    }
