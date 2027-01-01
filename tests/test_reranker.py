"""Tests du jeu d'adaptation, du reranker adapte et des metriques."""
from __future__ import annotations

import json
from pathlib import Path

from maintidoc import reranker
from maintidoc.config import RERANKER_DATASET_DIR, REPORTS_DIR


def _load(split: str) -> list[dict]:
    path = RERANKER_DATASET_DIR / f"{split}.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def test_dataset_size_and_structure():
    manifest = json.loads((RERANKER_DATASET_DIR / "manifest.json").read_text(encoding="utf-8"))
    total = manifest["total_examples"]
    assert 800 <= total <= 1500
    for split in ("train", "val", "test"):
        records = _load(split)
        assert records, f"{split} vide"
        sample = records[0]
        assert sample["query"].strip()
        assert sample["positive"].strip() and sample["negative"].strip()
        assert sample["positive"] != sample["negative"]


def test_splits_are_separated_by_document():
    docs = {split: {r["positive_doc"] for r in _load(split)} for split in ("train", "val", "test")}
    assert docs["train"].isdisjoint(docs["val"])
    assert docs["train"].isdisjoint(docs["test"])
    assert docs["val"].isdisjoint(docs["test"])


def test_adapted_reranker_is_versioned():
    manifest = reranker.adapted_manifest()
    assert manifest is not None
    assert manifest["version"] == "maintidoc-reranker-v1"
    assert manifest["weights_sha256"]
    assert "adapted" in reranker.available_modes()
    info = reranker.info("adapted")
    assert info["mode"] == "adapted" and info["version"] == "maintidoc-reranker-v1"


def test_adapted_reranker_ranks_positive_above_negative():
    records = _load("test")[:8]
    correct = 0
    for record in records:
        scores = reranker.score_pairs("adapted", record["query"], [record["negative"], record["positive"]])
        assert scores is not None and len(scores) == 2
        if scores[1] > scores[0]:
            correct += 1
    assert correct >= 5, f"le reranker adapte ne distingue pas assez les passages ({correct}/8)"


def test_mode_none_returns_no_scores():
    assert reranker.score_pairs("none", "question", ["a", "b"]) is None


def test_metrics_report_lists_three_configurations():
    metrics_path = REPORTS_DIR / "reranker_metrics.json"
    if not metrics_path.exists():
        return
    metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
    modes = {config["config"] for config in metrics["configs"]}
    assert {"none", "initial", "adapted"}.issubset(modes)
    for config in metrics["configs"]:
        assert 0.0 <= config["ndcg_at_5"] <= 1.0
        assert 0.0 <= config["mrr_at_10"] <= 1.0
