"""L2.5 : compare les configurations sans reranker, reranker initial et reranker adapte.

Metriques : nDCG@5 et MRR@10 sur le jeu de test (separe par document).
Sorties : reports/reranker_comparison.md et reports/reranker_metrics.json
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from maintidoc import reranker  # noqa: E402
from maintidoc.config import REPORTS_DIR, RERANKER_DATASET_DIR  # noqa: E402
from maintidoc.textutil import tokenize  # noqa: E402


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def ndcg_at_k(ranked_labels: list[int], k: int = 5) -> float:
    dcg = sum(label / math.log2(index + 2) for index, label in enumerate(ranked_labels[:k]))
    ideal = sorted(ranked_labels, reverse=True)[:k]
    idcg = sum(label / math.log2(index + 2) for index, label in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def mrr_at_k(ranked_labels: list[int], k: int = 10) -> float:
    for index, label in enumerate(ranked_labels[:k]):
        if label == 1:
            return 1.0 / (index + 1)
    return 0.0


def lexical_order(query: str, positive: str, negative: str) -> list[int]:
    """Ordre de la recherche lexicale sans reranker (recouvrement de tokens)."""
    query_tokens = set(tokenize(query))
    pos = len(query_tokens & set(tokenize(positive))) / (1 + len(tokenize(positive)) ** 0.5)
    neg = len(query_tokens & set(tokenize(negative))) / (1 + len(tokenize(negative)) ** 0.5)
    return [1, 0] if pos >= neg else [0, 1]


def evaluate_config(records: list[dict], mode: str) -> dict:
    ndcgs, mrrs, top1 = [], [], []
    per_family: dict[str, dict] = {}
    for record in records:
        candidates = [record["negative"], record["positive"]]  # label 0 puis 1
        if mode == "none":
            order = lexical_order(record["query"], record["positive"], record["negative"])
        else:
            scores = reranker.score_pairs(mode, record["query"], candidates)
            order = sorted(range(len(candidates)), key=lambda i: scores[i], reverse=True)
        ranked_labels = [1 if index == 1 else 0 for index in order]
        ndcg = ndcg_at_k(ranked_labels, 5)
        mrr = mrr_at_k(ranked_labels, 10)
        ndcgs.append(ndcg)
        mrrs.append(mrr)
        top1.append(1.0 if ranked_labels[0] == 1 else 0.0)
        family = record.get("family", "inconnue")
        entry = per_family.setdefault(family, {"n": 0, "ndcg5": 0.0, "mrr10": 0.0})
        entry["n"] += 1
        entry["ndcg5"] += ndcg
        entry["mrr10"] += mrr
    for entry in per_family.values():
        entry["ndcg5"] = round(entry["ndcg5"] / entry["n"], 4)
        entry["mrr10"] = round(entry["mrr10"] / entry["n"], 4)
    count = max(1, len(records))
    return {
        "config": mode,
        "reranker": reranker.info(mode),
        "examples": len(records),
        "ndcg_at_5": round(sum(ndcgs) / count, 4),
        "mrr_at_10": round(sum(mrrs) / count, 4),
        "top1_accuracy": round(sum(top1) / count, 4),
        "per_family": per_family,
    }


def main() -> None:
    test_records = load_jsonl(RERANKER_DATASET_DIR / "test.jsonl")
    results = {"dataset": "data/datasets/reranker/test.jsonl", "test_examples": len(test_records), "configs": []}
    modes = ["none", "initial"]
    if reranker.adapted_manifest():
        modes.append("adapted")
    for mode in modes:
        result = evaluate_config(test_records, mode)
        results["configs"].append(result)
        print(f"{mode:8s} nDCG@5={result['ndcg_at_5']:.4f} MRR@10={result['mrr_at_10']:.4f} top1={result['top1_accuracy']:.4f}")

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    (REPORTS_DIR / "reranker_metrics.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    lines = [
        "# Rapport comparatif du reranker (L2.5)",
        "",
        f"Jeu de test : {len(test_records)} exemples verifies, separes par document.",
        "Candidats : 1 passage pertinent + 1 negatif difficile par question.",
        "L'ordre 'sans reranker' est l'ordre de la recherche lexicale (recouvrement de tokens).",
        "",
        "| Configuration | nDCG@5 | MRR@10 | Top-1 | Exemples |",
        "| --- | --- | --- | --- | --- |",
    ]
    for config in results["configs"]:
        lines.append(
            f"| {config['config']} ({config['reranker'].get('version')}) | {config['ndcg_at_5']:.4f} | "
            f"{config['mrr_at_10']:.4f} | {config['top1_accuracy']:.4f} | {config['examples']} |"
        )
    lines += [
        "",
        "## Detail par famille d'equipement",
        "",
    ]
    for config in results["configs"]:
        lines.append(f"### {config['config']}")
        lines.append("")
        lines.append("| Famille | n | nDCG@5 | MRR@10 |")
        lines.append("| --- | --- | --- | --- |")
        for family, values in sorted(config["per_family"].items()):
            lines.append(f"| {family} | {values['n']} | {values['ndcg5']:.4f} | {values['mrr10']:.4f} |")
        lines.append("")
    lines += [
        "## Limites",
        "",
        "- Les etiquettes viennent des citations du corpus pedagogique verifie ; ce ne sont pas des annotations humaines independantes.",
        "- Un seul negatif difficile par question dans ce test ; les metriques mesurent surtout la capacite a distinguer deux passages proches.",
        "- Les resultats observes ne constituent pas une garantie de generalisation a d'autres equipements.",
    ]
    (REPORTS_DIR / "reranker_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Rapport ecrit : reports/reranker_comparison.md")

    from maintidoc.mlops import log_run

    params = {f"{c['config']}_version": str(c["reranker"].get("version")) for c in results["configs"]}
    metrics = {f"{c['config']}_ndcg5": c["ndcg_at_5"] for c in results["configs"]}
    metrics |= {f"{c['config']}_mrr10": c["mrr_at_10"] for c in results["configs"]}
    if log_run("maintidoc-reranker", "comparaison-reranker", params, metrics):
        print("Run MLflow enregistre (maintidoc-reranker).")


if __name__ == "__main__":
    main()
