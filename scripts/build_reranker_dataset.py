"""L2.3 : construit le jeu d'adaptation du reranker (question, passage pertinent, negatif difficile).

Source : corpus verifie data/datasets/fine_tuning (conversations ShareGPT avec citations).
- Passage pertinent = extrait cite dans la reponse de reference verifiee.
- Negatif difficile = autre extrait du meme contexte non cite, sinon passage proche
  d'un autre document de la meme famille.
- Separation par document (aucun document commun entre train, validation et test).

Sortie : data/datasets/reranker/{train,val,test}.jsonl + manifest.json
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from maintidoc.config import DATASET_DIR, RERANKER_DATASET_DIR  # noqa: E402

EXTRACT_RE = re.compile(
    r"\[(\d+)\] \(([^,\n]+), p\. (\d+)(?:, figure ([^)]+))?\)\n(.*?)(?=\n\n\[\d+\]|\n\nQuestion|\Z)",
    re.S,
)
QUESTION_RE = re.compile(r"\n\nQuestion\s*:\s*(.+?)\s*$", re.S)


def clean_doc_id(name: str) -> str:
    return re.sub(r"\s*\(\d+\)$", "", Path(name.strip()).stem)


def parse_split(split: str) -> list[dict]:
    data_path = DATASET_DIR / f"maintidoc_{split}.json"
    meta_path = DATASET_DIR / f"metadonnees_{split}.json"
    if not data_path.exists():
        return []
    examples = json.loads(data_path.read_text(encoding="utf-8"))
    metas = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else []
    records: list[dict] = []
    for index, example in enumerate(examples):
        meta = metas[index] if index < len(metas) else {}
        messages = example.get("messages", [])
        user = next((m.get("content", "") for m in messages if m.get("role") == "user"), "")
        assistant = next((m.get("content", "") for m in reversed(messages) if m.get("role") == "assistant"), "")
        question_match = QUESTION_RE.search(user)
        if not question_match:
            continue
        question = question_match.group(1).strip()
        try:
            answer = json.loads(assistant)
        except json.JSONDecodeError:
            continue
        cited = answer.get("sources") or []
        if not cited:
            continue
        blocks = EXTRACT_RE.findall(user)
        parsed_blocks = []
        for _idx, source, page, figure, body in blocks:
            parsed_blocks.append(
                {
                    "source": source.strip(),
                    "doc_id": clean_doc_id(source),
                    "page": int(page),
                    "figure": figure.strip() if figure else None,
                    "body": body.strip(),
                }
            )
        cited_blocks = []
        for source in cited:
            if not isinstance(source, dict):
                continue
            for block in parsed_blocks:
                if block["source"] == str(source.get("source", "")).strip() and block["page"] == int(source.get("page") or -1):
                    cited_blocks.append(block)
                    break
        if not cited_blocks:
            continue
        cited_keys = {(b["doc_id"], b["page"]) for b in cited_blocks}
        positive = "\n".join(b["body"] for b in cited_blocks)[:1600].strip()
        hard_negatives = [b for b in parsed_blocks if (b["doc_id"], b["page"]) not in cited_keys and b["body"].strip()]
        records.append(
            {
                "source_split": split,
                "index": index,
                "id": f"{split}_{index}",
                "query": question,
                "positive": positive,
                "positive_doc": cited_blocks[0]["doc_id"],
                "positive_page": cited_blocks[0]["page"],
                "negative_in_context": hard_negatives[0]["body"][:1600] if hard_negatives else None,
                "negative_doc": hard_negatives[0]["doc_id"] if hard_negatives else None,
                "negative_page": hard_negatives[0]["page"] if hard_negatives else None,
                "family": meta.get("famille", "inconnue"),
                "type": meta.get("type", "texte"),
                "langue": meta.get("langue", "fr"),
                "has_image": bool(example.get("images")),
            }
        )
    return records


def fill_negatives(records: list[dict]) -> list[dict]:
    """Complete les negatifs manquants par un passage proche d'un autre document."""
    by_family: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        by_family[record["family"]].append(record)
    filled: list[dict] = []
    for record in records:
        if record.get("negative_in_context"):
            record["negative"] = record["negative_in_context"]
            filled.append(record)
            continue
        pool = by_family.get(record["family"], records)
        negative = None
        for other in pool:
            if other["positive_doc"] != record["positive_doc"] and other["positive"] != record["positive"]:
                negative = other
                break
        if negative is None:
            continue
        record["negative"] = negative["positive"]
        record["negative_doc"] = negative["positive_doc"]
        record["negative_page"] = negative["positive_page"]
        filled.append(record)
    return filled


def assign_grouped_splits(records: list[dict]) -> dict[str, list[dict]]:
    """Separation par document : un document appartient a un seul ensemble."""
    by_doc: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        by_doc[record["positive_doc"]].append(record)
    docs = sorted(by_doc.items(), key=lambda pair: (-len(pair[1]), pair[0]))
    targets = {"train": 0.76, "val": 0.12, "test": 0.12}
    totals = {key: 0 for key in targets}
    total = sum(len(items) for _, items in docs)
    assignment: dict[str, str] = {}
    for doc_id, items in docs:
        # choisit l'ensemble dont le deficit de ratio est le plus grand
        deficits = {
            split: targets[split] * total - totals[split]
            for split in targets
        }
        chosen = max(deficits, key=deficits.get)
        assignment[doc_id] = chosen
        totals[chosen] += len(items)
    result: dict[str, list[dict]] = {"train": [], "val": [], "test": []}
    for doc_id, items in by_doc.items():
        result[assignment[doc_id]].extend(items)
    return result


def main() -> None:
    RERANKER_DATASET_DIR.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    for split in ("train", "val", "test"):
        records.extend(parse_split(split))
    records = fill_negatives(records)
    # dedoublonne par (query, positive)
    seen: set[str] = set()
    unique: list[dict] = []
    for record in records:
        key = hashlib.sha256(f"{record['query']}||{record['positive']}".encode()).hexdigest()
        if key in seen:
            continue
        seen.add(key)
        unique.append(record)
    grouped = assign_grouped_splits(unique)
    docs_by_split = {}
    for split, items in grouped.items():
        items.sort(key=lambda item: (item["positive_doc"], item["index"]))
        path = RERANKER_DATASET_DIR / f"{split}.jsonl"
        with open(path, "w", encoding="utf-8") as handle:
            for item in items:
                handle.write(json.dumps(item, ensure_ascii=False) + "\n")
        docs_by_split[split] = {
            "examples": len(items),
            "documents": sorted({item["positive_doc"] for item in items}),
        }
    manifest = {
        "name": "maintidoc-reranker-adaptation",
        "version": "v1",
        "total_examples": sum(len(items) for items in grouped.values()),
        "target_range": [800, 1500],
        "splits": docs_by_split,
        "label_origin": (
            "Passage pertinent = extrait cite dans la reponse verifiee du corpus ; "
            "negatif difficile = extrait non cite du meme contexte ou document voisin."
        ),
        "separation": "par document (aucun document commun entre train/val/test)",
    }
    (RERANKER_DATASET_DIR / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({k: v["examples"] for k, v in docs_by_split.items()} | {"total": manifest["total_examples"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
