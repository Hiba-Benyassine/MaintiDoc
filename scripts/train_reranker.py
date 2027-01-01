"""L2.4 : adapte le petit reranker multilingue sur le jeu verifie.

Base : cross-encoder/mmarco-mMiniLMv2-L12-H384-v1 (multilingue, petit).
Entrainement : classification binaire (passage pertinent = 1, negatif difficile = 0).
Sortie : models/reranker/current/ (poids, tokenizer, manifest.json versionne).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402
from transformers import AutoModelForSequenceClassification, AutoTokenizer  # noqa: E402

from maintidoc.config import ADAPTED_RERANKER_DIR, INITIAL_RERANKER_MODEL, RERANKER_DATASET_DIR  # noqa: E402


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


class PairDataset(torch.utils.data.Dataset):
    def __init__(self, records: list[dict], tokenizer, max_length: int):
        self.samples: list[tuple[str, str, float]] = []
        for record in records:
            self.samples.append((record["query"], record["positive"], 1.0))
            self.samples.append((record["query"], record["negative"], 0.0))
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict:
        query, passage, label = self.samples[index]
        encoded = self.tokenizer(
            query,
            passage,
            padding="max_length",
            truncation=True,
            max_length=self.max_length,
            return_tensors="pt",
        )
        item = {key: value.squeeze(0) for key, value in encoded.items()}
        item["labels"] = torch.tensor(label, dtype=torch.float32)
        return item


def file_sha256(path: Path) -> str | None:
    if not path.exists():
        return None
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=192)
    parser.add_argument("--max-train", type=int, default=0, help="limite d'exemples (0 = tous)")
    parser.add_argument("--version", default="maintidoc-reranker-v1")
    args = parser.parse_args()

    random.seed(42)
    torch.manual_seed(42)
    torch.set_num_threads(max(1, (torch.get_num_threads() or 4)))

    train_records = load_jsonl(RERANKER_DATASET_DIR / "train.jsonl")
    val_records = load_jsonl(RERANKER_DATASET_DIR / "val.jsonl")
    if args.max_train:
        train_records = train_records[: args.max_train]

    tokenizer = AutoTokenizer.from_pretrained(INITIAL_RERANKER_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(INITIAL_RERANKER_MODEL, num_labels=1)
    model.train()
    train_dataset = PairDataset(train_records, tokenizer, args.max_length)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    loss_fn = torch.nn.BCEWithLogitsLoss()

    started = time.time()
    step = 0
    for epoch in range(1, args.epochs + 1):
        epoch_loss = 0.0
        for batch in train_loader:
            labels = batch.pop("labels")
            outputs = model(**batch)
            logits = outputs.logits.view(-1)
            loss = loss_fn(logits, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            epoch_loss += float(loss.item())
            step += 1
            if step % 20 == 0:
                print(
                    f"epoch {epoch} step {step}/{len(train_loader) * args.epochs} "
                    f"loss={epoch_loss / max(1, step):.4f} elapsed={time.time() - started:.0f}s",
                    flush=True,
                )
        print(f"epoch {epoch} terminee, loss moyenne={epoch_loss / max(1, len(train_loader)):.4f}", flush=True)

    ADAPTED_RERANKER_DIR.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(ADAPTED_RERANKER_DIR)
    tokenizer.save_pretrained(ADAPTED_RERANKER_DIR)

    manifest = {
        "name": "maintidoc-reranker",
        "version": args.version,
        "type": "cross-encoder",
        "base_model": INITIAL_RERANKER_MODEL,
        "model_dir": "models/reranker/current",
        "language": "multilingue (fr/en)",
        "train_examples": len(train_records),
        "val_examples": len(val_records),
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "learning_rate": args.lr,
        "max_length": args.max_length,
        "training_seconds": round(time.time() - started, 1),
        "trained_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "dataset_manifest": "data/datasets/reranker/manifest.json",
        "weights_sha256": file_sha256(ADAPTED_RERANKER_DIR / "model.safetensors")
        or file_sha256(ADAPTED_RERANKER_DIR / "pytorch_model.bin"),
        "limits": "Adaptation pedagogique ; resultats observes uniquement, aucune garantie.",
    }
    (ADAPTED_RERANKER_DIR / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
