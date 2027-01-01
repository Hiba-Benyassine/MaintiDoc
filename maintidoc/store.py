"""Index multimodal local : passages texte (BM25) + figures (CLIP multilingue)."""
from __future__ import annotations

import io
import json
import math
import re
import threading
import time
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

import numpy as np

from .config import (
    CHUNK_CHARS,
    CHUNK_OVERLAP,
    CLIP_IMAGE_MODEL,
    CLIP_TEXT_MODEL,
    INDEX_DIR,
    INDEX_VERSION,
    ROOT,
)
from .textutil import chunk_text, tokenize

_LOCK = threading.RLock()
_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")


def _clean(text: str | None) -> str:
    return _CTRL_RE.sub(" ", text or "")


class IndexNotBuilt(RuntimeError):
    pass


def index_exists() -> bool:
    return (INDEX_DIR / "chunks.jsonl").exists() and (INDEX_DIR / "index_meta.json").exists()


def index_meta() -> dict:
    path = INDEX_DIR / "index_meta.json"
    if not path.exists():
        return {"index_version": INDEX_VERSION, "built": False}
    return json.loads(path.read_text(encoding="utf-8"))


class BM25:
    def __init__(self, texts: list[str], doc_ids: list[str], k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_ids = doc_ids
        self.n = len(texts)
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.doc_len = np.zeros(self.n, dtype=np.float32)
        df: Counter[str] = Counter()
        for idx, text in enumerate(texts):
            tokens = tokenize(text)
            self.doc_len[idx] = len(tokens)
            counts = Counter(tokens)
            for term, freq in counts.items():
                self.postings[term].append((idx, freq))
                df[term] += 1
        self.avgdl = float(self.doc_len.mean()) if self.n else 1.0
        self.idf = {
            term: math.log(1.0 + (self.n - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()
        }

    def search(self, query: str, mask: np.ndarray, top_k: int = 10) -> list[tuple[int, float]]:
        scores: dict[int, float] = {}
        for term in set(tokenize(query)):
            postings = self.postings.get(term)
            if not postings:
                continue
            idf = self.idf[term]
            for idx, freq in postings:
                if not mask[idx]:
                    continue
                dl = float(self.doc_len[idx])
                denom = freq + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl)
                scores[idx] = scores.get(idx, 0.0) + idf * (freq * (self.k1 + 1.0)) / denom
        ranked = sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
        return ranked[:top_k]


class IndexStore:
    def __init__(self, index_dir: Path = INDEX_DIR):
        self.index_dir = index_dir
        chunks_path = index_dir / "chunks.jsonl"
        if not chunks_path.exists():
            raise IndexNotBuilt("Index absent. Lancez : python scripts/build_index.py")
        self.chunks: list[dict] = [json.loads(line) for line in chunks_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        for chunk in self.chunks:
            chunk["text"] = _clean(chunk.get("text"))
        figures_path = index_dir / "figures.jsonl"
        self.figures: list[dict] = (
            [json.loads(line) for line in figures_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            if figures_path.exists()
            else []
        )
        for figure in self.figures:
            figure["caption"] = _clean(figure.get("caption"))
            figure["visual_description"] = _clean(figure.get("visual_description"))
        emb_path = index_dir / "figure_embeddings.npy"
        if emb_path.exists() and self.figures:
            self.figure_embeddings = np.load(emb_path).astype(np.float32)
            if self.figure_embeddings.shape[0] != len(self.figures):
                self.figures = self.figures[: self.figure_embeddings.shape[0]]
        else:
            self.figure_embeddings = np.zeros((0, 512), dtype=np.float32)
        self.chunk_doc_ids = [c["doc_id"] for c in self.chunks]
        self.chunk_levels = [c.get("droits_acces", "technicien") for c in self.chunks]
        self.chunk_equipment = [set(c.get("equipment_ids") or []) for c in self.chunks]
        self.figure_doc_ids = [f["doc_id"] for f in self.figures]
        self.figure_levels = [f.get("droits_acces", "technicien") for f in self.figures]
        self.figure_equipment = [set(f.get("equipment_ids") or []) for f in self.figures]
        self.bm25 = BM25([c["text"] for c in self.chunks], self.chunk_doc_ids)
        self.meta = index_meta()
        self.loaded_at = time.time()

    # --- filtres d'acces ---
    def _chunk_mask(
        self,
        allowed_levels: tuple[str, ...],
        doc_ids: list[str] | None = None,
        famille: str | None = None,
        equipment_id: str | None = None,
    ) -> np.ndarray:
        mask = np.array(
            [
                level in allowed_levels and (doc_ids is None or doc in doc_ids) and (famille is None or c.get("famille") == famille)
                for c, level, doc in zip(self.chunks, self.chunk_levels, self.chunk_doc_ids)
            ],
            dtype=bool,
        )
        if equipment_id:
            equipment_mask = mask & np.array(
                [equipment_id.upper() in {e.upper() for e in eqs} for eqs in self.chunk_equipment], dtype=bool
            )
            if equipment_mask.any():
                mask = equipment_mask
        return mask

    def _figure_mask(
        self,
        allowed_levels: tuple[str, ...],
        doc_ids: list[str] | None = None,
        famille: str | None = None,
        equipment_id: str | None = None,
    ) -> np.ndarray:
        mask = np.array(
            [
                level in allowed_levels and (doc_ids is None or doc in doc_ids) and (famille is None or f.get("famille") == famille)
                for f, level, doc in zip(self.figures, self.figure_levels, self.figure_doc_ids)
            ],
            dtype=bool,
        )
        if equipment_id:
            equipment_mask = mask & np.array(
                [equipment_id.upper() in {e.upper() for e in eqs} for eqs in self.figure_equipment], dtype=bool
            )
            if equipment_mask.any():
                mask = equipment_mask
        return mask

    # --- recherche texte ---
    def search_text(
        self,
        query: str,
        allowed_levels: tuple[str, ...],
        top_k: int = 10,
        doc_ids: list[str] | None = None,
        famille: str | None = None,
        equipment_id: str | None = None,
    ) -> list[dict]:
        mask = self._chunk_mask(allowed_levels, doc_ids, famille, equipment_id)
        results: list[dict] = []
        for idx, score in self.bm25.search(query, mask, top_k=top_k):
            chunk = self.chunks[idx]
            results.append(
                {
                    "item_id": chunk["chunk_id"],
                    "kind": "text",
                    "text": chunk["text"],
                    "score": float(score),
                    "document_id": chunk["doc_id"],
                    "page": chunk.get("page"),
                    "element_id": chunk.get("element_id"),
                    "source_file": chunk.get("source_file"),
                    "title": chunk.get("title"),
                    "figure_path": None,
                    "famille": chunk.get("famille"),
                    "equipment_ids": chunk.get("equipment_ids", []),
                }
            )
        return results

    # --- recherche texte-image (CLIP multilingue) ---
    @staticmethod
    @lru_cache(maxsize=1)
    def _text_encoder():
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(CLIP_TEXT_MODEL)

    @staticmethod
    @lru_cache(maxsize=1)
    def _image_encoder():
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(CLIP_IMAGE_MODEL)

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        vectors = self._text_encoder().encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return np.asarray(vectors, dtype=np.float32)

    def encode_image(self, image_bytes: bytes) -> np.ndarray | None:
        from PIL import Image

        try:
            with Image.open(io.BytesIO(image_bytes)) as image:
                rgb = image.convert("RGB")
                rgb.thumbnail((512, 512))
                vector = self._image_encoder().encode([rgb], normalize_embeddings=True, show_progress_bar=False)
                return np.asarray(vector, dtype=np.float32)[0]
        except Exception:
            return None

    def search_figures(
        self,
        query_texts: list[str],
        allowed_levels: tuple[str, ...],
        top_k: int = 8,
        image_bytes: bytes | None = None,
        doc_ids: list[str] | None = None,
        famille: str | None = None,
        equipment_id: str | None = None,
    ) -> list[dict]:
        if not self.figures or self.figure_embeddings.shape[0] == 0:
            return []
        queries = [q for q in query_texts if q and q.strip()]
        if not queries:
            return []
        mask = self._figure_mask(allowed_levels, doc_ids, famille, equipment_id)
        if not mask.any():
            return []
        text_vec = self.encode_texts(queries).mean(axis=0)
        norm = np.linalg.norm(text_vec)
        if norm > 0:
            text_vec = text_vec / norm
        scores = self.figure_embeddings @ text_vec
        if image_bytes:
            image_vec = self.encode_image(image_bytes)
            if image_vec is not None:
                scores = 0.5 * scores + 0.5 * (self.figure_embeddings @ image_vec)
        scores = np.where(mask, scores, -1.0)
        order = np.argsort(-scores)[:top_k]
        results: list[dict] = []
        for idx in order:
            if scores[idx] < -0.5:
                continue
            figure = self.figures[int(idx)]
            description = figure.get("visual_description") or figure.get("caption") or ""
            text = f"{figure.get('title', '')} - page {figure.get('page')} : {description}".strip(" -:")
            results.append(
                {
                    "item_id": figure["figure_id"],
                    "kind": "figure",
                    "text": text,
                    "score": float(scores[idx]),
                    "document_id": figure["doc_id"],
                    "page": figure.get("page"),
                    "element_id": figure.get("element_id"),
                    "source_file": figure.get("source_file"),
                    "title": figure.get("title"),
                    "figure_path": figure.get("image_path"),
                    "famille": figure.get("famille"),
                    "equipment_ids": figure.get("equipment_ids", []),
                }
            )
        return results

    # --- ajout d'un PDF utilisateur ---
    def add_pdf(self, pdf_bytes: bytes, filename: str, droits_acces: str = "technicien", famille: str = "transverse") -> int:
        import pymupdf

        doc_id = Path(filename).stem.replace(" ", "_")
        added = 0
        with _LOCK:
            with pymupdf.open(stream=pdf_bytes, filetype="pdf") as pdf:
                new_chunks: list[dict] = []
                for page_number, page in enumerate(pdf, start=1):
                    text = page.get_text("text") or ""
                    for chunk_index, piece in enumerate(
                        chunk_text(text, CHUNK_CHARS, CHUNK_OVERLAP), start=1
                    ):
                        new_chunks.append(
                            {
                                "chunk_id": f"{doc_id}_p{page_number}_c{chunk_index}",
                                "doc_id": doc_id,
                                "page": page_number,
                                "element_id": f"p{page_number}_c{chunk_index}",
                                "text": piece,
                                "type": "text",
                                "source_file": filename,
                                "title": filename,
                                "fabricant": "",
                                "modele": "",
                                "famille": famille,
                                "equipment_ids": [],
                                "langue": "fr",
                                "droits_acces": droits_acces,
                                "licence": "document utilisateur local",
                            }
                        )
            existing_ids = {c["chunk_id"] for c in self.chunks}
            fresh = [c for c in new_chunks if c["chunk_id"] not in existing_ids]
            if fresh:
                with open(self.index_dir / "chunks.jsonl", "a", encoding="utf-8") as handle:
                    for chunk in fresh:
                        handle.write(json.dumps(chunk, ensure_ascii=False) + "\n")
                added = len(fresh)
                meta = self.meta or {}
                meta["text_chunks"] = len(self.chunks) + added
                meta["documents"] = len({c["doc_id"] for c in self.chunks} | {doc_id})
                (self.index_dir / "index_meta.json").write_text(
                    json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
                )
                reload_store()
        return added

    def stats(self) -> dict:
        return {
            "index_version": self.meta.get("index_version", INDEX_VERSION),
            "built_at": self.meta.get("built_at"),
            "text_chunks": len(self.chunks),
            "figures": len(self.figures),
            "documents": len({c["doc_id"] for c in self.chunks}),
            "families": sorted({c.get("famille", "transverse") for c in self.chunks}),
            "text_index": "BM25 local",
            "image_model": CLIP_IMAGE_MODEL,
            "text_image_model": CLIP_TEXT_MODEL,
            "index_dir": str(self.index_dir.relative_to(ROOT)) if self.index_dir.is_relative_to(ROOT) else str(self.index_dir),
        }


_store: IndexStore | None = None
_store_lock = threading.RLock()


def get_store() -> IndexStore:
    global _store
    with _store_lock:
        if _store is None:
            _store = IndexStore()
        return _store


def reload_store() -> None:
    global _store
    with _store_lock:
        _store = None
