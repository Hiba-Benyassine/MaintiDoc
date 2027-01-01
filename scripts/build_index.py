"""Construit l'index multimodal local (etape 2).

Entrees :
  - data/pdfs/fine_tuning_sources/*.pdf + data/pdfs/*.pdf
  - data/fiches_internes/*.md
  - figures du jeu de donnees (data/datasets/fine_tuning/images) et figures extraites des PDF

Sorties (data/processed/index/) :
  - chunks.jsonl        passages texte (doc_id, page, element_id, droits, famille...)
  - figures.jsonl       figures/schemas indexes (doc_id, page, element_id, chemin, description)
  - figure_embeddings.npy  vecteurs CLIP normalises (compatibles texte multilingue)
  - index_meta.json     versions et compteurs
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import pymupdf  # noqa: E402
from PIL import Image  # noqa: E402

from maintidoc.config import (  # noqa: E402
    CHUNK_CHARS,
    CHUNK_OVERLAP,
    CLIP_IMAGE_MODEL,
    CLIP_TEXT_MODEL,
    DATASET_DIR,
    FICHES_DIR,
    FIGURES_DIR,
    FINE_TUNING_PDFS,
    INDEX_DIR,
    INDEX_VERSION,
    MANIFEST_PATH,
    PDF_DIR,
)

MIN_FIGURE_SIDE = 80
MAX_FIGURES_PER_DOC = 160
EXTRACT_RE = re.compile(
    r"\[(\d+)\] \(([^,\n]+), p\. (\d+)(?:, figure ([^)]+))?\)\n(.*?)(?=\n\n\[\d+\]|\n\nQuestion|\Z)",
    re.S,
)
FIGURE_PATH_RE = re.compile(r"processed/figures/[^/\s]+/(page_(\d+)_figure_(\d+))\.png")


def load_manifest() -> dict[str, dict]:
    rows: dict[str, dict] = {}
    if not MANIFEST_PATH.exists():
        return rows
    with open(MANIFEST_PATH, encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            doc_id = (row.get("doc_id") or "").strip()
            if not doc_id:
                continue
            rows[doc_id] = {
                "title": (row.get("titre") or doc_id).strip(),
                "fabricant": (row.get("fabricant") or "").strip(),
                "modele": (row.get("modele") or "").strip(),
                "famille": (row.get("famille") or "transverse").strip(),
                "equipment_ids": [e.strip() for e in (row.get("equipment_id") or "").split(";") if e.strip()],
                "langue": (row.get("langue") or "fr").strip(),
                "droits_acces": (row.get("droits_acces") or "technicien").strip(),
                "licence": (row.get("licence") or "").strip(),
            }
    return rows


def doc_meta(manifest: dict[str, dict], doc_id: str) -> dict:
    base = manifest.get(doc_id)
    if base:
        return {**base, "doc_id": doc_id}
    return {
        "doc_id": doc_id,
        "title": doc_id.replace("_", " ").replace("-", " "),
        "fabricant": "",
        "modele": "",
        "famille": "transverse",
        "equipment_ids": [],
        "langue": "fr",
        "droits_acces": "technicien",
        "licence": "usage pedagogique interne, non redistribue",
    }


def clean_doc_id(stem: str) -> str:
    return re.sub(r"\s*\(\d+\)$", "", stem).strip()


def chunk_text(text: str, size: int = CHUNK_CHARS, overlap: int = CHUNK_OVERLAP) -> list[str]:
    text = re.sub(r"[ \t]+\n", "\n", text)
    text = re.sub(r"\n{3,}", "\n\n", text).strip()
    if not text:
        return []
    chunks: list[str] = []
    start = 0
    while start < len(text):
        end = min(len(text), start + size)
        if end < len(text):
            window_start = start + size // 2
            cut = max(text.rfind("\n\n", window_start, end), text.rfind(". ", window_start, end))
            if cut > start:
                end = cut + 1
        piece = text[start:end].strip()
        if len(piece) >= 30:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return chunks


def dataset_figure_mapping(manifest: dict[str, dict]) -> dict[tuple[str, str], dict]:
    """Associe les images du jeu de donnees aux figures documentaires citees."""
    mapping: dict[tuple[str, str], dict] = {}
    for split in ("train", "val", "test"):
        path = DATASET_DIR / f"maintidoc_{split}.json"
        if not path.exists():
            continue
        for example in json.loads(path.read_text(encoding="utf-8")):
            images = example.get("images") or []
            if not images:
                continue
            user_content = next((m.get("content", "") for m in example.get("messages", []) if m.get("role") == "user"), "")
            for _idx, source, page, fig_path, body in EXTRACT_RE.findall(user_content):
                match = FIGURE_PATH_RE.search(fig_path or "")
                if not match:
                    continue
                element_id = match.group(1)
                doc_id = clean_doc_id(Path(source.strip()).stem)
                image_path = DATASET_DIR / images[0]
                if not image_path.exists():
                    continue
                description = re.sub(
                    r"^Description visuelle g[ée]n[ée]r[ée]e, [àa] confirmer avec le manuel\s*:\s*",
                    "",
                    body.strip(),
                    flags=re.I,
                ).strip()
                mapping[(doc_id, element_id)] = {
                    "doc_id": doc_id,
                    "page": int(page),
                    "element_id": element_id,
                    "image_path": image_path.relative_to(ROOT).as_posix(),
                    "visual_description": description[:1500],
                }
    return mapping


def extract_text_chunks(manifest: dict[str, dict]) -> list[dict]:
    chunks: list[dict] = []
    seen: set[str] = set()
    pdf_paths: list[Path] = []
    for folder in (FINE_TUNING_PDFS, PDF_DIR):
        if folder.exists():
            pdf_paths.extend(sorted(folder.glob("*.pdf")))
    for pdf_path in pdf_paths:
        if pdf_path.name in seen:
            continue
        seen.add(pdf_path.name)
        doc_id = clean_doc_id(pdf_path.stem)
        meta = doc_meta(manifest, doc_id)
        try:
            pdf = pymupdf.open(pdf_path)
        except Exception as error:  # PDF illisible : ignore et journalise
            print(f"[warn] PDF ignore {pdf_path.name}: {error}")
            continue
        with pdf:
            for page_number, page in enumerate(pdf, start=1):
                text = page.get_text("text") or ""
                for chunk_index, piece in enumerate(chunk_text(text), start=1):
                    chunks.append(
                        {
                            "chunk_id": f"{doc_id}_p{page_number}_c{chunk_index}",
                            "doc_id": doc_id,
                            "page": page_number,
                            "element_id": f"p{page_number}_c{chunk_index}",
                            "text": piece,
                            "type": "text",
                            "source_file": pdf_path.name,
                            **meta,
                        }
                    )
    for md_path in sorted(FICHES_DIR.glob("*.md")):
        doc_id = clean_doc_id(md_path.stem)
        meta = doc_meta(manifest, doc_id)
        text = md_path.read_text(encoding="utf-8")
        for chunk_index, piece in enumerate(chunk_text(text), start=1):
            chunks.append(
                {
                    "chunk_id": f"{doc_id}_p1_c{chunk_index}",
                    "doc_id": doc_id,
                    "page": 1,
                    "element_id": f"p1_c{chunk_index}",
                    "text": piece,
                    "type": "text",
                    "source_file": md_path.name,
                    **meta,
                }
            )
    return chunks


def extract_dataset_chunks(manifest: dict[str, dict]) -> list[dict]:
    """Ajoute les extraits verifies du corpus (texte, tableaux, descriptions de figures).

    Ces extraits proviennent des memes documents PDF ; ils apportent une granularite
    fine (page, tableau, figure) et les descriptions visuelles deja citees.
    """
    chunks: list[dict] = []
    seen: set[tuple[str, int, str]] = set()
    for split in ("train", "val", "test"):
        path = DATASET_DIR / f"maintidoc_{split}.json"
        if not path.exists():
            continue
        for example in json.loads(path.read_text(encoding="utf-8")):
            user_content = next(
                (m.get("content", "") for m in example.get("messages", []) if m.get("role") == "user"), ""
            )
            if "Extraits" not in user_content:
                continue
            blocks = EXTRACT_RE.findall(user_content)
            for idx, source, page, fig_path, body in blocks:
                source = source.strip()
                page_int = int(page)
                doc_id = clean_doc_id(Path(source).stem)
                text = body.strip()
                if len(text) < 30:
                    continue
                digest = hashlib.md5(text.encode("utf-8")).hexdigest()
                key = (doc_id, page_int, digest)
                if key in seen:
                    continue
                seen.add(key)
                meta = doc_meta(manifest, doc_id)
                figure_match = FIGURE_PATH_RE.search(fig_path or "")
                element_id = figure_match.group(1) if figure_match else f"p{page_int}_x{idx}"
                chunks.append(
                    {
                        "chunk_id": f"{doc_id}_p{page_int}_{element_id}",
                        "doc_id": doc_id,
                        "page": page_int,
                        "element_id": element_id,
                        "text": text[:1800],
                        "type": "text",
                        "source_file": source,
                        **meta,
                    }
                )
    return chunks


def extract_figures(manifest: dict[str, dict], dataset_figures: dict[tuple[str, str], dict]) -> list[dict]:
    figures: list[dict] = []
    indexed: set[tuple[str, str]] = set()

    # 1) Figures du jeu de donnees (avec description visuelle verifiee)
    for (doc_id, element_id), record in sorted(dataset_figures.items()):
        meta = doc_meta(manifest, doc_id)
        figures.append(
            {
                "figure_id": f"{doc_id}_{element_id}",
                "doc_id": doc_id,
                "page": record["page"],
                "element_id": element_id,
                "image_path": record["image_path"],
                "caption": record["visual_description"][:400],
                "visual_description": record["visual_description"],
                "type": "figure",
                "source_file": f"{doc_id}.pdf",
                **meta,
            }
        )
        indexed.add((doc_id, element_id))

    # 2) Figures extraites des PDF (hors figures deja couvertes)
    seen_pdfs: set[str] = set()
    for pdf_path in sorted(FINE_TUNING_PDFS.glob("*.pdf")) if FINE_TUNING_PDFS.exists() else []:
        if pdf_path.name in seen_pdfs:
            continue
        seen_pdfs.add(pdf_path.name)
        doc_id = clean_doc_id(pdf_path.stem)
        meta = doc_meta(manifest, doc_id)
        out_dir = FIGURES_DIR / doc_id
        out_dir.mkdir(parents=True, exist_ok=True)
        try:
            pdf = pymupdf.open(pdf_path)
        except Exception:
            continue
        added = 0
        with pdf:
            for page_number, page in enumerate(pdf, start=1):
                counter = 0
                hashes: set[str] = set()
                page_text = re.sub(r"\s+", " ", page.get_text("text") or "").strip()
                for image in page.get_images(full=True):
                    xref = image[0]
                    try:
                        info = pdf.extract_image(xref)
                    except Exception:
                        continue
                    if info.get("width", 0) < MIN_FIGURE_SIDE or info.get("height", 0) < MIN_FIGURE_SIDE:
                        continue
                    data = info["image"]
                    digest = hashlib.sha1(data).hexdigest()
                    if digest in hashes:
                        continue
                    hashes.add(digest)
                    counter += 1
                    element_id = f"page_{page_number}_figure_{counter}"
                    if (doc_id, element_id) in indexed:
                        continue
                    target = out_dir / f"{element_id}.{info.get('ext', 'png')}"
                    if not target.exists():
                        target.write_bytes(data)
                    figures.append(
                        {
                            "figure_id": f"{doc_id}_{element_id}",
                            "doc_id": doc_id,
                            "page": page_number,
                            "element_id": element_id,
                            "image_path": target.relative_to(ROOT).as_posix(),
                            "caption": page_text[:300],
                            "visual_description": "",
                            "type": "figure",
                            "source_file": pdf_path.name,
                            **meta,
                        }
                    )
                    indexed.add((doc_id, element_id))
                    added += 1
                    if added >= MAX_FIGURES_PER_DOC:
                        break
                if added >= MAX_FIGURES_PER_DOC:
                    break
    return figures


def embed_figures(figures: list[dict]) -> tuple[list[dict], np.ndarray]:
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer(CLIP_IMAGE_MODEL)
    kept: list[dict] = []
    vectors: list[np.ndarray] = []
    batch_images: list[Image.Image] = []
    batch_records: list[dict] = []
    batch_size = 32

    def flush() -> None:
        if not batch_images:
            return
        embeddings = model.encode(
            batch_images, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False
        )
        vectors.extend(np.asarray(embeddings, dtype=np.float32))
        kept.extend(batch_records)
        batch_images.clear()
        batch_records.clear()

    for figure in figures:
        path = ROOT / figure["image_path"]
        try:
            with Image.open(path) as image:
                rgb = image.convert("RGB")
                rgb.thumbnail((512, 512))
                batch_images.append(rgb.copy())
                batch_records.append(figure)
        except Exception as error:
            print(f"[warn] figure ignoree {path}: {error}")
            continue
        if len(batch_images) >= batch_size:
            flush()
    flush()
    if not kept:
        return [], np.zeros((0, 512), dtype=np.float32)
    return kept, np.vstack(vectors).astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--skip-figures", action="store_true")
    args = parser.parse_args()
    started = time.time()
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    manifest = load_manifest()

    print("1/4 Extraction du texte des PDF et fiches internes...")
    chunks = extract_text_chunks(manifest)
    dataset_chunks = extract_dataset_chunks(manifest)
    chunks.extend(dataset_chunks)
    with open(INDEX_DIR / "chunks.jsonl", "w", encoding="utf-8") as handle:
        for chunk in chunks:
            handle.write(json.dumps(chunk, ensure_ascii=False) + "\n")
    print(f"    {len(chunks)} passages texte (dont {len(dataset_chunks)} extraits verifies du corpus)")

    if args.skip_figures:
        figures, embeddings = [], np.zeros((0, 512), dtype=np.float32)
    else:
        print("2/4 Extraction des figures et schemas...")
        dataset_figures = dataset_figure_mapping(manifest)
        figures = extract_figures(manifest, dataset_figures)
        print(f"    {len(figures)} figures candidates")
        print("3/4 Calcul des vecteurs CLIP des figures (CPU)...")
        figures, embeddings = embed_figures(figures)
        print(f"    {len(figures)} figures indexees, embeddings {embeddings.shape}")

    with open(INDEX_DIR / "figures.jsonl", "w", encoding="utf-8") as handle:
        for figure in figures:
            handle.write(json.dumps(figure, ensure_ascii=False) + "\n")
    np.save(INDEX_DIR / "figure_embeddings.npy", embeddings)

    meta = {
        "index_version": INDEX_VERSION,
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "duration_seconds": round(time.time() - started, 1),
        "text_chunks": len(chunks),
        "figures": len(figures),
        "documents": len({chunk["doc_id"] for chunk in chunks}),
        "text_index": "bm25-local",
        "image_model": CLIP_IMAGE_MODEL,
        "text_image_model": CLIP_TEXT_MODEL,
        "chunk_chars": CHUNK_CHARS,
        "chunk_overlap": CHUNK_OVERLAP,
        "manifest_sha256": hashlib.sha256(MANIFEST_PATH.read_bytes()).hexdigest() if MANIFEST_PATH.exists() else None,
    }
    (INDEX_DIR / "index_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
