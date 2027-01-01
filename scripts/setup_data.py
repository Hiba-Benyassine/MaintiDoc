"""Copie le corpus fourni vers les emplacements attendus du projet.

Source : "Nouveau dossier (3)/Datas et les pdfs pour le fine tuning"
Cibles :
  - data/pdfs/fine_tuning_sources/   (PDF sources)
  - data/datasets/fine_tuning/       (JSON, manifestes, images extraites de images.zip)
  - data/documents/manifest.csv      (manifeste documentaire)
"""
from __future__ import annotations

import argparse
import json
import shutil
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT / "Nouveau dossier (3)" / "Datas et les pdfs pour le fine tuning"
PDF_DEST = ROOT / "data" / "pdfs" / "fine_tuning_sources"
DATASET_DEST = ROOT / "data" / "datasets" / "fine_tuning"


def setup(source: Path = DEFAULT_SOURCE) -> dict:
    if not source.exists():
        raise FileNotFoundError(f"Dossier source introuvable : {source}")
    PDF_DEST.mkdir(parents=True, exist_ok=True)
    DATASET_DEST.mkdir(parents=True, exist_ok=True)

    copied_pdfs = 0
    copied_files = 0
    for item in sorted(source.iterdir()):
        if not item.is_file():
            continue
        if item.suffix.lower() == ".pdf":
            dest = PDF_DEST / item.name
            if not dest.exists() or dest.stat().st_size != item.stat().st_size:
                shutil.copy2(item, dest)
            copied_pdfs += 1
        elif item.suffix.lower() == ".json":
            dest = DATASET_DEST / item.name
            if not dest.exists() or dest.stat().st_size != item.stat().st_size:
                shutil.copy2(item, dest)
            copied_files += 1
        elif item.name == "manifest.csv":
            shutil.copy2(item, DATASET_DEST / item.name)
            shutil.copy2(item, ROOT / "data" / "documents" / "manifest.csv")
            copied_files += 1
        elif item.name == "images.zip":
            images_dir = DATASET_DEST / "images"
            images_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(item) as archive:
                for member in archive.namelist():
                    if member.endswith("/"):
                        continue
                    target = DATASET_DEST / member
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if not target.exists():
                        with archive.open(member) as src, open(target, "wb") as dst:
                            shutil.copyfileobj(src, dst)

    summary = {
        "pdfs": copied_pdfs,
        "dataset_files": copied_files,
        "images": len(list((DATASET_DEST / "images").glob("*"))) if (DATASET_DEST / "images").exists() else 0,
        "pdf_dest": str(PDF_DEST),
        "dataset_dest": str(DATASET_DEST),
    }
    (DATASET_DEST / "placement.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    args = parser.parse_args()
    print(json.dumps(setup(args.source), ensure_ascii=False, indent=2))
