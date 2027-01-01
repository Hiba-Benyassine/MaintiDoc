"""L2.2 : pipeline RAG multimodal (texte + figures CLIP, fusion RRF, reranking)."""
from __future__ import annotations

from . import reranker
from .config import RERANK_CANDIDATES
from .store import IndexStore, get_store


def rrf_fuse(result_lists: list[list[dict]], k: int = 60, weights: list[float] | None = None) -> list[dict]:
    """Fusion Reciprocal Rank Fusion de plusieurs listes classees."""
    merged: dict[str, dict] = {}
    weights = weights or [1.0] * len(result_lists)
    for results, weight in zip(result_lists, weights):
        for rank, item in enumerate(results, start=1):
            key = item["item_id"]
            if key not in merged:
                merged[key] = {**item, "rrf_score": 0.0, "ranks": []}
            merged[key]["rrf_score"] += weight / (k + rank)
            merged[key]["ranks"].append(rank)
    return sorted(merged.values(), key=lambda item: item["rrf_score"], reverse=True)


class MultimodalRetriever:
    def __init__(self, store: IndexStore | None = None):
        self.store = store or get_store()

    def retrieve(
        self,
        query: str,
        allowed_levels: tuple[str, ...],
        reranker_mode: str = "adapted",
        top_k: int = 5,
        include_images: bool = True,
        visual_description: str | None = None,
        image_bytes: bytes | None = None,
        doc_ids: list[str] | None = None,
        famille: str | None = None,
        equipment_id: str | None = None,
    ) -> tuple[list[dict], dict]:
        query = (query or "").strip()
        text_query = query
        if visual_description:
            text_query = f"{query} {visual_description}".strip()

        text_results = self.store.search_text(
            query, allowed_levels=allowed_levels, top_k=15, doc_ids=doc_ids, famille=famille, equipment_id=equipment_id
        )
        if visual_description:
            extra = self.store.search_text(
                visual_description,
                allowed_levels=allowed_levels,
                top_k=8,
                doc_ids=doc_ids,
                famille=famille,
                equipment_id=equipment_id,
            )
            text_results = rrf_fuse([text_results, extra])[:12]

        image_results: list[dict] = []
        if include_images and allowed_levels:
            image_queries = [q for q in (query, visual_description) if q]
            if image_queries:
                image_results = self.store.search_figures(
                    image_queries,
                    allowed_levels=allowed_levels,
                    top_k=8,
                    image_bytes=image_bytes,
                    doc_ids=doc_ids,
                    famille=famille,
                    equipment_id=equipment_id,
                )

        multimodal = bool(image_results) and bool(visual_description or image_bytes)
        if image_results:
            # La recherche texte-image pese plus fort quand une image accompagne la question.
            fused = rrf_fuse([text_results, image_results], weights=[1.0, 1.0 if multimodal else 0.5])
        else:
            fused = text_results
        candidates = fused[:RERANK_CANDIDATES]
        mode = reranker_mode if reranker_mode in reranker.MODES else "initial"
        rerank_applied = False
        if candidates and mode != "none":
            scores = reranker.score_pairs(mode, text_query, [candidate["text"] for candidate in candidates])
            if scores is not None:
                for candidate, score in zip(candidates, scores):
                    candidate["rerank_score"] = float(score)
                candidates.sort(key=lambda item: item.get("rerank_score", 0.0), reverse=True)
                rerank_applied = True

        final_items = candidates[:top_k]
        info = {
            "reranker": reranker.info(mode) if rerank_applied else reranker.info("none"),
            "rerank_applied": rerank_applied,
            "candidates_fused": len(fused),
            "text_hits": len(text_results),
            "image_hits": len(image_results),
        }
        return final_items, info
