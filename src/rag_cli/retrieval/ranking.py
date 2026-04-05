from __future__ import annotations

import math
from collections.abc import Sequence

from rag_cli.core.models import RetrievedChunk


def reciprocal_rank_fusion(rankings: Sequence[Sequence[str]], *, k: int = 60) -> dict[str, float]:
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] = scores.get(chunk_id, 0.0) + 1.0 / (k + rank)
    return scores


def normalize_score_map(scores: dict[str, float]) -> dict[str, float]:
    if not scores:
        return {}
    max_score = max(scores.values())
    if max_score <= 0.0:
        return {chunk_id: 0.0 for chunk_id in scores}
    return {chunk_id: score / max_score for chunk_id, score in scores.items()}


def sigmoid(value: float) -> float:
    clipped = max(-30.0, min(30.0, value))
    return 1.0 / (1.0 + math.exp(-clipped))


def final_score(fusion_score: float, cross_encoder_score: float, *, cross_weight: float = 0.8) -> float:
    return cross_encoder_score * cross_weight + fusion_score * (1.0 - cross_weight)


def is_grounded(results: list[RetrievedChunk], min_relevance: float) -> bool:
    if not results:
        return False
    best = results[0]
    if best.final_score >= min_relevance or best.combined_score >= min_relevance:
        return True
    if best.cross_encoder_score >= 0.72 and (best.similarity >= 0.45 or best.bm25_score >= 0.2):
        return True
    return False
