from __future__ import annotations

from rag_cli.core.config import Settings
from rag_cli.retrieval.lexical import BM25Index
from rag_cli.core.models import RetrievedChunk
from rag_cli.retrieval.ranking import final_score, normalize_score_map, reciprocal_rank_fusion
from rag_cli.retrieval.reranker import CrossEncoderReranker
from rag_cli.retrieval.vector_store import LocalVectorStore


class HybridRetriever:
    def __init__(
        self,
        settings: Settings,
        vector_store: LocalVectorStore,
        *,
        reranker: CrossEncoderReranker | None = None,
    ) -> None:
        self.settings = settings
        self.vector_store = vector_store
        self.reranker = reranker or CrossEncoderReranker(settings)
        self._bm25_index: BM25Index | None = None

    def invalidate(self) -> None:
        self._bm25_index = None

    def search(self, query: str, *, top_k: int) -> list[RetrievedChunk]:
        dense_results = self.vector_store.dense_search(
            query,
            fetch_k=max(self.settings.fetch_k, top_k),
        )
        bm25_results = self._ensure_bm25_index().search(
            query,
            top_n=max(self.settings.bm25_fetch_k, top_k),
        )

        candidates = self._merge_candidates(dense_results, bm25_results)
        if not candidates:
            return []

        dense_ranking = [chunk.chunk_id for chunk in dense_results]
        bm25_ranking = [chunk.chunk_id for chunk in bm25_results]
        fusion_scores = normalize_score_map(reciprocal_rank_fusion([dense_ranking, bm25_ranking], k=self.settings.rrf_k))
        fusion_sorted_ids = sorted(
            candidates,
            key=lambda chunk_id: (
                fusion_scores.get(chunk_id, 0.0),
                candidates[chunk_id].similarity,
                candidates[chunk_id].bm25_score,
            ),
            reverse=True,
        )

        for rank, chunk_id in enumerate(fusion_sorted_ids, start=1):
            candidate = candidates[chunk_id]
            candidate.fusion_rank = rank
            candidate.fusion_score = fusion_scores.get(chunk_id, 0.0)

        rerank_limit = min(max(self.settings.cross_encoder_top_k, top_k), len(fusion_sorted_ids))
        rerank_ids = fusion_sorted_ids[:rerank_limit]
        rerank_chunks = [candidates[chunk_id] for chunk_id in rerank_ids]
        cross_encoder_scores = self.reranker.score(query, rerank_chunks)

        if cross_encoder_scores is None or len(cross_encoder_scores) != len(rerank_chunks):
            for candidate in candidates.values():
                candidate.final_score = candidate.fusion_score
                candidate.combined_score = candidate.final_score
        else:
            for chunk, cross_encoder_score in zip(rerank_chunks, cross_encoder_scores):
                chunk.cross_encoder_score = cross_encoder_score
                chunk.final_score = final_score(chunk.fusion_score, cross_encoder_score)
                chunk.combined_score = chunk.final_score

            for chunk_id in fusion_sorted_ids[rerank_limit:]:
                candidate = candidates[chunk_id]
                candidate.final_score = final_score(candidate.fusion_score, 0.0)
                candidate.combined_score = candidate.final_score

        ranked = sorted(
            candidates.values(),
            key=lambda item: (
                item.final_score,
                item.cross_encoder_score,
                item.fusion_score,
                item.similarity,
                item.bm25_score,
            ),
            reverse=True,
        )
        return ranked[:top_k]

    def _ensure_bm25_index(self) -> BM25Index:
        if self._bm25_index is None:
            self._bm25_index = BM25Index(self.vector_store.load_all_chunks())
        return self._bm25_index

    @staticmethod
    def _merge_candidates(
        dense_results: list[RetrievedChunk],
        bm25_results: list[RetrievedChunk],
    ) -> dict[str, RetrievedChunk]:
        candidates: dict[str, RetrievedChunk] = {}
        for rank, chunk in enumerate(dense_results, start=1):
            chunk.dense_rank = rank
            candidates[chunk.chunk_id] = chunk

        for rank, chunk in enumerate(bm25_results, start=1):
            candidate = candidates.get(chunk.chunk_id)
            if candidate is None:
                chunk.bm25_rank = rank
                candidates[chunk.chunk_id] = chunk
                continue

            candidate.bm25_rank = rank
            candidate.bm25_score = chunk.bm25_score

        return candidates
