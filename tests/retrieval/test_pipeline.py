from pathlib import Path

from rag_cli.core.config import Settings
from rag_cli.retrieval.lexical import BM25Index
from rag_cli.core.models import DocumentChunk, to_retrieved_chunk
from rag_cli.retrieval.pipeline import HybridRetriever


def _settings() -> Settings:
    return Settings(
        google_api_key="test",
        chat_model="test",
        embedding_model="test",
        cross_encoder_model="test-model",
        cross_encoder_device="",
        docs_dir=Path("."),
        chroma_dir=Path("."),
        collection_name="test",
        top_k=2,
        fetch_k=3,
        bm25_fetch_k=3,
        cross_encoder_top_k=3,
        rrf_k=60,
        min_relevance=0.33,
        max_recent_turns=6,
    )


def _chunk(chunk_id: str, body: str) -> DocumentChunk:
    return DocumentChunk(
        chunk_id=chunk_id,
        source_file="204_ru.docx",
        source_path="204_ru.docx",
        text=body,
        body=body,
        section_path="Rules",
        block_start=1,
        block_end=2,
    )


class FakeVectorStore:
    def __init__(self, dense_results, all_chunks) -> None:
        self._dense_results = dense_results
        self._all_chunks = all_chunks

    def dense_search(self, query: str, *, fetch_k: int):
        return self._dense_results[:fetch_k]

    def load_all_chunks(self):
        return list(self._all_chunks)


class FakeReranker:
    def __init__(self, scores_by_id: dict[str, float]) -> None:
        self.scores_by_id = scores_by_id

    def score(self, query: str, chunks):
        return [self.scores_by_id[chunk.chunk_id] for chunk in chunks]


class NullReranker:
    def score(self, query: str, chunks):
        return None


def test_bm25_prefers_exact_lexical_match():
    index = BM25Index(
        [
            _chunk("c1", "Апелляция подается в течение 30 минут."),
            _chunk("c2", "Общие правила проведения тестирования."),
        ]
    )

    results = index.search("срок апелляция 30 минут", top_n=2)

    assert results[0].chunk_id == "c1"
    assert results[0].bm25_score > 0.0


def test_hybrid_retriever_uses_cross_encoder_for_final_order():
    first = _chunk("c1", "Общие правила тестирования без ответа на вопрос.")
    second = _chunk("c2", "Апелляция подается в течение 30 минут после завершения тестирования.")
    dense_results = [
        to_retrieved_chunk(first, distance=0.08, similarity=0.92, dense_rank=1),
        to_retrieved_chunk(second, distance=0.31, similarity=0.69, dense_rank=2),
    ]
    retriever = HybridRetriever(
        _settings(),
        FakeVectorStore(dense_results, [first, second]),
        reranker=FakeReranker({"c1": 0.12, "c2": 0.95}),
    )

    results = retriever.search("какой срок подачи апелляции", top_k=2)

    assert results[0].chunk_id == "c2"
    assert results[0].cross_encoder_score > results[1].cross_encoder_score
    assert results[0].bm25_score >= results[1].bm25_score


def test_hybrid_retriever_falls_back_to_fusion_when_cross_encoder_is_unavailable():
    first = _chunk("c1", "Апелляция подается в течение 30 минут.")
    second = _chunk("c2", "Общие правила проведения тестирования.")
    dense_results = [
        to_retrieved_chunk(first, distance=0.06, similarity=0.94, dense_rank=1),
        to_retrieved_chunk(second, distance=0.28, similarity=0.72, dense_rank=2),
    ]
    retriever = HybridRetriever(
        _settings(),
        FakeVectorStore(dense_results, [first, second]),
        reranker=NullReranker(),
    )

    results = retriever.search("срок подачи апелляции", top_k=2)

    assert results[0].chunk_id == "c1"
    assert results[0].final_score == results[0].fusion_score
    assert all(result.cross_encoder_score == 0.0 for result in results)
