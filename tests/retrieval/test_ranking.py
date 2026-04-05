from rag_cli.core.models import RetrievedChunk
from rag_cli.retrieval.ranking import final_score, is_grounded, reciprocal_rank_fusion, sigmoid


def test_reciprocal_rank_fusion_rewards_shared_candidates():
    scores = reciprocal_rank_fusion([["c1", "c2"], ["c2", "c1"]], k=60)
    assert scores["c1"] > 0.0
    assert scores["c2"] > 0.0


def test_grounding_guard_rejects_weak_match():
    chunk = RetrievedChunk(
        chunk_id="c1",
        source_file="204_ru.docx",
        source_path="204_ru.docx",
        text="Source: 204_ru.docx",
        body="General testing rules.",
        section_path="Rules",
        block_start=1,
        block_end=2,
        distance=0.7,
        similarity=0.3,
        bm25_score=0.0,
        cross_encoder_score=0.2,
        final_score=final_score(0.2, 0.2),
        combined_score=final_score(0.2, 0.2),
    )

    assert not is_grounded([chunk], min_relevance=0.33)


def test_sigmoid_normalizes_cross_encoder_logits():
    assert 0.0 < sigmoid(-10.0) < 0.5
    assert 0.5 < sigmoid(10.0) < 1.0
