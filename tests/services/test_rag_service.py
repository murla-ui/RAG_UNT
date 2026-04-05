from rag_cli.core.models import RetrievedChunk
from rag_cli.services.rag_service import (
    answer_language_mismatch,
    answer_needs_retry,
    answer_looks_incomplete,
    build_extractive_fallback,
    detect_answer_language,
    format_chunk_reference,
    format_chunk_references,
    select_generation_chunks,
)


def _chunk(*, paragraph_number: str = "", subparagraph_numbers: str = "") -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id="c1",
        source_file="204_ru.docx",
        source_path="204_ru.docx",
        text="Source: 204_ru.docx",
        body="Example body",
        section_path="Rules",
        block_start=1,
        block_end=2,
        paragraph_number=paragraph_number,
        subparagraph_numbers=subparagraph_numbers,
    )


def test_format_chunk_reference_includes_paragraph_and_subparagraphs():
    reference = format_chunk_reference(_chunk(paragraph_number="68", subparagraph_numbers="1)-3)"))

    assert reference == "[204_ru.docx, \u043f. 68, \u043f\u043e\u0434\u043f. 1)-3)]"


def test_format_chunk_reference_localizes_for_english_answers():
    reference = format_chunk_reference(
        _chunk(paragraph_number="68", subparagraph_numbers="1)-3)"),
        answer_language="English",
    )

    assert reference == "[204_ru.docx, para. 68, subpara. 1)-3)]"


def test_format_chunk_references_deduplicates_identical_references():
    references = format_chunk_references(
        [
            _chunk(paragraph_number="68", subparagraph_numbers="1)-3)"),
            _chunk(paragraph_number="68", subparagraph_numbers="1)-3)"),
        ]
    )

    assert references == ["[204_ru.docx, \u043f. 68, \u043f\u043e\u0434\u043f. 1)-3)]"]


def test_select_generation_chunks_prefers_top_source_over_weak_cross_source_noise():
    top = _chunk(paragraph_number="74")
    top.source_file = "204_ru.docx"
    top.final_score = 0.91
    second = _chunk(paragraph_number="74-1")
    second.source_file = "204_ru.docx"
    second.final_score = 0.61
    third = _chunk(paragraph_number="4")
    third.source_file = "600_ru.docx"
    third.final_score = 0.39

    selected = select_generation_chunks([top, second, third], min_relevance=0.33)

    assert [chunk.source_file for chunk in selected] == ["204_ru.docx", "204_ru.docx"]


def test_detect_answer_language_prefers_question_script():
    assert detect_answer_language("What is the deadline for an appeal?") == "English"
    assert detect_answer_language("\u041a\u0430\u043a\u043e\u0439 \u0441\u0440\u043e\u043a \u043f\u043e\u0434\u0430\u0447\u0438 \u0430\u043f\u0435\u043b\u043b\u044f\u0446\u0438\u0438?") == "Russian"


def test_answer_language_mismatch_flags_wrong_language_but_ignores_citations():
    answer = (
        "\u0417\u0430\u044f\u0432\u043b\u0435\u043d\u0438\u0435 \u043d\u0443\u0436\u043d\u043e "
        "\u043f\u043e\u0434\u0430\u0442\u044c \u0434\u043e 13:00."
        "\n\nSources: [204_ru.docx, para. 68]"
    )

    assert answer_language_mismatch(answer, "English")
    assert not answer_language_mismatch("The deadline is 13:00 the next day. [204_ru.docx, para. 68]", "English")


def test_answer_looks_incomplete_detects_dangling_bullet():
    assert answer_looks_incomplete("Depending on the period:\n* No more than 1 (one")
    assert not answer_looks_incomplete("The exam can be taken once in winter and twice in April.")


def test_answer_needs_retry_on_non_stop_finish_reason():
    assert answer_needs_retry("According to the rules", "MAX_TOKENS")
    assert not answer_needs_retry("The exam can be taken during the listed periods.", "STOP")


def test_answer_needs_retry_on_language_mismatch():
    answer = (
        "\u0417\u0430\u044f\u0432\u043b\u0435\u043d\u0438\u0435 \u043f\u043e\u0434\u0430\u0435\u0442\u0441\u044f "
        "\u0434\u043e 13:00 \u0441\u043b\u0435\u0434\u0443\u044e\u0449\u0435\u0433\u043e \u0434\u043d\u044f."
    )

    assert answer_needs_retry(answer, "STOP", answer_language="English")
    assert not answer_needs_retry("The deadline is 13:00 the next day.", "STOP", answer_language="English")


def test_build_extractive_fallback_strips_footnotes_and_keeps_complete_text():
    chunk = _chunk(paragraph_number="74", subparagraph_numbers="1)-4)")
    chunk.body = (
        "74. Applications are accepted online during the following periods:\n"
        "1) from 20 December to 30 December, no more than 1 (one) time;\n"
        "2) from 10 April to 25 April, no more than 2 (two) times.\n"
        "\u0421\u043d\u043e\u0441\u043a\u0430. Technical note."
    )

    answer = build_extractive_fallback([chunk])

    assert "\u0421\u043d\u043e\u0441\u043a\u0430." not in answer
    assert "no more than 2 (two) times" in answer
