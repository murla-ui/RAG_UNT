from pathlib import Path

from rag_cli.data.chunking import build_chunks
from rag_cli.core.models import RawBlock


def test_chunker_keeps_numbered_rules_intact():
    blocks = [
        RawBlock(text="Правила подачи апелляции", index=0),
        RawBlock(text="1. Апелляция подается в течение 30 минут.", index=1),
        RawBlock(text="Апелляция рассматривается комиссией в тот же день.", index=2),
        RawBlock(text="2. Результат сообщается в личном кабинете.", index=3),
    ]

    chunks = build_chunks(blocks, Path("204_ru.docx"), target_chars=80, hard_limit=160)

    assert len(chunks) == 2
    assert "30 минут" in chunks[0].body
    assert "личном кабинете" in chunks[1].body
    assert chunks[0].section_path == "Правила подачи апелляции"


def test_chunker_merges_detached_numbering():
    blocks = [
        RawBlock(text="Глава 1", index=0),
        RawBlock(text="1", index=1),
        RawBlock(text="Апелляция подается онлайн.", index=2),
    ]

    chunks = build_chunks(blocks, Path("204_ru.docx"))

    assert len(chunks) == 1
    assert chunks[0].body.startswith("1. Апелляция")


def test_chunker_keeps_subparagraphs_with_parent_clause():
    blocks = [
        RawBlock(text="Глава 2. Апелляция", index=0),
        RawBlock(text="68. Апелляция рассматривается в случаях:", index=1),
        RawBlock(text="1) правильный ответ не совпадает с кодом правильных ответов;", index=2),
        RawBlock(text="2) отсутствует правильный ответ;", index=3),
        RawBlock(text="3) имеется более одного правильного ответа.", index=4),
    ]

    chunks = build_chunks(blocks, Path("204_ru.docx"), target_chars=800, hard_limit=1200)

    assert len(chunks) == 1
    assert chunks[0].paragraph_number == "68"
    assert chunks[0].subparagraph_numbers == "1)-3)"
    assert "отсутствует правильный ответ" in chunks[0].body
