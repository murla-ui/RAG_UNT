from __future__ import annotations

import re
from pathlib import Path

from rag_cli.core.config import Settings
from rag_cli.core.models import RetrievedChunk
from rag_cli.data.chunking import build_chunks
from rag_cli.data.documents import extract_blocks, list_docx_files
from rag_cli.llm.gemini_client import GeminiClient
from rag_cli.llm.memory import ConversationMemory
from rag_cli.retrieval.pipeline import HybridRetriever
from rag_cli.retrieval.ranking import is_grounded
from rag_cli.retrieval.vector_store import LocalVectorStore


RUSSIAN = "Russian"
ENGLISH = "English"

_DANGLING_END_RE = re.compile(r"(?:[:;,(\[{]|[-*]\s*)$")
_OPEN_NUMBER_RE = re.compile(r"\b\d+\s*\([^)]+$")
_COMPLETE_SENTENCE_RE = re.compile(r'[.!?\u2026\u00BB\u201D"]$')


def detect_answer_language(text: str) -> str:
    cyrillic_count = sum(1 for char in text if "\u0400" <= char <= "\u04FF")
    latin_count = sum(1 for char in text if char.isascii() and char.isalpha())
    if cyrillic_count > latin_count:
        return RUSSIAN
    return ENGLISH


def missing_knowledge_message(answer_language: str) -> str:
    if answer_language == RUSSIAN:
        return (
            "\u042f \u043d\u0435 \u043d\u0430\u0448\u0435\u043b \u044d\u0442\u0443 "
            "\u0438\u043d\u0444\u043e\u0440\u043c\u0430\u0446\u0438\u044e \u0432 "
            "\u0431\u0430\u0437\u0435 \u0437\u043d\u0430\u043d\u0438\u0439."
        )
    return "I couldn't find that in the knowledge base."


def format_chunk_reference(chunk: RetrievedChunk, *, answer_language: str = RUSSIAN) -> str:
    paragraph_label = "\u043f." if answer_language == RUSSIAN else "para."
    subparagraph_label = "\u043f\u043e\u0434\u043f." if answer_language == RUSSIAN else "subpara."
    parts = [chunk.source_file]
    if chunk.paragraph_number:
        parts.append(f"{paragraph_label} {chunk.paragraph_number}")
    if chunk.subparagraph_numbers:
        parts.append(f"{subparagraph_label} {chunk.subparagraph_numbers}")
    return f"[{', '.join(parts)}]"


def format_chunk_references(
    chunks: list[RetrievedChunk],
    *,
    answer_language: str = RUSSIAN,
) -> list[str]:
    seen: set[str] = set()
    references: list[str] = []
    for chunk in chunks:
        reference = format_chunk_reference(chunk, answer_language=answer_language)
        if reference in seen:
            continue
        seen.add(reference)
        references.append(reference)
    return references


def select_generation_chunks(
    chunks: list[RetrievedChunk],
    *,
    min_relevance: float,
    max_chunks: int = 3,
) -> list[RetrievedChunk]:
    if not chunks:
        return []

    best = chunks[0]
    best_score = best.final_score or best.combined_score
    shared_threshold = max(min_relevance, best_score * 0.72)
    same_source_threshold = max(min_relevance * 0.85, best_score * 0.58)

    selected: list[RetrievedChunk] = []
    for chunk in chunks:
        score = chunk.final_score or chunk.combined_score
        if chunk is best:
            selected.append(chunk)
            continue
        if score >= shared_threshold:
            selected.append(chunk)
            continue
        if chunk.source_file == best.source_file and score >= same_source_threshold:
            selected.append(chunk)
        if len(selected) >= max_chunks:
            break

    return selected[:max_chunks]


def answer_looks_incomplete(answer: str) -> bool:
    text = answer.strip()
    if not text:
        return True
    if _DANGLING_END_RE.search(text):
        return True
    if _OPEN_NUMBER_RE.search(text):
        return True
    if text.count("(") > text.count(")"):
        return True
    if text.count("[") > text.count("]"):
        return True

    lines = [line.strip() for line in text.splitlines() if line.strip()]
    if not lines:
        return True
    if len(lines) == 1:
        return not _COMPLETE_SENTENCE_RE.search(lines[0])

    bullet_lines = [line for line in lines if re.match(r"^[-*]\s+", line)]
    if bullet_lines and not _COMPLETE_SENTENCE_RE.search(bullet_lines[-1]):
        return True
    return False


def answer_language_mismatch(answer: str, answer_language: str) -> bool:
    text_for_detection = re.sub(r"\[[^\]]*\]", " ", answer)
    if not text_for_detection.strip():
        return False
    return detect_answer_language(text_for_detection) != answer_language


def answer_needs_retry(
    answer: str,
    finish_reason: str,
    *,
    answer_language: str | None = None,
) -> bool:
    normalized_reason = (finish_reason or "").strip().upper()
    if normalized_reason and normalized_reason != "STOP":
        return True
    if answer_language and answer_language_mismatch(answer, answer_language):
        return True
    return answer_looks_incomplete(answer)


def build_extractive_fallback(chunks: list[RetrievedChunk], *, max_chars: int = 1800) -> str:
    if not chunks:
        return ""

    parts: list[str] = []
    for chunk in chunks[:2]:
        text = _strip_footnotes(chunk.body).strip()
        if not text:
            continue
        if parts and chunk.source_file != chunks[0].source_file:
            continue
        parts.append(text)
        if len("\n\n".join(parts)) >= max_chars:
            break

    answer = "\n\n".join(parts).strip()
    if len(answer) <= max_chars:
        return answer

    for delimiter in ("\n", ". ", "; "):
        cut = answer.rfind(delimiter, 0, max_chars)
        if cut > max_chars * 0.6:
            suffix = "." if delimiter == ". " else ""
            return answer[:cut].rstrip() + suffix
    return answer[:max_chars].rstrip()


def _strip_footnotes(text: str) -> str:
    without_footnotes = re.sub(r"\n?\u0421\u043d\u043e\u0441\u043a\u0430\..*$", "", text, flags=re.DOTALL).strip()
    return re.sub(r"\n{3,}", "\n\n", without_footnotes)


class RAGService:
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or Settings.from_env()
        self.llm = GeminiClient(self.settings)
        self.vector_store = LocalVectorStore(self.settings, self.llm)
        self.retriever = HybridRetriever(self.settings, self.vector_store)
        self.memory = ConversationMemory(self.llm, max_recent_turns=self.settings.max_recent_turns)

    def ingest(self, *, docs_dir: Path | None = None, rebuild: bool = False) -> tuple[int, int]:
        docs_dir = docs_dir or self.settings.docs_dir
        doc_paths = list_docx_files(docs_dir)
        if not doc_paths:
            raise RuntimeError(f"No .docx files found in {docs_dir}")
        if rebuild:
            self.vector_store.rebuild()

        chunks = []
        for doc_path in doc_paths:
            blocks = extract_blocks(doc_path)
            chunks.extend(build_chunks(blocks, doc_path))
        total = self.vector_store.upsert_chunks(chunks)
        self.retriever.invalidate()
        return len(doc_paths), total

    def ensure_index(self) -> None:
        if self.vector_store.count() > 0:
            return
        self.ingest(rebuild=False)

    def answer(self, question: str) -> tuple[str, list[str], str, list[RetrievedChunk]]:
        self.ensure_index()
        answer_language = detect_answer_language(question)
        search_query = self.llm.rewrite_query(question, self.memory.summary, self.memory.recent_turns())
        results = self.retriever.search(
            search_query,
            top_k=self.settings.top_k,
        )
        if not is_grounded(results, self.settings.min_relevance):
            answer = missing_knowledge_message(answer_language)
            self.memory.record_turn(question, answer, [])
            return answer, [], search_query, results

        generation_chunks = select_generation_chunks(
            results,
            min_relevance=self.settings.min_relevance,
            max_chunks=min(3, self.settings.top_k),
        )
        attempts = [
            {
                "chunks": generation_chunks,
                "force_plain": False,
                "strict_language": False,
                "max_output_tokens": 700,
            },
            {
                "chunks": generation_chunks[:2] or generation_chunks,
                "force_plain": True,
                "strict_language": True,
                "max_output_tokens": 420,
            },
            {
                "chunks": generation_chunks[:1] or generation_chunks,
                "force_plain": True,
                "strict_language": True,
                "max_output_tokens": 320,
            },
        ]
        answer = ""
        finish_reason = ""
        for attempt in attempts:
            result = self.llm.answer_question(
                question=question,
                search_query=search_query,
                summary=self.memory.summary,
                recent_turns=self.memory.recent_turns(),
                chunks=attempt["chunks"],
                answer_language=answer_language,
                force_plain=attempt["force_plain"],
                strict_language=attempt["strict_language"],
                max_output_tokens=attempt["max_output_tokens"],
            )
            answer = result.text
            finish_reason = result.finish_reason
            if not answer_needs_retry(answer, finish_reason, answer_language=answer_language):
                break
        if answer_needs_retry(answer, finish_reason, answer_language=answer_language):
            answer = build_extractive_fallback(generation_chunks or results)
        sources = sorted({chunk.source_file for chunk in results})
        references = format_chunk_references(generation_chunks or results, answer_language=answer_language)
        if not any(reference in answer for reference in references):
            citations = " ".join(references)
            sources_label = "\u0418\u0441\u0442\u043e\u0447\u043d\u0438\u043a\u0438" if answer_language == RUSSIAN else "Sources"
            answer = f"{answer}\n\n{sources_label}: {citations}".strip()
        self.memory.record_turn(question, answer, sources)
        return answer, sources, search_query, results
