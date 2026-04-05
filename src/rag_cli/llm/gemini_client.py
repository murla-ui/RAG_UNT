from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Iterable

from google import genai
from google.genai import types

from rag_cli.core.config import Settings
from rag_cli.core.models import RetrievedChunk, Turn


QUERY_REWRITE_PROMPT = """Rewrite the user's latest question into a standalone retrieval query.
Resolve references like "that", "it", or "those" from the conversation context.
Keep the output to one line and do not answer the question."""

MEMORY_SUMMARY_PROMPT = """Compress the old conversation into a short factual memory for future follow-up questions.
Keep only user intents, resolved references, and important cited facts.
Do not add information that is not already in the conversation."""

ANSWER_SYSTEM_PROMPT = """You answer questions about UNT regulatory documents.
Rules:
- Use only the supplied excerpts.
- If the excerpts do not answer the question, say that the information was not found in the knowledge base.
- Cite source file names in square brackets.
- When paragraph or subparagraph metadata is available, include it in the citation, for example [204_ru.docx, п. 68] or [600_ru.docx, п. 20-4, подп. 1)-3)].
- Prefer concise, direct answers.
- Answer in the required answer language specified in the prompt.
- Translate facts from the excerpts into the required answer language instead of mirroring the excerpt language.
- By default, answer in one short paragraph, not a bullet list.
- Do not start a list unless you can complete it.
- Summarize numeric limits, deadlines, and conditions directly instead of copying a partial enumeration from the excerpts.
- End with a complete sentence."""


@dataclass(slots=True)
class GenerationResult:
    text: str
    finish_reason: str = ""
    finish_message: str = ""


class GeminiClient:
    def __init__(self, settings: Settings) -> None:
        if not settings.google_api_key:
            raise RuntimeError("GOOGLE_API_KEY is missing. Add it to the .env file before running the CLI.")
        self.settings = settings
        self.embedding_model = self._normalize_embedding_model(settings.embedding_model)
        self.client = genai.Client(
            api_key=settings.google_api_key,
            http_options=types.HttpOptions(api_version="v1alpha"),
        )

    def embed_texts(self, texts: Iterable[str], *, task_type: str) -> list[list[float]]:
        payload = list(texts)
        if not payload:
            return []
        response = self.client.models.embed_content(
            model=self.embedding_model,
            contents=payload,
            config=types.EmbedContentConfig(task_type=self._normalize_task_type(task_type)),
        )
        return self._extract_batch_embeddings(response)

    def embed_query(self, text: str) -> list[float]:
        response = self.client.models.embed_content(
            model=self.embedding_model,
            contents=text,
            config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY"),
        )
        embeddings = self._extract_batch_embeddings(response)
        if not embeddings:
            raise RuntimeError("Gemini embedding response did not contain any vectors.")
        return embeddings[0]

    @classmethod
    def _extract_batch_embeddings(cls, response: object) -> list[list[float]]:
        if response is None:
            return []

        if isinstance(response, dict):
            if "embeddings" in response and response["embeddings"] is not None:
                embeddings = response["embeddings"]
                return [cls._coerce_embedding(item.get("embedding", item)) for item in embeddings]
            if "embedding" in response and response["embedding"] is not None:
                embedding = response["embedding"]
                if cls._looks_like_vector(embedding):
                    return [cls._coerce_embedding(embedding)]
                return [cls._coerce_embedding(item) for item in embedding]

        embeddings = getattr(response, "embeddings", None)
        if embeddings is not None:
            return [cls._coerce_embedding(getattr(item, "values", item)) for item in embeddings]

        embedding = getattr(response, "embedding", None)
        if embedding is None:
            return []
        if cls._looks_like_vector(embedding):
            return [cls._coerce_embedding(embedding)]
        return [cls._coerce_embedding(item) for item in embedding]

    @staticmethod
    def _coerce_embedding(value: object) -> list[float]:
        if isinstance(value, dict):
            if "values" in value:
                return GeminiClient._coerce_embedding(value["values"])
            if "embedding" in value:
                return GeminiClient._coerce_embedding(value["embedding"])
            raise ValueError("Embedding payload did not contain values.")
        if not isinstance(value, Sequence) or isinstance(value, (str, bytes)):
            raise ValueError("Embedding payload was not a numeric sequence.")
        return [float(item) for item in value]

    @staticmethod
    def _looks_like_vector(value: object) -> bool:
        if not isinstance(value, Sequence) or isinstance(value, (str, bytes)) or not value:
            return False
        first = value[0]
        return isinstance(first, (int, float)) and not isinstance(first, bool)

    @staticmethod
    def _normalize_embedding_model(model_name: str) -> str:
        normalized = model_name.strip()
        legacy_names = {"text-embedding-004", "models/text-embedding-004"}
        if normalized in legacy_names:
            return "gemini-embedding-001"
        if normalized == "gemini-embedding-001":
            return "gemini-embedding-001"
        if normalized == "models/gemini-embedding-001":
            return "gemini-embedding-001"
        return normalized

    @staticmethod
    def _normalize_task_type(task_type: str) -> str:
        normalized = task_type.strip().replace("-", "_").replace(" ", "_").upper()
        aliases = {
            "RETRIEVAL_DOCUMENT": "RETRIEVAL_DOCUMENT",
            "RETRIEVAL_QUERY": "RETRIEVAL_QUERY",
            "SEMANTIC_SIMILARITY": "SEMANTIC_SIMILARITY",
            "CLASSIFICATION": "CLASSIFICATION",
            "CLUSTERING": "CLUSTERING",
            "QUESTION_ANSWERING": "QUESTION_ANSWERING",
            "FACT_VERIFICATION": "FACT_VERIFICATION",
            "CODE_RETRIEVAL_QUERY": "CODE_RETRIEVAL_QUERY",
        }
        return aliases.get(normalized, normalized)

    def rewrite_query(self, question: str, summary: str, recent_turns: list[Turn]) -> str:
        if not recent_turns and not summary:
            return question.strip()
        prompt = "\n\n".join([QUERY_REWRITE_PROMPT, self._context_prompt(question, summary, recent_turns)])
        response = self.client.models.generate_content(
            model=self.settings.chat_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.0,
                max_output_tokens=128,
            ),
        )
        rewritten = (response.text or "").strip()
        return rewritten or question.strip()

    def summarize_turns(self, summary: str, turns: list[Turn]) -> str:
        conversation = "\n".join(
            [
                f"User: {turn.user}\nAssistant: {turn.assistant}\nSources: {', '.join(turn.sources) or 'none'}"
                for turn in turns
            ]
        )
        prompt = "\n\n".join(
            [
                MEMORY_SUMMARY_PROMPT,
                f"Existing summary:\n{summary or 'none'}",
                f"Conversation to compress:\n{conversation}",
            ]
        )
        response = self.client.models.generate_content(
            model=self.settings.chat_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                temperature=0.0,
                max_output_tokens=256,
            ),
        )
        return (response.text or "").strip()

    def answer_question(
        self,
        *,
        question: str,
        search_query: str,
        summary: str,
        recent_turns: list[Turn],
        chunks: list[RetrievedChunk],
        answer_language: str,
        force_plain: bool = False,
        strict_language: bool = False,
        max_output_tokens: int = 700,
    ) -> GenerationResult:
        context_sections = []
        for index, chunk in enumerate(chunks, start=1):
            context_sections.append(
                "\n".join(
                    [
                        f"Excerpt {index}",
                        f"Source file: {chunk.source_file}",
                        f"Path: {chunk.breadcrumb or chunk.section_path or 'n/a'}",
                        f"Section: {chunk.section_path or 'n/a'}",
                        f"Paragraph: {chunk.paragraph_number or 'n/a'}",
                        f"Subparagraphs: {chunk.subparagraph_numbers or 'n/a'}",
                        chunk.body,
                    ]
                )
            )
        recent_history = "\n".join(
            [
                f"User: {turn.user}\nAssistant: {turn.assistant}"
                for turn in recent_turns
            ]
        ) or "none"
        format_instructions = [
            "Answer format:",
            "- Use complete sentences.",
            "- Keep the answer concise and self-contained.",
            f"- Required answer language: {answer_language}.",
            f"- Translate any Russian excerpts into {answer_language} when answering.",
        ]
        if strict_language:
            format_instructions.append(f"- Do not answer in any language other than {answer_language}.")
        if force_plain:
            format_instructions.extend(
                [
                    "- Use one short paragraph.",
                    "- Do not use markdown bullets or numbered lists.",
                    "- State counts, date ranges, or limits directly in prose.",
                ]
            )
        prompt = "\n\n".join(
            [
                f"Standalone search query:\n{search_query}",
                f"Conversation summary:\n{summary or 'none'}",
                f"Recent conversation:\n{recent_history}",
                f"User question:\n{question}",
                "\n".join(format_instructions),
                "Retrieved excerpts:",
                "\n\n".join(context_sections),
            ]
        )
        response = self.client.models.generate_content(
            model=self.settings.chat_model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=ANSWER_SYSTEM_PROMPT,
                temperature=0.1,
                max_output_tokens=max_output_tokens,
            ),
        )
        answer = (response.text or "").strip()
        if force_plain:
            answer = re.sub(r"\n{2,}", "\n\n", answer).strip()
        return GenerationResult(
            text=answer,
            finish_reason=self._extract_finish_reason(response),
            finish_message=self._extract_finish_message(response),
        )

    @staticmethod
    def _extract_finish_reason(response: object) -> str:
        candidate = GeminiClient._first_candidate(response)
        finish_reason = getattr(candidate, "finish_reason", None)
        if finish_reason is None:
            return ""
        return getattr(finish_reason, "name", str(finish_reason))

    @staticmethod
    def _extract_finish_message(response: object) -> str:
        candidate = GeminiClient._first_candidate(response)
        return (getattr(candidate, "finish_message", "") or "").strip()

    @staticmethod
    def _first_candidate(response: object) -> object | None:
        candidates = getattr(response, "candidates", None)
        if isinstance(candidates, Sequence) and candidates:
            return candidates[0]
        return None

    @staticmethod
    def _context_prompt(question: str, summary: str, recent_turns: list[Turn]) -> str:
        recent_history = "\n".join(
            [
                f"User: {turn.user}\nAssistant: {turn.assistant}"
                for turn in recent_turns
            ]
        ) or "none"
        return "\n\n".join(
            [
                f"Conversation summary:\n{summary or 'none'}",
                f"Recent conversation:\n{recent_history}",
                f"Latest user question:\n{question}",
            ]
        )
