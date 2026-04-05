from __future__ import annotations

import warnings
from collections.abc import Sequence

from rag_cli.core.config import Settings
from rag_cli.core.models import RetrievedChunk
from rag_cli.retrieval.ranking import sigmoid


class CrossEncoderReranker:
    def __init__(self, settings: Settings) -> None:
        self.model_name = settings.cross_encoder_model
        self.device = settings.cross_encoder_device or None
        self._model = None
        self._disabled_reason = ""
        self._warned = False

    def score(self, query: str, chunks: Sequence[RetrievedChunk]) -> list[float] | None:
        if not chunks:
            return []
        if self._disabled_reason:
            return None

        try:
            model = self._load_model()
            pairs = [(query, self._format_passage(chunk)) for chunk in chunks]
            raw_scores = model.predict(pairs, show_progress_bar=False)
            return [sigmoid(float(score)) for score in raw_scores]
        except Exception as exc:
            self._disable(
                "Cross-encoder reranking is unavailable; falling back to vector + BM25 only. "
                f"Reason: {exc}"
            )
            return None

    def _load_model(self):
        if self._model is not None:
            return self._model

        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise RuntimeError(
                "sentence-transformers is required for cross-encoder reranking. "
                "Reinstall the project dependencies before running `unt-rag chat`."
            ) from exc

        kwargs = {"max_length": 512}
        if self.device:
            kwargs["device"] = self.device
        self._model = CrossEncoder(self.model_name, **kwargs)
        return self._model

    def _disable(self, reason: str) -> None:
        self._disabled_reason = reason
        if self._warned:
            return
        warnings.warn(reason, RuntimeWarning, stacklevel=2)
        self._warned = True

    @staticmethod
    def _format_passage(chunk: RetrievedChunk) -> str:
        parts = [
            chunk.breadcrumb or chunk.section_path,
            f"п. {chunk.paragraph_number}" if chunk.paragraph_number else "",
            f"подп. {chunk.subparagraph_numbers}" if chunk.subparagraph_numbers else "",
            chunk.body,
        ]
        return "\n".join(part for part in parts if part)
