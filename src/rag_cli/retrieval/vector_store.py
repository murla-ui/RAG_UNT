from __future__ import annotations

from typing import Iterable

import chromadb
from chromadb.config import Settings as ChromaSettings

from rag_cli.core.config import Settings
from rag_cli.core.models import DocumentChunk, RetrievedChunk, to_retrieved_chunk


class LocalVectorStore:
    def __init__(self, settings: Settings, embedding_client) -> None:
        self.settings = settings
        self.embedding_client = embedding_client
        client_settings = ChromaSettings(anonymized_telemetry=False, allow_reset=True)
        self.client = chromadb.PersistentClient(path=str(settings.chroma_dir), settings=client_settings)
        self.collection = self.client.get_or_create_collection(
            name=settings.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def count(self) -> int:
        return self.collection.count()

    def rebuild(self) -> None:
        try:
            self.client.delete_collection(self.settings.collection_name)
        except Exception:
            pass
        self.collection = self.client.get_or_create_collection(
            name=self.settings.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert_chunks(self, chunks: Iterable[DocumentChunk], *, batch_size: int = 32) -> int:
        items = list(chunks)
        total = 0
        for start in range(0, len(items), batch_size):
            batch = items[start : start + batch_size]
            texts = [chunk.text for chunk in batch]
            embeddings = self.embedding_client.embed_texts(texts, task_type="retrieval_document")
            self.collection.upsert(
                ids=[chunk.chunk_id for chunk in batch],
                documents=texts,
                metadatas=[
                    {
                        "source_file": chunk.source_file,
                        "source_path": chunk.source_path,
                        "section_path": chunk.section_path,
                        "body": chunk.body,
                        "block_start": chunk.block_start,
                        "block_end": chunk.block_end,
                        "document_title": chunk.document_title,
                        "appendix_title": chunk.appendix_title,
                        "appendix_subtitle": chunk.appendix_subtitle,
                        "chapter_title": chunk.chapter_title,
                        "section_title": chunk.section_title,
                        "paragraph_number": chunk.paragraph_number,
                        "subparagraph_numbers": chunk.subparagraph_numbers,
                        "node_type": chunk.node_type,
                        "breadcrumb": chunk.breadcrumb,
                    }
                    for chunk in batch
                ],
                embeddings=embeddings,
            )
            total += len(batch)
        return total

    def dense_search(self, query: str, *, fetch_k: int) -> list[RetrievedChunk]:
        if self.count() == 0:
            return []
        query_embedding = self.embedding_client.embed_query(query)
        raw = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=fetch_k,
            include=["metadatas", "distances", "documents"],
        )
        metadatas = raw.get("metadatas", [[]])[0]
        distances = raw.get("distances", [[]])[0]
        documents = raw.get("documents", [[]])[0]
        ids = raw.get("ids", [[]])[0]

        ranked: list[RetrievedChunk] = []
        for rank, (chunk_id, metadata, distance, document) in enumerate(
            zip(ids, metadatas, distances, documents),
            start=1,
        ):
            base_chunk = self._build_chunk(chunk_id, metadata, document)
            ranked.append(
                to_retrieved_chunk(
                    base_chunk,
                    distance=float(distance),
                    similarity=max(0.0, 1.0 - float(distance)),
                    dense_rank=rank,
                )
            )
        return ranked

    def load_all_chunks(self) -> list[DocumentChunk]:
        if self.count() == 0:
            return []

        raw = self.collection.get(
            include=["metadatas", "documents"],
            limit=self.count(),
        )
        metadatas = raw.get("metadatas", [])
        documents = raw.get("documents", [])
        ids = raw.get("ids", [])
        return [self._build_chunk(chunk_id, metadata, document) for chunk_id, metadata, document in zip(ids, metadatas, documents)]

    @staticmethod
    def _build_chunk(chunk_id: str, metadata: dict, document: str) -> DocumentChunk:
        return DocumentChunk(
            chunk_id=chunk_id,
            source_file=metadata["source_file"],
            source_path=metadata["source_path"],
            text=document,
            body=metadata["body"],
            section_path=metadata.get("section_path", ""),
            block_start=int(metadata["block_start"]),
            block_end=int(metadata["block_end"]),
            document_title=metadata.get("document_title", ""),
            appendix_title=metadata.get("appendix_title", ""),
            appendix_subtitle=metadata.get("appendix_subtitle", ""),
            chapter_title=metadata.get("chapter_title", ""),
            section_title=metadata.get("section_title", ""),
            paragraph_number=metadata.get("paragraph_number", ""),
            subparagraph_numbers=metadata.get("subparagraph_numbers", ""),
            node_type=metadata.get("node_type", ""),
            breadcrumb=metadata.get("breadcrumb", ""),
        )
