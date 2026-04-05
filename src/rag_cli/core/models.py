from __future__ import annotations

from dataclasses import dataclass, field, fields


@dataclass(slots=True)
class RawBlock:
    text: str
    index: int
    kind: str = "paragraph"


@dataclass(slots=True)
class HierarchyContext:
    document_title: str = ""
    appendix_title: str = ""
    appendix_subtitle: str = ""
    chapter_title: str = ""
    section_title: str = ""


@dataclass(slots=True)
class ClauseNode:
    node_type: str
    context: HierarchyContext = field(default_factory=HierarchyContext)
    label: str = ""
    own_blocks: list[RawBlock] = field(default_factory=list)
    children: list["ClauseNode"] = field(default_factory=list)


@dataclass(slots=True)
class DocumentChunk:
    chunk_id: str
    source_file: str
    source_path: str
    text: str
    body: str
    section_path: str
    block_start: int
    block_end: int
    document_title: str = ""
    appendix_title: str = ""
    appendix_subtitle: str = ""
    chapter_title: str = ""
    section_title: str = ""
    paragraph_number: str = ""
    subparagraph_numbers: str = ""
    node_type: str = ""
    breadcrumb: str = ""


@dataclass(slots=True)
class RetrievedChunk(DocumentChunk):
    distance: float = 0.0
    similarity: float = 0.0
    dense_rank: int = 0
    bm25_rank: int = 0
    bm25_score: float = 0.0
    fusion_rank: int = 0
    fusion_score: float = 0.0
    cross_encoder_score: float = 0.0
    keyword_overlap: float = 0.0
    final_score: float = 0.0
    combined_score: float = 0.0


@dataclass(slots=True)
class Turn:
    user: str
    assistant: str
    sources: list[str] = field(default_factory=list)


DOCUMENT_CHUNK_FIELD_NAMES = tuple(field_.name for field_ in fields(DocumentChunk))


def to_retrieved_chunk(chunk: DocumentChunk, **overrides: object) -> RetrievedChunk:
    payload = {name: getattr(chunk, name) for name in DOCUMENT_CHUNK_FIELD_NAMES}
    payload.update(overrides)
    return RetrievedChunk(**payload)
