from __future__ import annotations

import re
from pathlib import Path

from rag_cli.core.models import ClauseNode, DocumentChunk, HierarchyContext, RawBlock


APPENDIX_RE = re.compile(r"^Приложение(?:\s+\d+(?:-\d+)?)?\b", re.IGNORECASE)
CHAPTER_RE = re.compile(r"^Глава\s+\d+\b", re.IGNORECASE)
SECTION_RE = re.compile(r"^(?:Параграф|Раздел)\s+\d+\b", re.IGNORECASE)
MAIN_CLAUSE_RE = re.compile(r"^(?P<label>\d+(?:-\d+)?)\.\s+\S")
SUBCLAUSE_RE = re.compile(r"^(?P<label>\d+|[A-Za-zА-Яа-я])\)\s+\S")
NUMBER_ONLY_RE = re.compile(r"^\d+(?:\.\d+)*$")
DOCUMENT_TITLE_PREFIXES = ("типовые правила", "правила")


def _is_appendix_heading(text: str) -> bool:
    return APPENDIX_RE.match(text) is not None


def _is_chapter_heading(text: str) -> bool:
    return CHAPTER_RE.match(text) is not None


def _is_section_heading(text: str) -> bool:
    return SECTION_RE.match(text) is not None


def _is_document_title_candidate(text: str) -> bool:
    lowered = text.lower()
    if not lowered.startswith(DOCUMENT_TITLE_PREFIXES):
        return False
    if text.endswith((".", ";", ":")):
        return False
    return MAIN_CLAUSE_RE.match(text) is None and SUBCLAUSE_RE.match(text) is None


def _looks_like_heading(text: str) -> bool:
    return any(
        (
            _is_appendix_heading(text),
            _is_chapter_heading(text),
            _is_section_heading(text),
            _is_document_title_candidate(text),
        )
    )


def _merge_split_numbering(blocks: list[RawBlock]) -> list[RawBlock]:
    merged: list[RawBlock] = []
    pending_number: RawBlock | None = None
    for block in blocks:
        if NUMBER_ONLY_RE.fullmatch(block.text):
            if pending_number is not None:
                merged.append(pending_number)
            pending_number = block
            continue
        if pending_number is not None and not MAIN_CLAUSE_RE.match(block.text):
            block = RawBlock(
                text=f"{pending_number.text}. {block.text}",
                index=pending_number.index,
                kind=block.kind,
            )
            pending_number = None
        elif pending_number is not None:
            merged.append(pending_number)
            pending_number = None
        merged.append(block)
    if pending_number is not None:
        merged.append(pending_number)
    return merged


def _snapshot_context(
    *,
    document_title: str,
    appendix_title: str,
    appendix_subtitle: str,
    chapter_title: str,
    section_title: str,
) -> HierarchyContext:
    return HierarchyContext(
        document_title=document_title.strip(),
        appendix_title=appendix_title.strip(),
        appendix_subtitle=appendix_subtitle.strip(),
        chapter_title=chapter_title.strip(),
        section_title=section_title.strip(),
    )


def _section_path(context: HierarchyContext) -> str:
    parts: list[str] = []
    if context.document_title:
        parts.append(context.document_title)
    if context.chapter_title or context.section_title:
        parts.extend(part for part in (context.chapter_title, context.section_title) if part)
    else:
        parts.extend(part for part in (context.appendix_title, context.appendix_subtitle) if part)
    return " > ".join(parts)


def _breadcrumb(context: HierarchyContext, paragraph_number: str) -> str:
    parts: list[str] = []
    if context.document_title:
        parts.append(context.document_title)
    if context.chapter_title or context.section_title:
        parts.extend(part for part in (context.chapter_title, context.section_title) if part)
    else:
        parts.extend(part for part in (context.appendix_title, context.appendix_subtitle) if part)
    if paragraph_number:
        parts.append(f"{paragraph_number}.")
    return " > ".join(parts)


def _blocks_body(blocks: list[RawBlock]) -> str:
    return "\n".join(block.text for block in blocks).strip()


def _blocks_size(blocks: list[RawBlock]) -> int:
    return sum(len(block.text) for block in blocks)


def _block_bounds(blocks: list[RawBlock]) -> tuple[int, int]:
    indices = [block.index for block in blocks]
    return min(indices), max(indices)


def _format_subparagraph_numbers(labels: list[str]) -> str:
    cleaned = [label for label in labels if label]
    if not cleaned:
        return ""
    if len(cleaned) == 1:
        return f"{cleaned[0]})"
    if all(label.isdigit() for label in cleaned):
        return f"{cleaned[0]})-{cleaned[-1]})"
    if len(cleaned) <= 3:
        return ", ".join(f"{label})" for label in cleaned)
    return f"{cleaned[0]})-{cleaned[-1]})"


def _split_oversized_text(text: str, max_chars: int) -> list[str]:
    if len(text) <= max_chars:
        return [text]

    def split_with_delimiter(segment: str, splitter: str) -> list[str]:
        parts = segment.split(splitter)
        if len(parts) == 1:
            return [segment]
        grouped: list[str] = []
        current = ""
        suffix = splitter.strip()
        for index, part in enumerate(parts):
            piece = part.strip()
            if not piece:
                continue
            if index < len(parts) - 1 and suffix:
                piece = f"{piece}{suffix}"
            candidate = f"{current} {piece}".strip() if current else piece
            if current and len(candidate) > max_chars:
                grouped.append(current)
                current = piece
            else:
                current = candidate
        if current:
            grouped.append(current)
        return grouped or [segment]

    segments = [text]
    for splitter in (" | ", "; ", ". "):
        refined: list[str] = []
        for segment in segments:
            if len(segment) <= max_chars:
                refined.append(segment)
                continue
            refined.extend(split_with_delimiter(segment, splitter))
        segments = refined

    final_segments: list[str] = []
    for segment in segments:
        if len(segment) <= max_chars:
            final_segments.append(segment)
            continue
        words = segment.split()
        if not words:
            final_segments.append(segment)
            continue
        current_words: list[str] = []
        for word in words:
            candidate = " ".join(current_words + [word])
            if current_words and len(candidate) > max_chars:
                final_segments.append(" ".join(current_words))
                current_words = [word]
            else:
                current_words.append(word)
        if current_words:
            final_segments.append(" ".join(current_words))

    return final_segments or [text]


def _expand_blocks(blocks: list[RawBlock], max_chars: int) -> list[RawBlock]:
    expanded: list[RawBlock] = []
    for block in blocks:
        pieces = _split_oversized_text(block.text, max_chars)
        expanded.extend(RawBlock(text=piece, index=block.index, kind=block.kind) for piece in pieces)
    return expanded


def _group_blocks(
    blocks: list[RawBlock],
    *,
    target_chars: int,
    hard_limit: int,
    min_chunk_chars: int,
) -> list[list[RawBlock]]:
    if not blocks:
        return []
    groups: list[list[RawBlock]] = []
    current: list[RawBlock] = []
    for block in blocks:
        current_size = _blocks_size(current)
        if current and current_size + len(block.text) > hard_limit and current_size >= min_chunk_chars:
            groups.append(current)
            current = []
        current.append(block)
        current_size = _blocks_size(current)
        if current_size >= target_chars:
            groups.append(current)
            current = []
    if current:
        groups.append(current)
    return groups


def _split_child_lead_in(blocks: list[RawBlock]) -> tuple[list[RawBlock], list[RawBlock]]:
    if not blocks:
        return [], []

    lead_in_start = 0
    for index, block in enumerate(blocks):
        if block.text.rstrip().endswith(":"):
            lead_in_start = index

    if lead_in_start > 0:
        return blocks[:lead_in_start], blocks[lead_in_start:]

    if len(blocks) > 1:
        return blocks[:-1], blocks[-1:]

    return [], list(blocks)


def _parse_nodes(blocks: list[RawBlock]) -> list[ClauseNode]:
    document_title = ""
    appendix_title = ""
    appendix_subtitle = ""
    chapter_title = ""
    section_title = ""
    expect_document_title = False
    expect_appendix_subtitle = False

    nodes: list[ClauseNode] = []
    preamble_blocks: list[RawBlock] = []
    current_paragraph: ClauseNode | None = None
    current_subclause: ClauseNode | None = None

    def snapshot() -> HierarchyContext:
        return _snapshot_context(
            document_title=document_title,
            appendix_title=appendix_title,
            appendix_subtitle=appendix_subtitle,
            chapter_title=chapter_title,
            section_title=section_title,
        )

    def flush_subclause() -> None:
        nonlocal current_subclause, current_paragraph
        if current_subclause is None:
            return
        if current_paragraph is None:
            current_paragraph = ClauseNode(node_type="paragraph", context=snapshot())
        current_paragraph.children.append(current_subclause)
        current_subclause = None

    def flush_paragraph() -> None:
        nonlocal current_paragraph
        flush_subclause()
        if current_paragraph and (current_paragraph.own_blocks or current_paragraph.children):
            nodes.append(current_paragraph)
        current_paragraph = None

    def flush_preamble() -> None:
        nonlocal preamble_blocks
        if not preamble_blocks:
            return
        nodes.append(ClauseNode(node_type="preamble", context=snapshot(), own_blocks=list(preamble_blocks)))
        preamble_blocks = []

    for block in blocks:
        text = block.text.strip()
        if not text:
            continue

        if _is_appendix_heading(text):
            flush_paragraph()
            flush_preamble()
            is_order_attachment = "к приказу" in text.lower()
            appendix_title = text
            appendix_subtitle = ""
            chapter_title = ""
            section_title = ""
            if is_order_attachment:
                document_title = ""
            expect_document_title = is_order_attachment or not document_title
            expect_appendix_subtitle = bool(document_title) and not expect_document_title
            continue

        if _is_chapter_heading(text):
            flush_paragraph()
            flush_preamble()
            chapter_title = text
            section_title = ""
            appendix_subtitle = ""
            expect_document_title = False
            expect_appendix_subtitle = False
            continue

        if _is_section_heading(text):
            flush_paragraph()
            flush_preamble()
            section_title = text
            expect_document_title = False
            expect_appendix_subtitle = False
            continue

        if expect_document_title:
            if block.kind == "paragraph" and not MAIN_CLAUSE_RE.match(text) and not SUBCLAUSE_RE.match(text):
                document_title = text
                expect_document_title = False
                continue
            expect_document_title = False

        if not document_title and _is_document_title_candidate(text):
            flush_paragraph()
            flush_preamble()
            document_title = text
            expect_appendix_subtitle = False
            continue

        if expect_appendix_subtitle:
            if block.kind == "paragraph" and not MAIN_CLAUSE_RE.match(text) and not SUBCLAUSE_RE.match(text):
                appendix_subtitle = text
                expect_appendix_subtitle = False
                continue
            expect_appendix_subtitle = False

        main_match = MAIN_CLAUSE_RE.match(text)
        if main_match:
            flush_preamble()
            flush_paragraph()
            current_paragraph = ClauseNode(
                node_type="paragraph",
                context=snapshot(),
                label=main_match.group("label"),
                own_blocks=[block],
            )
            continue

        subclause_match = SUBCLAUSE_RE.match(text)
        if subclause_match:
            flush_preamble()
            if current_paragraph is None:
                current_paragraph = ClauseNode(node_type="paragraph", context=snapshot())
            flush_subclause()
            current_subclause = ClauseNode(
                node_type="subparagraph",
                context=snapshot(),
                label=subclause_match.group("label"),
                own_blocks=[block],
            )
            continue

        if current_subclause is not None:
            current_subclause.own_blocks.append(block)
        elif current_paragraph is not None:
            current_paragraph.own_blocks.append(block)
        else:
            preamble_blocks.append(block)

    flush_paragraph()
    flush_preamble()
    return nodes


def build_chunks(
    blocks: list[RawBlock],
    source_path: Path,
    *,
    target_chars: int = 1200,
    hard_limit: int = 1700,
    min_chunk_chars: int = 250,
) -> list[DocumentChunk]:
    chunks: list[DocumentChunk] = []
    nodes = _parse_nodes(_merge_split_numbering(blocks))

    def make_chunk(
        chunk_blocks: list[RawBlock],
        *,
        context: HierarchyContext,
        paragraph_number: str,
        subparagraph_labels: list[str],
        node_type: str,
    ) -> None:
        body = _blocks_body(chunk_blocks)
        if not body:
            return
        block_start, block_end = _block_bounds(chunk_blocks)
        section_path = _section_path(context)
        breadcrumb = _breadcrumb(context, paragraph_number)
        subparagraph_numbers = _format_subparagraph_numbers(subparagraph_labels)

        header_lines = [f"Source: {source_path.name}"]
        if breadcrumb:
            header_lines.append(f"Path: {breadcrumb}")
        elif section_path:
            header_lines.append(f"Section: {section_path}")
        if subparagraph_numbers:
            header_lines.append(f"Subparagraphs: {subparagraph_numbers}")
        header_lines.append("Content:")

        chunks.append(
            DocumentChunk(
                chunk_id=f"{source_path.stem}-{len(chunks):04d}",
                source_file=source_path.name,
                source_path=str(source_path),
                text="\n".join(header_lines + [body]),
                body=body,
                section_path=section_path,
                block_start=block_start,
                block_end=block_end,
                document_title=context.document_title,
                appendix_title=context.appendix_title,
                appendix_subtitle=context.appendix_subtitle,
                chapter_title=context.chapter_title,
                section_title=context.section_title,
                paragraph_number=paragraph_number,
                subparagraph_numbers=subparagraph_numbers,
                node_type=node_type,
                breadcrumb=breadcrumb,
            )
        )

    for node in nodes:
        context = node.context
        if node.node_type == "preamble":
            preamble_blocks = _expand_blocks(node.own_blocks, hard_limit)
            for group in _group_blocks(
                preamble_blocks,
                target_chars=target_chars,
                hard_limit=hard_limit,
                min_chunk_chars=min_chunk_chars,
            ):
                make_chunk(group, context=context, paragraph_number="", subparagraph_labels=[], node_type="preamble")
            continue

        intro_blocks = _expand_blocks(node.own_blocks, hard_limit)
        if not node.children:
            for group in _group_blocks(
                intro_blocks,
                target_chars=target_chars,
                hard_limit=hard_limit,
                min_chunk_chars=min_chunk_chars,
            ):
                make_chunk(
                    group,
                    context=context,
                    paragraph_number=node.label,
                    subparagraph_labels=[],
                    node_type="paragraph",
                )
            continue

        standalone_intro, repeated_intro = _split_child_lead_in(intro_blocks)
        for group in _group_blocks(
            standalone_intro,
            target_chars=target_chars,
            hard_limit=hard_limit,
            min_chunk_chars=min_chunk_chars,
        ):
            make_chunk(
                group,
                context=context,
                paragraph_number=node.label,
                subparagraph_labels=[],
                node_type="paragraph",
            )

        repeated_intro = repeated_intro or intro_blocks[:1]
        base_size = _blocks_size(repeated_intro)
        current_child_blocks: list[RawBlock] = []
        current_labels: list[str] = []
        current_size = base_size

        def flush_child_group() -> None:
            nonlocal current_child_blocks, current_labels, current_size
            if not intro_blocks and not current_child_blocks:
                return
            make_chunk(
                repeated_intro + current_child_blocks,
                context=context,
                paragraph_number=node.label,
                subparagraph_labels=current_labels,
                node_type="paragraph_with_children",
            )
            current_child_blocks = []
            current_labels = []
            current_size = base_size

        for child in node.children:
            child_blocks = _expand_blocks(child.own_blocks, max(hard_limit - base_size, min_chunk_chars))
            child_groups = _group_blocks(
                child_blocks,
                target_chars=max(target_chars - base_size, min_chunk_chars),
                hard_limit=max(hard_limit - base_size, min_chunk_chars),
                min_chunk_chars=min_chunk_chars,
            )

            for group in child_groups:
                group_size = _blocks_size(group)
                if current_child_blocks and current_size + group_size > hard_limit and current_size >= min_chunk_chars:
                    flush_child_group()
                current_child_blocks.extend(group)
                current_labels.append(child.label)
                current_size += group_size
                if current_child_blocks and current_size >= target_chars:
                    flush_child_group()

        if current_child_blocks or not chunks:
            flush_child_group()

    return chunks
