from __future__ import annotations

import re
import zipfile
from pathlib import Path
from xml.etree import ElementTree as ET

from rag_cli.core.models import RawBlock


WORD_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
W = f"{{{WORD_NS}}}"
WHITESPACE_RE = re.compile(r"\s+")


def list_docx_files(docs_dir: Path) -> list[Path]:
    return sorted(path for path in docs_dir.glob("*.docx") if path.is_file())


def _normalize_text(text: str) -> str:
    text = text.replace("\xa0", " ")
    return WHITESPACE_RE.sub(" ", text).strip()


def _extract_run_text(node: ET.Element) -> str:
    parts: list[str] = []
    for child in node.iter():
        if child.tag == f"{W}t" and child.text:
            parts.append(child.text)
        elif child.tag in {f"{W}tab"}:
            parts.append("\t")
        elif child.tag in {f"{W}br", f"{W}cr"}:
            parts.append("\n")
    return _normalize_text("".join(parts))


def _table_rows(table_node: ET.Element) -> list[str]:
    rows: list[str] = []
    for row in table_node.findall(f"{W}tr"):
        cells: list[str] = []
        for cell in row.findall(f"{W}tc"):
            cell_parts = [_extract_run_text(paragraph) for paragraph in cell.findall(f".//{W}p")]
            cell_text = " ".join(part for part in cell_parts if part)
            if cell_text:
                cells.append(cell_text)
        row_text = " | ".join(cells)
        if row_text:
            rows.append(_normalize_text(row_text))
    return rows


def extract_blocks(docx_path: Path) -> list[RawBlock]:
    with zipfile.ZipFile(docx_path) as archive:
        document_xml = archive.read("word/document.xml")

    root = ET.fromstring(document_xml)
    body = root.find(f"{W}body")
    if body is None:
        return []

    blocks: list[RawBlock] = []
    index = 0
    for child in body:
        if child.tag == f"{W}p":
            text = _extract_run_text(child)
            if text:
                blocks.append(RawBlock(text=text, index=index, kind="paragraph"))
                index += 1
        elif child.tag == f"{W}tbl":
            for row_text in _table_rows(child):
                blocks.append(RawBlock(text=row_text, index=index, kind="table"))
                index += 1
    return blocks
