from __future__ import annotations

from pathlib import Path

import typer

from rag_cli.core.config import Settings
from rag_cli.services.rag_service import RAGService


app = typer.Typer(add_completion=False, help="Conversational RAG CLI for UNT regulatory documents.")


@app.command()
def ingest(
    docs_dir: Path | None = typer.Option(None, help="Directory containing .docx files."),
    rebuild: bool = typer.Option(False, help="Recreate the local Chroma collection before ingestion."),
) -> None:
    """Extract, chunk, and index the .docx documents."""

    service = RAGService(Settings.from_env())
    document_count, chunk_count = service.ingest(docs_dir=docs_dir, rebuild=rebuild)
    typer.echo(f"Ingested {document_count} document(s) into {chunk_count} chunk(s).")


@app.command()
def chat(
    docs_dir: Path | None = typer.Option(None, help="Directory containing .docx files."),
    rebuild: bool = typer.Option(False, help="Recreate the local Chroma collection before chatting."),
    show_debug: bool = typer.Option(False, help="Print rewritten queries and retrieval scores."),
) -> None:
    """Start an interactive chat session."""

    settings = Settings.from_env()
    service = RAGService(settings)
    if rebuild:
        service.ingest(docs_dir=docs_dir or settings.docs_dir, rebuild=True)
    elif docs_dir and service.vector_store.count() == 0:
        service.ingest(docs_dir=docs_dir, rebuild=False)

    typer.echo("Interactive UNT RAG session. Type 'exit' or 'quit' to stop.")
    while True:
        try:
            question = input("User: ").strip()
        except (EOFError, KeyboardInterrupt):
            typer.echo("\nSession ended.")
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            typer.echo("Session ended.")
            break

        answer, _, search_query, results = service.answer(question)
        typer.echo(answer)
        if show_debug and results:
            typer.echo(f"Debug query: {search_query}")
            for item in results:
                typer.echo(
                    f"  - {item.source_file} | final={item.final_score:.3f} "
                    f"ce={item.cross_encoder_score:.3f} fusion={item.fusion_score:.3f} "
                    f"sim={item.similarity:.3f} bm25={item.bm25_score:.3f}"
                )


def main() -> None:
    app()
