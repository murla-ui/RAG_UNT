# Conversational RAG CLI for UNT Regulations

This repository contains a command-line RAG assistant that answers questions about the provided UNT regulatory `.docx` files, keeps conversational context for follow-up questions, and refuses to answer when the information is not grounded in the knowledge base.

## Functionality

- Chunks documents by logical units, favoring headings, numbered rules, and adjacent supporting paragraphs.
- Stores embeddings in a local ChromaDB collection on disk.
- Retrieves candidates with dense vector search plus BM25, then reranks them with a cross-encoder.
- Supports a continuous chat session with bounded conversation memory and follow-up query rewriting.
- Forces source-grounded answers with file citations such as `[204_ru.docx]`.
- Returns a knowledge-base refusal instead of using general world knowledge when retrieval is weak.

## Project structure

The project follows a modular, domain-driven structure to ensure separation of concerns:

- `src/rag_cli/core/`: Application core components, including configuration (`config.py`) and data models (`models.py`).
- `src/rag_cli/data/`: Data ingestion, `.docx` text extraction (`documents.py`), and logical chunking (`chunking.py`).
- `src/rag_cli/retrieval/`: Hybrid search orchestration (`pipeline.py`), vector persistence (`vector_store.py`), BM25 indexing (`lexical.py`), and cross-encoder reranking (`reranker.py`, `ranking.py`).
- `src/rag_cli/llm/`: LLM integration for generation, embeddings, and query rewriting (`gemini_client.py`), and conversational memory management (`memory.py`).
- `src/rag_cli/app/`: User interfaces, including the Typer CLI commands (`cli.py`).
- `src/rag_cli/services/`: End-to-end business logic orchestration for ingestion and QA (`rag_service.py`).

## Chunking

The chunker starts new chunks on legal-style structural cues instead of every N characters:

- headings like `Глава`, `Приложение`, `Правила`
- numbered clauses like `1.` or `2)`
- adjacent explanatory paragraphs that belong to the same rule
- detached numbering fragments that Word sometimes stores separately, such as `1` on one line and the actual rule text on the next

This keeps appeal rules, deadlines, exceptions, and annex content more intact during retrieval.

## Conversational memory strategy

The CLI keeps a bounded list of recent turns and compresses older turns into a short summary. Each new user message is rewritten into a standalone retrieval query using:

- summarized older context
- recent turns
- the latest question

## Strategy against hallucination

It combines:

- dense vector retrieval from Chroma
- BM25 lexical retrieval over the indexed chunks
- reciprocal-rank fusion to merge both candidate lists
- a cross-encoder reranker before generation
- automatic fallback to fused vector + BM25 retrieval if the cross-encoder model is unavailable
- a minimum grounding threshold before generation

If retrieval is weak, the CLI returns:

- `I couldn't find that in the knowledge base.`
- `Я не нашел эту информацию в базе знаний.`

depending on the user's question language.

## Setup

1. Create and activate a virtual environment.
2. Install the package:

```bash
python -m pip install -e ".[dev]"
```

3. Copy `.env.example` to `.env` and set your Google AI Studio key.

On the first chat run, `sentence-transformers` may download the configured cross-encoder model from Hugging Face.

## Usage

Build the local vector index:

```bash
unt-rag ingest --rebuild
```

Start the interactive CLI:

```bash
unt-rag chat
```
Example run:
![alt text](image.png)

## Verification

Run the unit tests:

```bash
python -m pytest
```

Syntax-check the package:

```bash
python -m compileall src
```
