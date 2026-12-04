# RAG Evaluation Lab (rag-eval-lab) Design Spec

> **Goal:** Build a rigorous, measure-first RAG portfolio project where retrieval quality (Recall@1, Recall@5, MRR) and generation are systematically evaluated across multiple retrieval strategies (Dense, Contextual, Hybrid + Rerank).

## Architecture Overview

```mermaid
graph TD
    A[FastAPI Docs Markdown] -->|scripts/fetch_corpus.py| B[Raw Corpus data/corpus/]
    B -->|src/ingest.py| C[Contextual Chunker + Claude Cache]
    C -->|sentence-transformers| D[Chroma Vector DB]
    B -->|rank_bm25| E[BM25 Index]
    
    F[User / API /ask] --> G[src/retrieve.py]
    G -->|Mode A: Dense| D
    G -->|Mode B: Hybrid| D & E
    G -->|Mode C: Rerank| D & E & F2[BAAI/bge-reranker-base]
    
    G --> H[src/answer.py + Claude]
    H --> I[Answer + Cited Chunk IDs]
    
    J[eval/dataset.jsonl] --> K[eval/run_eval.py]
    G --> K
    K --> L[eval/results.md]
```

## Tech Stack
- **Python 3.11+**
- **FastAPI & Uvicorn**: API endpoints (`POST /ask`, `GET /`)
- **Chroma**: Local vector database for dense retrieval
- **sentence-transformers**: Embeddings (`BAAI/bge-small-en-v1.5`)
- **rank_bm25**: Keyword search (BM25)
- **transformers / torch**: Cross-encoder reranker (`BAAI/bge-reranker-base`)
- **Anthropic SDK**: Claude API for contextual chunk generation and answer synthesis
- **Pydantic / python-dotenv**: Configuration and settings
- **Pytest**: Unit testing for chunking, RRF, and evaluation metrics

## Module Specifications

### 1. Configuration (`src/config.py`)
Loads from `.env` using `pydantic-settings`:
- `ANTHROPIC_API_KEY`: string
- `CHROMA_PERSIST_DIR`: path (default `./data/chroma`)
- `EMBEDDING_MODEL`: string (default `BAAI/bge-small-en-v1.5`)
- `RERANKER_MODEL`: string (default `BAAI/bge-reranker-base`)
- `CHUNK_SIZE`: int (default 500)
- `CHUNK_OVERLAP`: int (default 50)

### 2. Corpus Fetcher (`scripts/fetch_corpus.py`)
- Downloads or clones FastAPI documentation (markdown files) from GitHub (`tiangolo/fastapi` repo docs/en/docs/) into `data/corpus/`.

### 3. Ingestion & Contextual Chunks (`src/ingest.py`)
- Parses markdown files into documents.
- Chunks text by `CHUNK_SIZE` and `CHUNK_OVERLAP`.
- **Contextual Chunks**: For each chunk, prompts Claude to generate a 1-2 sentence context situating the chunk within the broader document. Results are cached on disk (`data/context_cache.json`) to avoid redundant API calls.
- Embeds contextualized text chunks using `sentence-transformers` and upserts into Chroma along with metadata (source doc, chunk ID).

### 4. Retrieval Engine (`src/retrieve.py`)
Supports three selectable modes:
- **Dense**: Chroma vector search (`k=50` for reranking or `k=5` for standard).
- **Hybrid**: Dense retrieval + BM25 keyword search, combined using Reciprocal Rank Fusion (RRF, $k=60$).
- **Hybrid + Cross-Encoder Rerank**: Retrieves top 50 candidates from Hybrid search, passes them through `BAAI/bge-reranker-base`, and returns the top 5 re-scored chunks.

### 5. Answer Generation (`src/answer.py`)
- Takes top retrieved chunks, constructs a prompt for Claude, and generates an answer grounded in the chunks with inline citation IDs.

### 6. API (`src/api.py`)
- FastAPI app with `POST /ask` (accepts query and retrieval mode, returns answer, sources, and latency) and `GET /` (minimal web UI).

### 7. Evaluation (`eval/`)
- `eval/dataset.jsonl`: 40 question-to-gold-chunk mappings.
- `eval/run_eval.py`: Computes Recall@1, Recall@5, and MRR across configurations (Baseline Dense, +Contextual, +Hybrid, +Rerank) and outputs markdown table to `eval/results.md`.
