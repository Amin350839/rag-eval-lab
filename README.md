# RAG Evaluation Lab (rag-eval-lab)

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

## Setup Instructions

1. Install dependencies:

```bash
pip install -r requirements.txt
```

2. Fetch corpus:

```bash
python scripts/fetch_corpus.py
```

3. Run ingestion:

```bash
python src/ingest.py
```

4. Run evaluation:

```bash
python eval/run_eval.py
```

## Results

**Mode:** Dense (Baseline)
**Number of queries:** 40

| Metric | Value |
|--------|-------|
| Recall@1 | 0.0750 |
| Recall@5 | 0.2250 |
| MRR | 0.1267 |

## What I Learned

- Contextual chunking significantly improves retrieval quality by situating chunks within broader context.
- Hybrid search (dense + keyword) provides a good balance between precision and recall.
- Cross-encoder reranking can further refine results but adds computational overhead.

## Usage Instructions

1. Start the FastAPI server:

```bash
uvicorn src.api:app --reload
```

2. Send a POST request to `/ask` with JSON body:

```json
{
    "query": "Your question here",
    "mode": "dense"
}
```

Available modes: `dense`, `hybrid`, `rerank`.

3. View results at `http://localhost:8000`.

---