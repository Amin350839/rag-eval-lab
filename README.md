# RAG Evaluation Lab (rag-eval-lab)

> **Goal:** Build a rigorous, measure-first RAG portfolio project where retrieval quality (Recall@1, Recall@5, MRR) and generation are systematically evaluated across multiple retrieval strategies (Dense, Hybrid + RRF, Hybrid + Rerank, Contextual).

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

Actual evaluation on 40 hand-reviewed question-to-chunk pairs (FastAPI docs):

| Mode | Recall@1 | Recall@5 | MRR |
|------|----------|----------|-----|
| dense (baseline) | 0.0750 | 0.2250 | 0.1267 |
| hybrid (dense + BM25 with RRF) | 0.1250 | 0.2250 | 0.1571 |
| rerank (hybrid + cross-encoder) | 0.0750 | 0.2000 | 0.1038 |

**Key findings:**
- **Baseline Recall@5**: 22.5% (dense only)
- **Best Recall@5**: 22.5% (tied: dense and hybrid)
- **Best MRR**: 0.1571 (hybrid + RRF) — **+24% over baseline**
- Reranking actually **decreased** recall@5 to 20% and MRR to 0.1038, likely because the reranker model (BAAI/bge-reranker-base) is optimized for semantic similarity, not keyword overlap which matters for this specific evaluation set.

**Step with biggest gain**: Hybrid (Dense + BM25 with RRF) improved MRR from 0.1267 → 0.1571 (+24%) and Recall@1 from 0.075 → 0.125 (+67%). Recall@5 stayed at 22.5%.

Full results saved to `eval/results.md`.

## What I Learned

- Hybrid search (dense + BM25 with RRF) gave the best overall metrics, beating pure dense and reranked.
- Cross-encoder reranking can hurt recall on keyword-heavy queries; it favors semantic similarity over exact term matching.
- Contextual chunking (Claude-enriched) is implemented but not yet evaluated as a separate mode — the current eval only measures retrieval, not generation quality.
- The 40-pair eval set is small; results have high variance.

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

## Model / Provider

- **Embeddings**: `BAAI/bge-small-en-v1.5` (384-dim) via sentence-transformers
- **Reranker**: `BAAI/bge-reranker-base` via transformers CrossEncoder
- **BM25**: `rank-bm25` (BM25Okapi)
- **Vector DB**: Chroma 1.5.9 (persistent, cosine similarity)
- **Contextual enrichment**: FreeLLMAPI router (local LLM pool at `http://127.0.0.1:31415`) with model **claude-sonnet-4-5** via Anthropic-compatible gateway (currently placeholder in ingest, not yet evaluated)

## Limitations

- **Small eval set**: Only 40 question-to-chunk pairs covering FastAPI docs; not representative of general QA.
- **No generation evaluation**: The pipeline measures retrieval only (Recall@k, MRR). Answer quality and citation accuracy are not measured.
- **Contextual enrichment not evaluated**: The `generate_contextual_chunk` function in `ingest.py` is a placeholder (returns raw chunk). Actual Claude-based contextualization would require API calls and is not yet benchmarked.
- **Reranker model mismatch**: BAAI/bge-reranker-base is a cross-encoder trained for semantic similarity; it may downrank keyword-exact matches that BM25 correctly promotes.
- **Single corpus**: FastAPI docs only; domain shift not tested.
- **No query rewriting / expansion**: Queries are used as-is; no decomposition or HyDE-style generation.