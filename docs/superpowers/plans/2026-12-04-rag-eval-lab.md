# RAG Evaluation Lab Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a measure-first RAG portfolio project using FastAPI documentation as the corpus.

**Architecture:** Modular RAG pipeline with multiple retrieval modes (Dense, Hybrid, Rerank) and a systematic evaluation harness.

**Tech Stack:** Python 3.11, FastAPI, Chroma, sentence-transformers, rank_bm25, Anthropic Claude.

**Spec:** [docs/superpowers/specs/2026-12-04-rag-eval-lab-design.md](C:/Users/Werghi Amine/Documents/Qoder/2026-12-04/93e0aab0/docs/superpowers/specs/2026-12-04-rag-eval-lab-design.md)

## Global Constraints
- Python 3.11+
- Async implementation for API and retrieval
- Type hints for all functions
- Use `pydantic-settings` for configuration
- Use `sentence-transformers` BAAI/bge-small-en-v1.5 for embeddings
- Use `cross-encoder` BAAI/bge-reranker-base for reranking
- Disk caching for Claude contextual chunk generation

---

### Task 1: Project Scaffold and Dependencies

**Files:**
- Create: `pyproject.toml`
- Create: `.env.example`
- Create: `src/config.py`

**Interfaces:**
- Produces: `Settings` object in `src/config.py`

- [ ] **Step 1: Create pyproject.toml**
- [ ] **Step 2: Create src/config.py**
- [ ] **Step 3: Commit**

### Task 2: Corpus Fetcher

**Files:**
- Create: `scripts/fetch_corpus.py`

**Interfaces:**
- Produces: Files in `data/corpus/`

- [ ] **Step 1: Implement fetch_corpus.py using requests/git**
- [ ] **Step 2: Run script and verify data/corpus exists**
- [ ] **Step 3: Commit**

### Task 3: Ingestion and Baseline Indexing

**Files:**
- Create: `src/ingest.py`

**Interfaces:**
- Produces: Chroma collection "fastapi_docs"

- [ ] **Step 1: Implement basic chunking and embedding**
- [ ] **Step 2: Write test for chunking logic**
- [ ] **Step 3: Commit**

### Task 4: Evaluation Harness (Baseline)

**Files:**
- Create: `eval/dataset.jsonl`
- Create: `eval/run_eval.py`

**Interfaces:**
- Consumes: Retrieval mode (Dense)
- Produces: `eval/results.md` table

- [ ] **Step 1: Generate small synthetic eval dataset**
- [ ] **Step 2: Implement Recall and MRR metrics**
- [ ] **Step 3: Run baseline eval**
- [ ] **Step 4: Commit**

### Task 5: Contextual Chunks

**Files:**
- Modify: `src/ingest.py`
- Create: `data/context_cache.json`

- [ ] **Step 1: Implement Claude-based context generator**
- [ ] **Step 2: Implement disk caching for summaries**
- [ ] **Step 3: Re-index with context**
- [ ] **Step 4: Run eval and update results.md**
- [ ] **Step 5: Commit**

### Task 6: Hybrid Retrieval and Reranking

**Files:**
- Create: `src/retrieve.py`

**Interfaces:**
- Produces: `retrieve(query, mode="dense|hybrid|rerank")`

- [ ] **Step 1: Implement Hybrid (Dense + BM25) with RRF**
- [ ] **Step 2: Implement Reranking layer**
- [ ] **Step 3: Run final eval for all modes**
- [ ] **Step 4: Commit**

### Task 7: Answer Generation and API

**Files:**
- Create: `src/answer.py`
- Create: `src/api.py`

- [ ] **Step 1: Implement Answer generation with citations**
- [ ] **Step 2: Build FastAPI endpoints**
- [ ] **Step 3: Verify with manual /ask request**
- [ ] **Step 4: Commit**

### Task 8: Final Polish and README

**Files:**
- Create: `README.md`

- [ ] **Step 1: Write README with Mermaid and Results**
- [ ] **Step 2: Final cleanup**
- [ ] **Step 3: Commit**
