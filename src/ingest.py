"""Ingestion and baseline indexing for FastAPI documentation corpus.

Loads markdown documents from data/corpus/, chunks them using
CHUNK_SIZE and CHUNK_OVERLAP, embeds chunks with sentence-transformers
(BAAI/bge-small-en-v1.5), and upserts into a Chroma collection
named "fastapi_docs".
"""

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Tuple

import chromadb
from chromadb.api import ClientAPI
from chromadb.utils import embedding_functions
from sentence_transformers import SentenceTransformer

from src.config import settings

logger = logging.getLogger(__name__)

CORPUS_DIR: Path = Path("data/corpus")
COLLECTION_NAME: str = "fastapi_docs"
CONTEXT_CACHE_PATH: Path = Path("data/context_cache.json")


def chunk_text(text: str, chunk_size: int, chunk_overlap: int) -> List[str]:
    """Split text into overlapping chunks.

    Args:
        text: The input text to chunk.
        chunk_size: Maximum characters per chunk.
        chunk_overlap: Number of characters to overlap between consecutive chunks.

    Returns:
        A list of text chunks.
    """
    if not text:
        return []

    chunks: List[str] = []
    start: int = 0
    text_len: int = len(text)
    step: int = chunk_size - chunk_overlap

    while start < text_len:
        end: int = min(start + chunk_size, text_len)
        chunks.append(text[start:end])
        if end == text_len:
            break
        start = end - chunk_overlap

    return chunks


def load_documents(corpus_dir: Path) -> List[Tuple[str, str]]:
    """Load all markdown documents from the corpus directory.

    Args:
        corpus_dir: Path to the directory containing .md files.

    Returns:
        A list of (document_id, text_content) tuples.
    """
    documents: List[Tuple[str, str]] = []
    for file_path in sorted(corpus_dir.glob("*.md")):
        doc_id: str = file_path.stem
        content: str = file_path.read_text(encoding="utf-8")
        documents.append((doc_id, content))
        logger.info("Loaded document: %s (%d chars)", doc_id, len(content))
    return documents


def generate_contextual_chunk(
    chunk: str,
    doc_id: str,
    cache: Dict[str, str],
) -> str:
    """Generate a contextual chunk for the given text.

    In the full implementation, this calls the Anthropic API to produce
    a 1-2 sentence context that situates the chunk within the document.
    Results are cached on disk to avoid redundant API calls.

    Args:
        chunk: The raw chunk text.
        doc_id: The source document identifier.
        cache: The in-memory context cache.

    Returns:
        The contextualized chunk text.
    """
    cache_key: str = f"{doc_id}::{hash(chunk)}"
    if cache_key in cache:
        return cache[cache_key]

    # Placeholder: in the full pipeline, this would call Claude API
    # to generate a 1-2 sentence contextual summary for the chunk.
    contextual_chunk: str = chunk
    cache[cache_key] = contextual_chunk
    return contextual_chunk


def load_context_cache() -> Dict[str, str]:
    """Load the on-disk context cache.

    Returns:
        A dictionary mapping cache keys to contextual chunks.
    """
    if CONTEXT_CACHE_PATH.exists():
        with open(CONTEXT_CACHE_PATH, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def save_context_cache(cache: Dict[str, str]) -> None:
    """Persist the context cache to disk."""
    CONTEXT_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(CONTEXT_CACHE_PATH, "w", encoding="utf-8") as f:
        json.dump(cache, f, ensure_ascii=False, indent=2)


def create_chroma_collection(
    persist_dir: str,
) -> Tuple[ClientAPI, "chromadb.Collection"] :
    """Create or get a persistent Chroma collection.

    Args:
        persist_dir: Directory for Chroma persistent storage.

    Returns:
        A tuple of (client, collection).
    """
    Path(persist_dir).mkdir(parents=True, exist_ok=True)
    client: ClientAPI = chromadb.PersistentClient(path=persist_dir)
    embedding_fn: embedding_functions.SentenceTransformerEmbeddingFunction = (
        embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=settings.embedding_model
        )
    )
    collection: "chromadb.Collection" = client.get_or_create_collection(
        name=COLLECTION_NAME,
        embedding_function=embedding_fn,
        metadata={"hnsw:space": "cosine"},
    )
    return client, collection


def ingest_corpus(corpus_dir: Path = CORPUS_DIR) -> int:
    """Ingest the entire corpus into Chroma.

    Args:
        corpus_dir: Directory containing markdown source files.

    Returns:
        Total number of chunks ingested.
    """
    documents: List[Tuple[str, str]] = load_documents(corpus_dir)
    cache: Dict[str, str] = load_context_cache()
    model: SentenceTransformer = SentenceTransformer(settings.embedding_model)

    client: ClientAPI
    collection: "chromadb.Collection"
    client, collection = create_chroma_collection(settings.chroma_persist_dir)

    total_chunks: int = 0

    for doc_id, text in documents:
        chunks: List[str] = chunk_text(
            text, settings.chunk_size, settings.chunk_overlap
        )
        if not chunks:
            continue

        # Apply contextual chunking (cached)
        contextual_chunks: List[str] = [
            generate_contextual_chunk(chunk, doc_id, cache) for chunk in chunks
        ]

        # Compute embeddings
        embeddings: List[List[float]] = model.encode(contextual_chunks).tolist()

        ids: List[str] = [f"{doc_id}_{i}" for i in range(len(chunks))]
        metadatas: List[Dict[str, Any]] = [
            {"source": doc_id, "chunk_id": i} for i in range(len(chunks))
        ]

        collection.upsert(
            ids=ids,
            documents=contextual_chunks,
            embeddings=embeddings,
            metadatas=metadatas,
        )
        total_chunks += len(chunks)
        logger.info(
            "Ingested %d chunks from %s", len(chunks), doc_id
        )

    save_context_cache(cache)
    logger.info(
        "Ingestion complete: %d total chunks in collection '%s'",
        total_chunks,
        COLLECTION_NAME,
    )
    return total_chunks


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    count: int = ingest_corpus()
    print(f"Successfully ingested {count} chunks into '{COLLECTION_NAME}'.")
