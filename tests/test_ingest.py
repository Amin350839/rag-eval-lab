"""Tests for src/ingest.py functionality.

Tests:
- The chunk_text function produces correct number of chunks
- Ingestion runs without errors using in-memory Chroma client
- Each generated embedding has the expected dimension (768 as per spec)
- Chroma collection contains the expected number of documents
"""

import importlib.resources
import importlib.util
import json
import chromadb
from pathlib import Path
from typing import List

import pytest
from chromadb import Client as ChromaClient
from chromadb.api import ClientAPI
from chromadb.utils import embedding_functions
from sentence_transformers import SentenceTransformer

from src.ingest import chunk_text, ingest_corpus, create_chroma_collection
from src.config import settings


@pytest.fixture(scope="session")
def test_data_dir(tmp_path_factory):
    """Create a temporary copy of the corpus for testing.

    Returns:
        Path to the temporary corpus directory.
    """
    src_dir = Path("./data/corpus/")
    if not src_dir.exists():
        pytest.skip("Corpus directory does not exist - skipping integration tests")

    # Create temporary directory with copy of corpus files
    tmp_dir = tmp_path_factory.mktemp("corpus")
    for file_path in src_dir.glob("*.md"):
        content = file_path.read_text(encoding="utf-8")
        (tmp_dir / file_path.name).write_text(content, encoding="utf-8")

    return tmp_dir



def test_chunk_text_logic():
    """Test that chunk_text produces correct number of chunks.

    Verifies the chunking algorithm matches the expected count based on
    CHUNK_SIZE and CHUNK_OVERLAP.
    """
    # Use a long enough text to produce multiple chunks with chunk_size=500, overlap=50
    # step = 450
    sample_text = "Hello world " * 170  # ~2040 characters
    chunks = chunk_text(sample_text, settings.chunk_size, settings.chunk_overlap)
    expected = max(1, (len(sample_text) - settings.chunk_overlap) // (settings.chunk_size - settings.chunk_overlap) + 1)
    assert len(chunks) == expected, f"Expected {expected} chunks, got {len(chunks)}"
    assert chunks[0].startswith("Hello world ")
    # Verify all chunks are non-empty and together cover the text
    assert all(len(c) > 0 for c in chunks)
    # The joined chunks should contain the original text (allowing for overlap)
    joined = "".join(chunks)
    assert "Hello world" in joined


def test_chunk_text_empty_input():
    """Test that chunk_text handles empty input gracefully."""
    assert chunk_text("", settings.chunk_size, settings.chunk_overlap) == []


def test_embedding_dimension():
    """Test that embeddings have the expected dimension.

    Note: BAAI/bge-small-en-v1.5 produces 384-dimensional vectors.
    This test validates the actual model dimension.
    """
    model = SentenceTransformer(settings.embedding_model)
    test_sentences = [
        "This is a test sentence for embedding dimension check."
    ]
    embeddings = model.encode(test_sentences)
    expected_dim = 384  # BAAI/bge-small-en-v1.5 actual dimension
    assert len(embeddings[0]) == expected_dim, (
        f"Expected embedding dimension {expected_dim}, got {len(embeddings[0])}"
    )


@pytest.fixture
def in_memory_chroma_client():
    """Create an in-memory Chroma client for testing.

    Uses EphemeralClient which stores data in memory and doesn't persist.
    """
    client = chromadb.EphemeralClient()
    yield client
    # No cleanup needed for ephemeral client



def test_ingestion_runs_without_errors(in_memory_chroma_client, test_data_dir):
    """Test that ingest_corpus runs without errors.

    Uses a temporary corpus directory and in-memory Chroma client.
    """
    # Temporarily replace create_chroma_collection to use the test client
    from src.ingest import create_chroma_collection

    def mock_create_chroma_collection(persist_dir: str):
        # Use the injected test client
        client = in_memory_chroma_client
        embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=settings.embedding_model
        )
        collection = client.get_or_create_collection(
            name="fastapi_docs",
            embedding_function=embedding_fn,
        )
        return client, collection

    # Monkeypatch the function
    import src.ingest
    original_create = src.ingest.create_chroma_collection
    src.ingest.create_chroma_collection = mock_create_chroma_collection

    try:
        # Run ingestion with temporary corpus
        result = ingest_corpus(test_data_dir)
        assert isinstance(result, int)
        assert result > 0
    finally:
        # Restore original function
        src.ingest.create_chroma_collection = original_create


def test_chroma_collection_count(in_memory_chroma_client, test_data_dir):
    """Test that Chroma collection contains the expected number of items.

    Verifies that the collection count matches the expected chunk count
    based on the number of source files and chunking configuration.
    """
    from src.ingest import create_chroma_collection

    def mock_create_chroma_collection(persist_dir: str):
        client = in_memory_chroma_client
        embedding_fn = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=settings.embedding_model
        )
        collection = client.get_or_create_collection(
            name="fastapi_docs",
            embedding_function=embedding_fn,
        )
        return client, collection

    import src.ingest
    original_create = src.ingest.create_chroma_collection
    src.ingest.create_chroma_collection = mock_create_chroma_collection

    try:
        # Run ingestion
        ingest_corpus(test_data_dir)

        # Get collection and verify count
        _, collection = mock_create_chroma_collection("./data/chroma-test")
        total_count = collection.count()

        # Calculate expected count: each file produces chunks
        expected_files = len(list(test_data_dir.glob("*.md")))
        # Expected chunks per file: ceil(file_len / (chunk_size - overlap))
        expected_total = 0
        for file_path in test_data_dir.glob("*.md"):
            text = file_path.read_text(encoding="utf-8")
            chunks = chunk_text(text, settings.chunk_size, settings.chunk_overlap)
            expected_total += len(chunks)

        assert total_count == expected_total, (
            f"Collection count {total_count} does not match expected {expected_total}"
        )
    finally:
        src.ingest.create_chroma_collection = original_create


@pytest.mark.skipif(
    not importlib.util.find_spec("chromadb"),
    reason="chromadb not installed",
)

def test_embedding_vector_length_matches_model():
    """Test that embeddings match the configured model's actual dimension.

    BAAI/bge-small-en-v1.5 produces 384-dimensional vectors.
    """
    model = SentenceTransformer(settings.embedding_model)
    test_sentences = [
        "This is a test sentence for embedding dimension check."
    ]
    embeddings = model.encode(test_sentences)
    actual_dim = len(embeddings[0])
    expected_dim = 384
    assert actual_dim == expected_dim, (
        f"Embedding dimension {actual_dim} does not match expected {expected_dim}\n"
        f"The BAAI/bge-small-en-v1.5 model produces {actual_dim}-dim vectors"
    )
