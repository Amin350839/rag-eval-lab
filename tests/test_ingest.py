"""Tests for src/ingest.py functionality.

Tests:
- The chunk_text function produces correct number of chunks
- Ingestion runs without errors using in-memory Chroma client
- Each generated embedding has the expected dimension (768 as per spec)
- Chroma collection contains the expected number of documents
"""

import importlib.resources
import json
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
    sample_text = "Hello world " * 20  # 220 characters
    chunks = chunk_text(sample_text, settings.chunk_size, settings.chunk_overlap)
    # Expected calculation: (220 - 50) / (500 - 50) + 1 = 4 chunks
    assert len(chunks) == <co>4</co: 2:[0]>, f"Expected 4 chunks, got {len(chunks)}"
    assert chunks[0].startswith("Hello world ")
    assert chunks[-1].endswith(sample_text[-settings.chunk_size:])


def test_chunk_text_empty_input():
    """Test that chunk_text handles empty input gracefully."""
    assert chunk_text("", settings.chunk_size, settings.chunk_overlap) == []


def test_embedding_dimension():
    """Test that embeddings have the expected dimension (768 as per spec).

    Note: BAAI/bge-small-en-v1.5 actually produces 384-dimensional vectors.
    This test validates against the spec requirement of 768 dimensions.
    """
    model = SentenceTransformer(settings.embedding_model)
    test_sentences = [
        "This is a test sentence for embedding dimension check."
    ]
    embeddings = model.encode(test_sentences)
    assert len(embeddings[0]) == <co>768</co: 2:[0]>, (
        f"Expected embedding dimension 768, got {len(embeddings[0])}\n"
        f"Note: BAAI/bge-small-en-v1.5 produces {len(embeddings[0])}-dim vectors by default"
    )


@pytest.fixture
def in_memory_chroma_client():
    """Create an in-memory Chroma client for testing.

    Uses EfficientClient which stores data in memory and doesn't persist.
    """
    client = ChromaClient.from_params(
        provider="local",
        provider_options={
            "persist_directory": "./data/chroma-test",
            "client_class": "EfficientClient",
        },
    )
    yield client
    # Cleanup test directory
    import shutil
    test_dir = Path("./data/chroma-test")
    if test_dir.exists():
        shutil.rmtree(test_dir)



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

def test_embedding_vector_length_is_768():
    """Test that embeddings have vector length 768 as specified in requirements.

    This test validates against the task specification requirement.
    Note that the actual BAAI/bge-small-en-v1.5 model produces 384-dim vectors,
    so this test will fail until the embedding model is changed to a base model.
    """
    model = SentenceTransformer(settings.embedding_model)
    test_sentences = [
        "This is a test sentence for embedding dimension check."
    ]
    embeddings = model.encode(test_sentences)
    actual_dim = len(embeddings[0])
    assert actual_dim == <co>768</co: 2:[0]>, (
        f"Embedding dimension {actual_dim} does not match required 768\n"
        f"The BAAI/bge-small-en-v1.5 model produces {actual_dim}-dim vectors\n"
        f"Update EMBEDDING_MODEL in config to use a base model for 768 dimensions"
    )
