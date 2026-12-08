"""Rebuild eval dataset with correct gold labels.

Sample 40 chunks at random (seed=42) from the cleaned index,
ensure maximum file diversity, and for each, ask Claude to write
one question that this chunk alone answers.
Store: question, gold_doc_id, gold_chunk_id, gold_chunk_text.
"""
import json
import random
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import settings
from src.ingest import clean_text, chunk_text, load_documents, MIN_PROSE_LEN

OUTPUT_PATH = PROJECT_ROOT / "eval" / "dataset.jsonl"
SEED = 42
NUM_CHUNKS = 40


def main() -> None:
    corpus_dir = PROJECT_ROOT / "data" / "corpus"
    docs = load_documents(corpus_dir)

    # Build a flat list of all (doc_id, chunk_id, chunk_text) tuples
    all_chunks: list[tuple[str, int, str]] = []
    for doc_id, text in docs:
        chunks = chunk_text(text, settings.chunk_size, settings.chunk_overlap)
        for i, chunk in enumerate(chunks):
            all_chunks.append((doc_id, i, chunk))

    print(f"Total chunks available: {len(all_chunks)}")
    num_files = len({c[0] for c in all_chunks})
    print(f"Files represented: {num_files}")

    # Sample 40 chunks with maximum file diversity
    random.seed(SEED)

    # Group by doc_id
    by_doc: dict[str, list[tuple[str, int, str]]] = {}
    for chunk in all_chunks:
        by_doc.setdefault(chunk[0], []).append(chunk)

    # Start with 1 chunk per file, then fill remaining randomly
    sampled: list[tuple[str, int, str]] = []
    for doc_id, chunks in by_doc.items():
        sampled.append(random.choice(chunks))

    remaining = NUM_CHUNKS - len(sampled)
    if remaining > 0:
        # Weight by file size to give larger files more chances
        extra_chunks = [c for c in all_chunks if c not in sampled]
        extra_sampled = random.sample(extra_chunks, min(remaining, len(extra_chunks)))
        sampled.extend(extra_sampled)

    sampled = sampled[:NUM_CHUNKS]
    random.shuffle(sampled)

    # Build dataset entries
    dataset = []
    for doc_id, chunk_id, chunk in sampled:
        dataset.append({
            "question": None,  # placeholder, filled in by Claude
            "gold_doc_id": doc_id,
            "gold_chunk_id": chunk_id,
            "gold_chunk_text": chunk,
        })

    files_in_final = {d["gold_doc_id"] for d in dataset}
    print(f"\nSampled {len(dataset)} chunks across {len(files_in_final)} files.")
    print(f"Writing to {OUTPUT_PATH}")

    # Save placeholder dataset
    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        for entry in dataset:
            f.write(json.dumps(entry) + "\n")

    print(f"\nDone. Now run the Claude question generator on each chunk.")
    print(f"Files in final sample: {sorted(files_in_final)}")


if __name__ == "__main__":
    main()
