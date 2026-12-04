"""Evaluation harness for RAG retrieval quality.

Loads the evaluation dataset from eval/dataset.jsonl, retrieves top-5 chunks
using the Dense retrieval mode (Chroma vector search), and computes:
- Recall@1
- Recall@5
- MRR (Mean Reciprocal Rank)

Results are written as a markdown table to eval/results.md.
"""

import json
import logging
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Add project root to path so we can import src modules
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.config import settings
from src.retrieve import retrieve

logger = logging.getLogger(__name__)

EVAL_DIR: Path = Path(__file__).resolve().parent
DATASET_PATH: Path = EVAL_DIR / "dataset.jsonl"
RESULTS_PATH: Path = EVAL_DIR / "results.md"
TOP_K_RECALL: int = 5
MODES: List[str] = ["dense", "hybrid", "rerank"]


def load_dataset(path: Path = DATASET_PATH) -> List[Dict[str, Any]]:
    """Load the evaluation dataset from a JSONL file.

    Args:
        path: Path to the dataset.jsonl file.

    Returns:
        A list of dictionaries, each with keys: question, gold_doc_id, gold_chunk_id.
    """
    entries: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            entry: Dict[str, Any] = json.loads(line)
            entries.append(entry)
    logger.info("Loaded %d entries from %s", len(entries), path)
    return entries


def recall_at_k(
    retrieved_ids: List[str],
    gold_doc_id: str,
    gold_chunk_id: int,
    k: int,
) -> float:
    """Compute Recall@K for a single query.

    Args:
        retrieved_ids: List of retrieved chunk IDs in rank order (e.g. "doc_0", "doc_1").
        gold_doc_id: The gold (correct) document ID.
        gold_chunk_id: The gold (correct) chunk index.
        k: The cutoff rank.

    Returns:
        1.0 if the gold chunk ID appears in the top-k results, else 0.0.
    """
    target_id: str = f"{gold_doc_id}_{gold_chunk_id}"
    top_k_results: List[str] = retrieved_ids[:k]
    if target_id in top_k_results:
        return 1.0
    return 0.0


def mean_reciprocal_rank(
    retrieved_ids: List[str],
    gold_doc_id: str,
    gold_chunk_id: int,
) -> float:
    """Compute the Reciprocal Rank for a single query.

    Args:
        retrieved_ids: List of retrieved chunk IDs in rank order.
        gold_doc_id: The gold (correct) document ID.
        gold_chunk_id: The gold (correct) chunk index.

    Returns:
        1/rank if the gold chunk is found in the retrieved list, else 0.0.
    """
    target_id: str = f"{gold_doc_id}_{gold_chunk_id}"
    for rank, chunk_id in enumerate(retrieved_ids, start=1):
        if chunk_id == target_id:
            return 1.0 / rank
    return 0.0


def compute_mrr(
    all_retrieved: List[Tuple[List[str], str, int]],
) -> float:
    """Compute Mean Reciprocal Rank across all queries.

    Args:
        all_retrieved: List of (retrieved_ids, gold_doc_id, gold_chunk_id) tuples.

    Returns:
        The MRR value (0.0 if no queries, else the mean of reciprocal ranks).
    """
    if not all_retrieved:
        return 0.0
    rrs: List[float] = [
        mean_reciprocal_rank(retrieved, doc_id, chunk_id)
        for retrieved, doc_id, chunk_id in all_retrieved
    ]
    return sum(rrs) / len(rrs)


def compute_recall_at_k(
    all_retrieved: List[Tuple[List[str], str, int]],
    k: int,
) -> float:
    """Compute Recall@K across all queries.

    Args:
        all_retrieved: List of (retrieved_ids, gold_doc_id, gold_chunk_id) tuples.
        k: The cutoff rank.

    Returns:
        The mean Recall@K value (0.0 if no queries).
    """
    if not all_retrieved:
        return 0.0
    recalls: List[float] = [
        recall_at_k(retrieved, doc_id, chunk_id, k)
        for retrieved, doc_id, chunk_id in all_retrieved
    ]
    return sum(recalls) / len(recalls)


def retrieve_top_k(
    query: str,
    k: int = TOP_K_RECALL,
    mode: str = "dense",
) -> List[str]:
    """Retrieve top-k chunk IDs using the specified retrieval mode.

    Args:
        query: The natural language question to search for.
        k: Number of results to retrieve.
        mode: Retrieval mode ("dense", "hybrid", or "rerank").

    Returns:
        A list of chunk IDs (in the format "{doc_id}_{chunk_index}") in relevance order.
    """
    results = retrieve(query, mode=mode)
    return [result["id"] for result in results]



def write_results(
    results: Dict[str, float],
    num_queries: int,
    output_path: Path = RESULTS_PATH,
) -> None:
    """Write evaluation results as a markdown table.

    Args:
        results: Dictionary mapping metric names to values.
        num_queries: Number of queries evaluated.
        output_path: Path where the markdown results file will be written.
    """
    lines: List[str] = [
        "# RAG Evaluation Results",
        "",
        f"**Mode:** Dense (Baseline)",
        f"**Number of queries:** {num_queries}",
        "",
        "| Metric | Value |",
        "|--------|-------|",
    ]
    for metric_name, value in results.items():
        lines.append(f"| {metric_name} | {value:.4f} |")
    lines.append("")
    lines.append("---")
    lines.append("*Generated by eval/run_eval.py*")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    logger.info("Results written to %s", output_path)


def run_evaluation(mode: str = "dense") -> Dict[str, float]:
    """Run the evaluation pipeline for a specific retrieval mode.

    Loads the dataset, retrieves top-5 chunks for each question using the
    specified retrieval mode, computes Recall@1, Recall@5, and MRR, and
    writes results to eval/results.md.

    Args:
        mode: Retrieval mode ("dense", "hybrid", or "rerank").

    Returns:
        Dictionary mapping metric names to their computed values.
    """
    dataset: List[Dict[str, Any]] = load_dataset()
    if not dataset:
        raise ValueError("Evaluation dataset is empty.")

    all_retrieved: List[Tuple[List[str], str, int]] = []

    for entry in dataset:
        question: str = entry["question"]
        gold_doc_id: str = entry["gold_doc_id"]
        gold_chunk_id: int = entry["gold_chunk_id"]

        retrieved_ids: List[str] = retrieve_top_k(question, k=TOP_K_RECALL, mode=mode)
        all_retrieved.append((retrieved_ids, gold_doc_id, gold_chunk_id))
        logger.debug(
            "Query: %s | Retrieved: %s | Gold: %s_%d",
            question[:60],
            retrieved_ids,
            gold_doc_id,
            gold_chunk_id,
        )

    recall_1: float = compute_recall_at_k(all_retrieved, k=1)
    recall_5: float = compute_recall_at_k(all_retrieved, k=5)
    mrr: float = compute_mrr(all_retrieved)

    results: Dict[str, float] = {
        "Recall@1": recall_1,
        "Recall@5": recall_5,
        "MRR": mrr,
    }

    write_results(results, num_queries=len(dataset), mode=mode)
    return results


def run_all_evaluations() -> Dict[str, Dict[str, float]]:
    """Run evaluation for all retrieval modes and write combined results."""
    dataset: List[Dict[str, Any]] = load_dataset()
    if not dataset:
        raise ValueError("Evaluation dataset is empty.")

    all_results: Dict[str, Dict[str, float]] = {}

    for mode in MODES:
        logger.info("Running evaluation for mode: %s", mode)
        all_retrieved: List[Tuple[List[str], str, int]] = []

        for entry in dataset:
            question: str = entry["question"]
            gold_doc_id: str = entry["gold_doc_id"]
            gold_chunk_id: int = entry["gold_chunk_id"]

            retrieved_ids: List[str] = retrieve_top_k(question, k=TOP_K_RECALL, mode=mode)
            all_retrieved.append((retrieved_ids, gold_doc_id, gold_chunk_id))

        recall_1: float = compute_recall_at_k(all_retrieved, k=1)
        recall_5: float = compute_recall_at_k(all_retrieved, k=5)
        mrr: float = compute_mrr(all_retrieved)

        all_results[mode] = {
            "Recall@1": recall_1,
            "Recall@5": recall_5,
            "MRR": mrr,
        }

    write_combined_results(all_results, num_queries=len(dataset))
    return all_results


def write_results(
    results: Dict[str, float],
    num_queries: int,
    output_path: Path = RESULTS_PATH,
    mode: str = "dense",
) -> None:
    """Write evaluation results as a markdown table.

    Args:
        results: Dictionary mapping metric names to values.
        num_queries: Number of queries evaluated.
        output_path: Path where the markdown results file will be written.
        mode: Retrieval mode being evaluated.
    """
    lines: List[str] = [
        "# RAG Evaluation Results",
        "",
        f"**Mode:** {mode.upper()}",
        f"**Number of queries:** {num_queries}",
        "",
        "| Metric | Value |",
        "|--------|-------|",
    ]
    for metric_name, value in results.items():
        lines.append(f"| {metric_name} | {value:.4f} |")
    lines.append("")
    lines.append("---")
    lines.append("*Generated by eval/run_eval.py*")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    logger.info("Results written to %s", output_path)


def write_combined_results(
    results: Dict[str, Dict[str, float]],
    num_queries: int,
    output_path: Path = RESULTS_PATH,
) -> None:
    """Write combined evaluation results for all modes as a markdown table.

    Args:
        results: Dictionary mapping mode names to metric dictionaries.
        num_queries: Number of queries evaluated.
        output_path: Path where the markdown results file will be written.
    """
    lines: List[str] = [
        "# RAG Evaluation Results (All Modes)",
        "",
        f"**Number of queries:** {num_queries}",
        "",
        "| Mode | Recall@1 | Recall@5 | MRR |",
        "|------|----------|----------|-----|",
    ]

    for mode, metrics in results.items():
        recall_1 = metrics.get("Recall@1", 0.0)
        recall_5 = metrics.get("Recall@5", 0.0)
        mrr = metrics.get("MRR", 0.0)
        lines.append(f"| {mode} | {recall_1:.4f} | {recall_5:.4f} | {mrr:.4f} |")

    lines.append("")
    lines.append("---")
    lines.append("*Generated by eval/run_eval.py*")

    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    logger.info("Combined results written to %s", output_path)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    import sys

    if len(sys.argv) > 1:
        mode = sys.argv[1]
        if mode in MODES:
            eval_results: Dict[str, float] = run_evaluation(mode=mode)
            print(f"\n=== Evaluation Results ({mode.upper()}) ===")
            for metric, value in eval_results.items():
                print(f"  {metric}: {value:.4f}")
            print(f"\nResults written to {RESULTS_PATH}")
        else:
            print(f"Invalid mode: {mode}. Valid modes are: {', '.join(MODES)}")
    else:
        all_results = run_all_evaluations()
        print("\n=== Evaluation Results (All Modes) ===")
        for mode, metrics in all_results.items():
            print(f"\n**Mode: {mode}**")
            for metric, value in metrics.items():
                print(f"  {metric}: {value:.4f}")
        print(f"\nResults written to {RESULTS_PATH}")

