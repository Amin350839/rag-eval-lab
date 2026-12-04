"""Tests for RAG evaluation metrics.

Covers:
- recall_at_k: correct detection of gold chunk within top-k
- mean_reciprocal_rank: correct reciprocal rank computation
- compute_mrr: aggregation across multiple queries
- compute_recall_at_k: aggregation across multiple queries
- Edge cases: no matches, perfect match, empty inputs
"""

import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import pytest

# Ensure project root is on path
PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "eval"))

from run_eval import (
    compute_mrr,
    compute_recall_at_k,
    mean_reciprocal_rank,
    recall_at_k,
)


class TestRecallAtK:
    """Tests for the recall_at_k function."""

    def test_perfect_match_at_rank_1(self) -> None:
        """Gold chunk is the first retrieved item -> recall@k = 1.0."""
        retrieved: List[str] = ["doc1_0", "doc2_1", "doc3_2", "doc4_3", "doc5_4"]
        assert recall_at_k(retrieved, gold_doc_id="doc1", gold_chunk_id=0, k=5) == 1.0

    def test_match_within_top_k(self) -> None:
        """Gold chunk is 4th in the list, k=5 -> recall@5 = 1.0."""
        retrieved: List[str] = ["doc1_1", "doc2_0", "doc3_1", "doc4_0", "doc5_2"]
        assert recall_at_k(retrieved, gold_doc_id="doc4", gold_chunk_id=0, k=5) == 1.0

    def test_no_match_beyond_k(self) -> None:
        """Gold chunk is 5th but k=1 -> recall@1 = 0.0."""
        retrieved: List[str] = ["doc1_1", "doc2_0", "doc3_1", "doc4_0", "target_0"]
        assert recall_at_k(retrieved, gold_doc_id="target", gold_chunk_id=0, k=1) == 0.0

    def test_no_match_in_list(self) -> None:
        """Gold chunk is not in the retrieved list at all -> 0.0."""
        retrieved: List[str] = ["doc1_0", "doc2_1", "doc3_2"]
        assert recall_at_k(retrieved, gold_doc_id="nonexistent", gold_chunk_id=0, k=5) == 0.0

    def test_k_larger_than_list(self) -> None:
        """k exceeds list length; match still detected if present."""
        retrieved: List[str] = ["doc1_0"]
        assert recall_at_k(retrieved, gold_doc_id="doc1", gold_chunk_id=0, k=10) == 1.0

    def test_empty_retrieved(self) -> None:
        """Empty retrieved list -> recall = 0.0 for any gold."""
        assert recall_at_k([], gold_doc_id="doc1", gold_chunk_id=0, k=5) == 0.0

    def test_k_zero(self) -> None:
        """k=0 means no items considered -> 0.0 even if match present."""
        retrieved: List[str] = ["doc1_0", "doc2_1"]
        assert recall_at_k(retrieved, gold_doc_id="doc1", gold_chunk_id=0, k=0) == 0.0


class TestMeanReciprocalRank:
    """Tests for the mean_reciprocal_rank function."""

    def test_perfect_match_first_rank(self) -> None:
        """Gold is first -> RR = 1/1 = 1.0."""
        retrieved: List[str] = ["doc1_0", "doc2_1", "doc3_2"]
        assert mean_reciprocal_rank(retrieved, gold_doc_id="doc1", gold_chunk_id=0) == 1.0

    def test_match_at_rank_3(self) -> None:
        """Gold is third -> RR = 1/3."""
        retrieved: List[str] = ["docA_1", "docB_0", "docC_2", "docD_1"]
        assert mean_reciprocal_rank(retrieved, gold_doc_id="docC", gold_chunk_id=2) == pytest.approx(1.0 / 3.0)

    def test_match_at_rank_5(self) -> None:
        """Gold is fifth -> RR = 1/5 = 0.2."""
        retrieved: List[str] = ["a_0", "b_1", "c_2", "d_3", "gold_0"]
        assert mean_reciprocal_rank(retrieved, gold_doc_id="gold", gold_chunk_id=0) == 0.2

    def test_no_match(self) -> None:
        """Gold not in list -> RR = 0.0."""
        retrieved: List[str] = ["a_0", "b_1", "c_2"]
        assert mean_reciprocal_rank(retrieved, gold_doc_id="zzz", gold_chunk_id=9) == 0.0

    def test_empty_retrieved(self) -> None:
        """Empty list -> RR = 0.0."""
        assert mean_reciprocal_rank([], gold_doc_id="doc1", gold_chunk_id=0) == 0.0


class TestComputeMRR:
    """Tests for the compute_mrr aggregation function."""

    def test_perfect_mrr(self) -> None:
        """All golds are at rank 1 -> MRR = 1.0."""
        all_retrieved: List[Tuple[List[str], str, int]] = [
            (["doc1_0", "doc2_1", "doc3_2"], "doc1", 0),
            (["doc4_0", "doc5_1", "doc6_2"], "doc4", 0),
        ]
        assert compute_mrr(all_retrieved) == pytest.approx(1.0)

    def test_mixed_mrr(self) -> None:
        """One perfect match and one at rank 3 -> MRR = (1.0 + 1/3) / 2."""
        all_retrieved: List[Tuple[List[str], str, int]] = [
            (["doc1_0", "doc2_1", "doc3_2"], "doc1", 0),  # rank 1
            (["docA_1", "docB_0", "target_2", "docC_3"], "target", 2),  # rank 3
        ]
        expected: float = (1.0 + 1.0 / 3.0) / 2.0
        assert compute_mrr(all_retrieved) == pytest.approx(expected)

    def test_no_matches(self) -> None:
        """No golds found -> MRR = 0.0."""
        all_retrieved: List[Tuple[List[str], str, int]] = [
            (["docA_0", "docB_1"], "docX", 0),
            (["docC_0", "docD_1"], "docY", 9),
        ]
        assert compute_mrr(all_retrieved) == 0.0

    def test_empty_input(self) -> None:
        """Empty list -> MRR = 0.0."""
        assert compute_mrr([]) == 0.0


class TestComputeRecallAtK:
    """Tests for the compute_recall_at_k aggregation function."""

    def test_perfect_recall_at_1(self) -> None:
        """All golds at rank 1 -> Recall@1 = 1.0."""
        all_retrieved: List[Tuple[List[str], str, int]] = [
            (["doc1_0", "doc2_1"], "doc1", 0),
            (["doc3_0", "doc4_1"], "doc3", 0),
        ]
        assert compute_recall_at_k(all_retrieved, k=1) == 1.0

    def test_recall_at_5_with_miss(self) -> None:
        """One hit at rank 4, one miss -> Recall@5 = 0.5."""
        all_retrieved: List[Tuple[List[str], str, int]] = [
            (["a_0", "b_1", "c_2", "hit1_0", "d_3"], "hit1", 0),  # rank 4, k=5 -> hit
            (["x_0", "y_1", "z_2", "w_3", "v_4"], "miss", 99),  # not in list -> miss
        ]
        assert compute_recall_at_k(all_retrieved, k=5) == pytest.approx(0.5)

    def test_recall_at_1_miss(self) -> None:
        """Gold at rank 2 but k=1 -> Recall@1 = 0.0."""
        all_retrieved: List[Tuple[List[str], str, int]] = [
            (["a_0", "target_1"], "target", 1),
        ]
        assert compute_recall_at_k(all_retrieved, k=1) == 0.0

    def test_empty_input(self) -> None:
        """Empty list -> Recall@K = 0.0."""
        assert compute_recall_at_k([], k=5) == 0.0

    def test_all_misses(self) -> None:
        """No golds found anywhere -> 0.0."""
        all_retrieved: List[Tuple[List[str], str, int]] = [
            (["a_0", "b_1"], "zzz", 0),
            (["c_0", "d_1"], "yyy", 1),
        ]
        assert compute_recall_at_k(all_retrieved, k=5) == 0.0


class TestEdgeCases:
    """Additional edge cases for robustness."""

    def test_single_element_perfect(self) -> None:
        """Single item that matches the gold."""
        retrieved: List[str] = ["only_0"]
        assert recall_at_k(retrieved, gold_doc_id="only", gold_chunk_id=0, k=1) == 1.0
        assert mean_reciprocal_rank(retrieved, gold_doc_id="only", gold_chunk_id=0) == 1.0

    def test_single_element_no_match(self) -> None:
        """Single item that does not match the gold."""
        retrieved: List[str] = ["other_0"]
        assert recall_at_k(retrieved, gold_doc_id="target", gold_chunk_id=0, k=1) == 0.0
        assert mean_reciprocal_rank(retrieved, gold_doc_id="target", gold_chunk_id=0) == 0.0

    def test_chunk_id_zero_vs_nonzero(self) -> None:
        """Ensure chunk_id=0 is distinguished from chunk_id=1."""
        retrieved: List[str] = ["doc1_1"]
        # Looking for doc1_0 -> not found
        assert recall_at_k(retrieved, gold_doc_id="doc1", gold_chunk_id=0, k=5) == 0.0
        # Looking for doc1_1 -> found
        assert recall_at_k(retrieved, gold_doc_id="doc1", gold_chunk_id=1, k=5) == 1.0
