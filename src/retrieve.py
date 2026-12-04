"""Retrieval engine for RAG evaluation lab.

Supports Dense (vector), Hybrid (Dense + BM25), and Hybrid+Rerank retrieval modes.
"""

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer
from chromadb.utils import embedding_functions

from src.config import settings
from src.ingest import create_chroma_collection

logger = logging.getLogger(__name__)

# BM25 requires tokenization. Simple whitespace-based tokenization for now.
def _tokenize(text: str) -> List[str]:
    return text.lower().split()

class RetrievalEngine:
    def __init__(self) -> None:
        self.chroma_client, self.collection = create_chroma_collection(settings.chroma_persist_dir)
        self.embedding_model = SentenceTransformer(settings.embedding_model)
        self.reranker = CrossEncoder(settings.reranker_model)
        
        # Build BM25 index on the fly
        logger.info("Building BM25 index...")
        results = self.collection.get(include=["documents", "metadatas"])
        self.documents = results["documents"]
        self.metadatas = results["metadatas"]
        self.ids = results["ids"]
        
        tokenized_corpus = [_tokenize(doc) for doc in self.documents]
        self.bm25 = BM25Okapi(tokenized_corpus)
        logger.info("BM25 index built.")

    def _rrf(self, dense_results: List[Tuple[str, float]], bm25_results: List[Tuple[str, float]], k: int = 60) -> List[Tuple[str, float]]:
        """Reciprocal Rank Fusion."""
        scores: Dict[str, float] = {}
        
        # Dense ranking
        for rank, (doc_id, _) in enumerate(dense_results):
            scores[doc_id] = scores.get(doc_id, 0) + 1.0 / (k + rank + 1)
            
        # BM25 ranking
        for rank, (doc_id, _) in enumerate(bm25_results):
            scores[doc_id] = scores.get(doc_id, 0) + 1.0 / (k + rank + 1)
            
        sorted_results = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_results

    def retrieve(self, query: str, mode: str = "dense", top_k: int = 5) -> List[Dict[str, Any]]:
        """Retrieve chunks based on the specified mode."""
        
        if mode == "dense":
            results = self.collection.query(query_texts=[query], n_results=top_k)
            retrieved_ids = results["ids"][0]
            retrieved_scores = results["distances"][0]
            return [{"id": id_, "score": score, "content": self.documents[self.ids.index(id_)]}
                    for id_, score in zip(retrieved_ids, retrieved_scores)]
            
        elif mode in ["hybrid", "rerank"]:
            # Dense
            dense_query_embedding = self.embedding_model.encode(query)
            dense_results_raw = self.collection.query(query_embeddings=[dense_query_embedding], n_results=50)
            dense_results = list(zip(dense_results_raw["ids"][0], dense_results_raw["distances"][0]))
            
            # BM25
            tokenized_query = _tokenize(query)
            bm25_scores = self.bm25.get_scores(tokenized_query)
            # Map BM25 scores back to IDs
            bm25_results = []
            for i, score in enumerate(bm25_scores):
                bm25_results.append((self.ids[i], score))
            bm25_results.sort(key=lambda x: x[1], reverse=True)
            bm25_results = bm25_results[:50]
            
            # RRF
            rrf_results = self._rrf(dense_results, bm25_results)
            
            if mode == "hybrid":
                retrieved_ids = [id_ for id_, _ in rrf_results[:top_k]]
                return [{"id": id_, "score": 0.0, "content": self.documents[self.ids.index(id_)]}
                        for id_ in retrieved_ids]
            
            # Rerank
            candidate_ids = [id_ for id_, _ in rrf_results[:50]]
            # Fetch full text for candidates
            candidate_docs = []
            for cid in candidate_ids:
                idx = self.ids.index(cid)
                candidate_docs.append(self.documents[idx])
                
            pairs = [(query, doc) for doc in candidate_docs]
            rerank_scores = self.reranker.predict(pairs)
            
            reranked = sorted(zip(candidate_ids, rerank_scores), key=lambda x: x[1], reverse=True)
            retrieved_ids = [id_ for id_, _ in reranked[:top_k]]
            return [{"id": id_, "score": score, "content": self.documents[self.ids.index(id_)]}
                    for id_, score in reranked[:top_k]]
            
        else:
            raise ValueError(f"Unknown retrieval mode: {mode}")

# Singleton instance for easy access
_engine: Optional[RetrievalEngine] = None

def retrieve(query: str, mode: str = "dense") -> List[Dict[str, Any]]:
    """Retrieve chunks based on the specified mode."""
    global _engine
    if _engine is None:
        _engine = RetrievalEngine()
        
    return _engine.retrieve(query, mode=mode)
