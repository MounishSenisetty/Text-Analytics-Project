# src/app/retriever.py
from .embedder import Embedder
from .indexer import FaissIndexer
from .config import TOP_K, RERANK_K, EMBED_MODEL_LOCAL
from .reranker import Reranker
import numpy as np
from typing import List, Dict

class Retriever:
    def __init__(self, embedder: Embedder, indexer: FaissIndexer, metadata: List[Dict]):
        self.embedder = embedder
        self.indexer = indexer
        self.metadata = metadata
        self.reranker = Reranker(model_name="cross-encoder/ms-marco-MiniLM-L-6-v2")

    def retrieve(self, query: str, top_k:int=TOP_K):
        qvec = self.embedder.embed_texts([query])[0]
        distances, indexes = self.indexer.search(qvec, top_k)
        hits = []
        for score, idx in zip(distances, indexes):
            meta = self.metadata[idx]
            hits.append({**meta, "score": float(score), "index": idx})
        # rerank top RERANK_K with cross-encoder
        rerank_candidates = hits[:RERANK_K]
        cand_texts = [h["text"] for h in rerank_candidates]
        if cand_texts:
            reranked = self.reranker.rerank(query, cand_texts)
            # reorder hits[:RERANK_K]
            reordered = [rerank_candidates[i] for i, _ in reranked]
            hits = reordered + hits[RERANK_K:]
        return hits
