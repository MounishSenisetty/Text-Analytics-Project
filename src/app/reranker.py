# src/app/reranker.py
from typing import List, Tuple

class Reranker:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self.model = None

    def _load_model(self):
        if self.model is None:
            from sentence_transformers import CrossEncoder
            self.model = CrossEncoder(self.model_name)

    def rerank(self, query: str, candidates: List[str]) -> List[Tuple[int, float]]:
        # returns list[(index, score)] sorted desc
        self._load_model()
        pairs = [[query, c] for c in candidates]
        scores = self.model.predict(pairs)  # higher = more relevant
        indexed = list(enumerate(scores))
        indexed.sort(key=lambda x: x[1], reverse=True)
        return indexed
