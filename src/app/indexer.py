# src/app/indexer.py
import faiss, os, pickle
import numpy as np
from pathlib import Path
from .config import FAISS_INDEX_PATH, EMBED_DIR
from typing import List, Dict

class FaissIndexer:
    def __init__(self, dim:int):
        self.dim = dim
        self.index = faiss.IndexFlatL2(dim)

    def add(self, vectors: List[List[float]]):
        arr = np.array(vectors).astype("float32")
        self.index.add(arr)

    def save(self, path=FAISS_INDEX_PATH):
        faiss.write_index(self.index, str(path))

    @classmethod
    def load(cls, path=FAISS_INDEX_PATH):
        idx = faiss.read_index(str(path))
        inst = cls(dim=idx.d)
        inst.index = idx
        return inst

    def search(self, qvec: List[float], top_k: int):
        arr = np.array([qvec]).astype("float32")
        D, I = self.index.search(arr, top_k)
        return D[0].tolist(), I[0].tolist()
