"""FAISS-backed implementation of IIndexStore."""

import json
from pathlib import Path
from typing import Any

import faiss
import numpy as np

from ..interfaces import IIndexStore

INDEX_FILE = "index.faiss"
METADATA_FILE = "metadata.json"


class FaissIndexStore(IIndexStore):
    """Local FAISS flat-L2 vector store.

    FAISS computes squared distances. Between vectors of length 1, half of that is
    1 - cosine, so the results are the same as those of the linear store.
    """

    name = "faiss"
    metric = "cosine"

    def save(
        self,
        vectors: list[list[float]],
        metadata: list[dict[str, Any]],
        store_path: str,
    ) -> None:
        path = Path(store_path)
        path.mkdir(parents=True, exist_ok=True)
        matrix = np.array(vectors, dtype=np.float32)
        dimension = matrix.shape[1]
        index = faiss.IndexFlatL2(dimension)
        index.add(matrix)
        faiss.write_index(index, str(path / INDEX_FILE))
        with open(path / METADATA_FILE, "w", encoding="utf-8") as f:
            json.dump(metadata, f, ensure_ascii=False, indent=2)

    def load(self, store_path: str) -> tuple[Any, list[dict[str, Any]]]:
        path = Path(store_path)
        index = faiss.read_index(str(path / INDEX_FILE))
        with open(path / METADATA_FILE, encoding="utf-8") as f:
            metadata: list[dict[str, Any]] = json.load(f)
        return index, metadata

    def search(
        self, index: Any, query_vector: list[float], top_k: int
    ) -> list[tuple[float, int]]:
        query_matrix = np.array([query_vector], dtype=np.float32)
        k = min(top_k, index.ntotal)
        if k == 0:
            return []
        distances, indices = index.search(query_matrix, k)
        results: list[tuple[float, int]] = []
        for dist, idx in zip(distances[0], indices[0]):
            if idx != -1:
                results.append((float(dist) / 2, int(idx)))
        return results

    def exists(self, store_path: str) -> bool:
        path = Path(store_path)
        return (path / INDEX_FILE).exists() and (path / METADATA_FILE).exists()

    def reconstruct(self, index: Any, ids: list[int]) -> list[list[float]]:
        """Extract specific vectors from a FAISS index by ID."""
        return [index.reconstruct(int(i)).tolist() for i in ids]
