"""FAISS vector database over L2-normalized dense embeddings (inner product == cosine)."""
import json

import faiss
import numpy as np

HNSW_NEIGHBORS = 32
HNSW_EF_SEARCH = 64


class VectorIndex:
    def __init__(self, dim: int, index_type: str = "flat"):
        """
        Embedding dimension.
        "flat" (exact, IndexFlatIP) or "hnsw" (approximate, IndexHNSWFlat).
        """
        if index_type == "flat":
            index = faiss.IndexFlatIP(dim)
        elif index_type == "hnsw":
            index = faiss.IndexHNSWFlat(dim, HNSW_NEIGHBORS, faiss.METRIC_INNER_PRODUCT)
            index.hnsw.efSearch = HNSW_EF_SEARCH
        else:
            raise ValueError(f"Unsupported index_type: {index_type!r} (expected 'flat' or 'hnsw')")
        self.dim = dim
        self.index_type = index_type
        self.index = index

    @property
    def ntotal(self) -> int:
        return self.index.ntotal

    def add(self, embeddings: np.ndarray) -> None:
        """float32 array of shape (n, dim), already L2-normalized."""
        self.index.add(np.ascontiguousarray(embeddings, dtype=np.float32))

    def search(self, query_embeddings: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        """Return (scores, indices), each of shape (n_queries, k), best first.

        Slots without a hit (k larger than the index, or HNSW reaching fewer vectors)
        hold score -inf and index -1.
        """
        queries = np.ascontiguousarray(query_embeddings, dtype=np.float32)
        scores = np.full((len(queries), k), -np.inf, dtype=np.float32)
        indices = np.full((len(queries), k), -1, dtype=np.int64)
        k_search = min(k, self.ntotal)
        if k_search > 0:
            found_scores, found_indices = self.index.search(queries, k_search)
            scores[:, :k_search] = np.where(found_indices >= 0, found_scores, -np.inf)
            indices[:, :k_search] = found_indices
        return scores, indices

    def save(self, path: str) -> None:
        """Write the FAISS index to `path` and its settings to `path + '.json'`."""
        faiss.write_index(self.index, path)
        with open(path + ".json", "w") as file:
            json.dump({"dim": self.dim, "index_type": self.index_type}, file)

    @classmethod
    def load(cls, path: str) -> "VectorIndex":
        with open(path + ".json") as file:
            meta = json.load(file)
        vector_index = cls(meta["dim"], meta["index_type"])
        vector_index.index = faiss.read_index(path)
        return vector_index
