import os
import pickle
import numpy as np
from abc import ABC, abstractmethod
from src.data_utils.dataset import DocumentDataset

class Retriever(ABC):
    def __init__(self, documents: list[dict] = None, index_path: str = None) -> None:
        if not index_path is None:
            self.index = self.__LoadIndex(index_path)
        else:
            self.index = self.__BuildIndex(documents)

    def __BuildIndex(self, documents: list[dict]):
        """Build the index from the documents."""
        index = DocumentDataset(documents)
        return index

    def __LoadIndex(self, index_path: str):
        """Load the index from a pickle file."""
        file = open(index_path, 'rb')
        index = pickle.load(file)
        file.close()
        return index

    def SaveIndex(self, index_path: str):
        """Save the index to a pickle file."""
        if not os.path.exists(os.path.dirname(index_path)):
            os.makedirs(os.path.dirname(index_path))
        file = open(index_path, 'wb')
        pickle.dump(self.index, file)
        file.close()

    @abstractmethod
    def CalculateScores(self, query: str):
        raise NotImplementedError("Must overwrite")

    def Lookup(self, queries: list[str], k: int) -> list:
        """Return the top-k documents for each query."""
        documents = self.index.GetDocuments()
        k = min(k, len(documents))
        results = []
        for start in range(0, len(queries), 1000):
            scores = np.asarray(self.CalculateScores(queries[start:start + 1000]))
            top = np.argpartition(-scores, k - 1, axis=1)[:, :k]
            order = np.argsort(-np.take_along_axis(scores, top, axis=1), axis=1)
            top = np.take_along_axis(top, order, axis=1)
            results.extend([documents[i] for i in row] for row in top)
        return results
