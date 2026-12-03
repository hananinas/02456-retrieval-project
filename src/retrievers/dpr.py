import contextlib

import numpy as np
import torch
import torch.nn.functional as F

from src.retrievers.base_retriever import Retriever
from src.retrievers.vector_index import VectorIndex
from src.training.build import load_towers


def encode_texts(encoder, tokenizer, texts, max_len, batch_size, device):
    """Embed texts in batches of similar length (less padding), in input order.

    On CUDA the forward runs under bf16 autocast; vectors are returned as float32.
    """
    input_ids = tokenizer(texts, truncation=True, max_length=max_len)["input_ids"]
    order = sorted(range(len(texts)), key=lambda i: len(input_ids[i]))
    autocast = (torch.autocast(device_type="cuda", dtype=torch.bfloat16) if str(device).startswith("cuda")
                else contextlib.nullcontext())
    embeddings = [None] * len(texts)
    with torch.no_grad(), autocast:
        for start in range(0, len(order), batch_size):
            rows = order[start:start + batch_size]
            batch = tokenizer.pad({"input_ids": [input_ids[i] for i in rows]}, padding="longest", return_tensors="pt")
            output = encoder(batch["input_ids"].to(device), batch["attention_mask"].to(device))
            for row, vector in zip(rows, F.normalize(output.float(), dim=-1)):
                embeddings[row] = vector
    return torch.stack(embeddings)


class DPR(Retriever):
    def __init__(self, documents, query_encoder, document_encoder, tokenizer,
                 query_max_len=64, passage_max_len=256, batch_size=128, device="cpu", index_type="flat"):
        super().__init__(documents)
        self.query_encoder = query_encoder.to(device).eval()
        self.document_encoder = document_encoder.to(device).eval()
        self.tokenizer = tokenizer
        self.query_max_len = query_max_len
        self.batch_size = batch_size
        self.device = device

        texts = [document.GetText() for document in self.index.GetDocuments()]
        self.document_embeddings = encode_texts(self.document_encoder, tokenizer, texts,
                                                passage_max_len, batch_size, device)
        # `self.index` is the base Retriever's document store; the FAISS index lives beside it.
        self.vector_index = VectorIndex(self.document_embeddings.shape[1], index_type=index_type)
        self.vector_index.add(self.document_embeddings.cpu().numpy().astype("float32"))

    @classmethod
    def from_checkpoint(cls, documents, checkpoint_dir, batch_size=128, device="cpu", index_type="flat"):
        query_encoder, document_encoder, meta, tokenizer = load_towers(checkpoint_dir, device)
        return cls(documents, query_encoder, document_encoder, tokenizer,
                   meta["query_max_len"], meta["passage_max_len"], batch_size, device, index_type)

    def CalculateScores(self, queries: list[str]):
        query_embeddings = encode_texts(self.query_encoder, self.tokenizer, queries,
                                        self.query_max_len, self.batch_size, self.device)
        n_docs = self.vector_index.ntotal
        scores, indices = self.vector_index.search(query_embeddings.cpu().numpy().astype("float32"), k=n_docs)
        # Scatter the ranked hits back into document order; documents the index did not return score 0.
        full_scores = np.zeros((len(queries), n_docs), dtype=np.float32)
        found = indices >= 0
        full_scores[np.nonzero(found)[0], indices[found]] = scores[found]
        return full_scores
