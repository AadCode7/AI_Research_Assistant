import os
import argparse
import pickle
from typing import List, Dict, Any
import numpy as np

from sentence_transformers import SentenceTransformer
import faiss

from src.observability.observability import tracer, track_latency, retrieval_latency

DEFAULT_INDEX_DIR = "data/vectorstore/faiss_index"
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class Retriever:
    def __init__(self, index_dir: str = DEFAULT_INDEX_DIR, model_name: str = DEFAULT_MODEL):

        self.index_dir = index_dir
        self.index_path = os.path.join(index_dir, "index.faiss")
        self.metadata_path = os.path.join(index_dir, "metadata.pkl")
        self.model_name = model_name

        if not os.path.exists(self.index_path):
            raise FileNotFoundError(
                f"FAISS index not found at {self.index_path}. Build vectorstore first."
            )
        if not os.path.exists(self.metadata_path):
            raise FileNotFoundError(
                f"Metadata file not found at {self.metadata_path}. Build vectorstore first."
            )

        # Load FAISS
        self.index = faiss.read_index(self.index_path)

        # Load metadata
        with open(self.metadata_path, "rb") as f:
            self.metadata = pickle.load(f)

        if len(self.metadata) == 0:
            raise ValueError("Metadata is empty. Vectorstore corrupted.")

        # Load embedding model
        self.model = SentenceTransformer(self.model_name)

        self._validate_index_and_metadata()

    def _validate_index_and_metadata(self):
        if self.index.ntotal != len(self.metadata):
            raise ValueError(
                "FAISS index size does not match metadata length."
            )
        print(f"[Retriever] Loaded index with {self.index.ntotal} vectors.")

    def _embed(self, texts: List[str]) -> np.ndarray:
        with tracer.start_as_current_span("embed_query"):
            embs = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)
            return embs.astype(np.float32) if embs.dtype != np.float32 else embs

    @track_latency(retrieval_latency)
    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        if not query.strip():
            raise ValueError("Query cannot be empty.")

        # Embed query
        query_emb = self._embed([query])

        # Vector search
        with tracer.start_as_current_span("faiss_search"):
            distances, indices = self.index.search(query_emb, top_k)
            distances = distances[0]
            indices = indices[0]

        results = []

        with tracer.start_as_current_span("metadata_lookup"):
            for dist, idx in zip(distances, indices):
                if idx < 0:
                    continue

                meta = self.metadata[int(idx)]
                score = 1.0 / (1.0 + float(dist))

                results.append(
                    {
                        "index": int(idx),
                        "distance": float(dist),
                        "score": float(score),
                        "paper_id": meta.get("paper_id"),
                        "chunk_id": meta.get("chunk_id"),
                        "content": meta.get("content"),
                        "source": meta.get("source"),
                    }
                )

        return results


def main():
    parser = argparse.ArgumentParser(description="Retrieve relevant document chunks.")
    parser.add_argument("--query", type=str, required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--index-dir", type=str, default=DEFAULT_INDEX_DIR)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--pretty", action="store_true")

    args = parser.parse_args()

    retriever = Retriever(index_dir=args.index_dir, model_name=args.model)
    results = retriever.search(args.query, top_k=args.top_k)

    if args.pretty:
        print(f"Top {len(results)} results:\n")
        for i, r in enumerate(results, 1):
            print(f"[{i}] score={r['score']:.4f}, dist={r['distance']:.4f}")
            print(f"paper_id: {r['paper_id']} chunk_id: {r['chunk_id']}")
            print(f"source: {r['source']}")
            #print(f"snippet: {r['content'][:500].replace('\n', ' ')}\n")
            #print(f"snippet: {r['content'][:500].replace('\\n', ' ')}\n")
            snippet = r['content'][:500].replace('\n', ' ')
            print(f"snippet: {snippet}\n")
    else:
        import json
        print(json.dumps(results, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
