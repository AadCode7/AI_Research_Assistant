from __future__ import annotations

import os
import argparse
import pickle
from typing import List, Dict, Any, Optional

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer

DEFAULT_INDEX_DIR = "data/vectorstore/faiss_index"
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def _print_step(msg: str):
    print(f"\n[Retriever] {msg}")


class Retriever:
    """
    Loads a FAISS index + aligned metadata.pkl and performs similarity search.

    Expected files inside index_dir:
      - index.faiss
      - metadata.pkl (list of dicts, same length as FAISS vectors)

    Each metadata item should contain keys like:
      - paper_id
      - title
      - chunk_id
      - content
      - source (pdf path)
      - source_url (arXiv abs link)
    """

    def __init__(self, index_dir: str = DEFAULT_INDEX_DIR, model_name: str = DEFAULT_MODEL):
        self.index_dir = index_dir
        self.index_path = os.path.join(index_dir, "index.faiss")
        self.metadata_path = os.path.join(index_dir, "metadata.pkl")
        self.model_name = model_name

        _print_step("STEP 1: Initializing Retriever")

        # Validate paths
        _print_step(f"Checking index path: {self.index_path}")
        if not os.path.exists(self.index_path):
            raise FileNotFoundError(f"FAISS index not found at {self.index_path}. Build vectorstore first.")

        _print_step(f"Checking metadata path: {self.metadata_path}")
        if not os.path.exists(self.metadata_path):
            raise FileNotFoundError(f"Metadata file not found at {self.metadata_path}. Build vectorstore first.")

        # Load FAISS
        _print_step("Loading FAISS index from disk")
        self.index = faiss.read_index(self.index_path)

        # Load metadata
        _print_step("Loading metadata.pkl from disk")
        with open(self.metadata_path, "rb") as f:
            self.metadata = pickle.load(f)

        if not isinstance(self.metadata, list) or len(self.metadata) == 0:
            raise ValueError("metadata.pkl is empty or invalid. Rebuild vectorstore.")

        # Load model
        _print_step(f"Loading embedding model: {self.model_name}")
        self.model = SentenceTransformer(self.model_name)

        # Validate alignment
        _print_step("Validating FAISS index and metadata alignment")
        if self.index.ntotal != len(self.metadata):
            raise ValueError(
                f"Mismatch: FAISS vectors={self.index.ntotal}, metadata entries={len(self.metadata)}"
            )

        print(f"[Retriever] ✓ Loaded index with {self.index.ntotal} vectors.")

    def _embed(self, texts: List[str]) -> np.ndarray:
        _print_step(f"STEP 2: Embedding {len(texts)} text(s)")
        embs = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=False)

        if embs.dtype != np.float32:
            embs = embs.astype(np.float32)

        print(f"[Retriever] ✓ Embedding shape: {embs.shape}, dtype: {embs.dtype}")
        return embs

    def search(self, query: str, top_k: int = 5) -> List[Dict[str, Any]]:
        _print_step("STEP 3: Running similarity search")

        if not query or not query.strip():
            raise ValueError("Query cannot be empty.")

        print(f"[Retriever] Query: {query.strip()}")
        print(f"[Retriever] top_k={top_k}")

        # Embed query
        query_vec = self._embed([query.strip()])

        # Search FAISS
        _print_step("STEP 4: Searching FAISS index (L2 distance)")
        distances, indices = self.index.search(query_vec, top_k)

        distances = distances[0]
        indices = indices[0]

        # Build results
        _print_step("STEP 5: Mapping FAISS results -> metadata")
        results: List[Dict[str, Any]] = []

        for rank, (dist, idx) in enumerate(zip(distances, indices), start=1):
            if int(idx) < 0:
                continue

            meta = self.metadata[int(idx)]
            score = 1.0 / (1.0 + float(dist))  # simple distance->score transform

            results.append(
                {
                    "rank": rank,
                    "index": int(idx),
                    "distance": float(dist),
                    "score": float(score),
                    "paper_id": meta.get("paper_id"),
                    "title": meta.get("title"),
                    "chunk_id": meta.get("chunk_id"),
                    "content": meta.get("content"),
                    "source": meta.get("source"),
                    "source_url": meta.get("source_url"),
                }
            )

        print(f"[Retriever] ✓ Retrieved {len(results)} results")

        if results:
            top = results[0]
            print(
                f"[Retriever] Top match: "
                f"paper_id={top.get('paper_id')} | "
                f"title={top.get('title')} | "
                f"score={top.get('score'):.4f}"
            )

        return results


def main():
    parser = argparse.ArgumentParser(description="Retrieve relevant chunks for a query.")
    parser.add_argument("--query", type=str, required=True)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--index-dir", type=str, default=DEFAULT_INDEX_DIR)
    parser.add_argument("--model", type=str, default=DEFAULT_MODEL)
    parser.add_argument("--pretty", action="store_true", help="Pretty-print results")

    args = parser.parse_args()

    r = Retriever(index_dir=args.index_dir, model_name=args.model)
    res = r.search(args.query, top_k=args.top_k)

    if args.pretty:
        print("\n[Retriever] Results:\n")
        for x in res:
            print(f"Rank {x['rank']} | score={x['score']:.4f} | dist={x['distance']:.4f}")
            print(f"Paper: {x.get('title')} (arXiv:{x.get('paper_id')})")
            print(f"Link: {x.get('source_url')}")
            snippet = (x.get("content") or "")[:500].replace("\n", " ")
            print(f"Snippet: {snippet}")
            print("-" * 80)
    else:
        import json
        print(json.dumps(res, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
