from __future__ import annotations

import os
import pickle
from pathlib import Path
from typing import List, Dict, Any, Tuple

import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
from langchain_text_splitters import RecursiveCharacterTextSplitter


def _log(msg: str):
    print(f"[VectorStore] {msg}")


def _split_records_into_chunks(
    processed_records: List[Dict[str, Any]],
    chunk_size: int = 900,
    chunk_overlap: int = 150,
) -> List[Dict[str, Any]]:
    """
    Turns processed_records (one per paper with full cleaned text) into chunk records.

    Each output chunk dict contains:
      - paper_id
      - title
      - chunk_id
      - content
      - source (pdf_path)
      - source_url
    """
    _log("STEP A: Splitting processed records into chunks")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
    )

    chunks: List[Dict[str, Any]] = []
    for rec in processed_records:
        text = (rec.get("text") or "").strip()
        if len(text) < 200:
            continue

        paper_id = rec.get("paper_id") or "unknown"
        title = rec.get("title") or ""
        source = rec.get("pdf_path") or ""
        source_url = rec.get("source_url") or ""

        splits = splitter.split_text(text)
        for i, chunk in enumerate(splits):
            chunks.append(
                {
                    "paper_id": paper_id,
                    "title": title,
                    "chunk_id": i,
                    "content": chunk,
                    "source": source,
                    "source_url": source_url,
                }
            )

    if not chunks:
        raise ValueError("No chunks created. Check processed_records text content.")

    _log(f"✓ Created chunks={len(chunks)}")
    return chunks


def _embed_chunks(
    chunks: List[Dict[str, Any]],
    embed_model_name: str,
) -> np.ndarray:
    _log(f"STEP B: Creating embeddings using {embed_model_name}")

    model = SentenceTransformer(embed_model_name)
    texts = [c["content"] for c in chunks]

    embs = model.encode(texts, convert_to_numpy=True, show_progress_bar=True)

    if embs.dtype != np.float32:
        embs = embs.astype(np.float32)

    _log(f"✓ Embeddings shape={embs.shape}, dtype={embs.dtype}")
    return embs


def build_faiss_index(
    processed_records: List[Dict[str, Any]],
    index_dir: Path,
    embed_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
    chunk_size: int = 900,
    chunk_overlap: int = 150,
) -> Tuple[str, str, int]:
    """
    Pipeline-friendly function.

    Inputs:
      - processed_records: list of dicts (paper_id, title, source_url, pdf_path, text)
      - index_dir: where to store index.faiss and metadata.pkl

    Outputs:
      - index_path, metadata_path, vector_count
    """
    _log("STEP 4: Building FAISS vector store (pipeline-friendly)")

    index_dir = Path(index_dir)
    index_dir.mkdir(parents=True, exist_ok=True)

    chunks = _split_records_into_chunks(
        processed_records,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )

    embeddings = _embed_chunks(chunks, embed_model_name)

    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)

    if index.ntotal != len(chunks):
        raise ValueError("FAISS ntotal does not match metadata length.")

    index_path = index_dir / "index.faiss"
    meta_path = index_dir / "metadata.pkl"

    faiss.write_index(index, str(index_path))
    with open(meta_path, "wb") as f:
        pickle.dump(chunks, f)

    _log(f"✓ Saved FAISS index → {index_path}")
    _log(f"✓ Saved metadata → {meta_path}")
    _log(f"✓ Total vectors={index.ntotal}")

    return str(index_path), str(meta_path), int(index.ntotal)
