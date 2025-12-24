from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Any, List

from src.pipeline.arxiv_client import search_arxiv, download_pdfs
from src.pipeline.pdf_processing import process_pdf
from src.pipeline.pdf_processing import build_processed_records
from src.pipeline.vectorstore_faiss import build_faiss_index


def _print_step(msg: str):
    print(f"\n[TopicPipeline] {msg}")


def run_topic_pipeline(
    topic: str,
    n_papers: int,
    pdf_dir: Path,
    processed_dir: Path,
    index_dir: Path,
    embed_model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
) -> Dict[str, Any]:

    topic = (topic or "").strip()
    if not topic:
        raise ValueError("Topic cannot be empty.")

    processed_dir.mkdir(parents=True, exist_ok=True)
    pdf_dir.mkdir(parents=True, exist_ok=True)
    index_dir.mkdir(parents=True, exist_ok=True)

    _print_step(f"START: Running pipeline for topic → '{topic}' (n_papers={n_papers})")

    # --------------------------
    # STEP 1: Search arXiv
    # --------------------------
    _print_step("STEP 1: Searching arXiv")
    papers = search_arxiv(topic, max_results=n_papers)

    if not papers:
        raise RuntimeError("No papers returned from arXiv. Try a broader topic.")

    print(f"[TopicPipeline] ✓ Retrieved {len(papers)} papers from arXiv")

    # --------------------------
    # STEP 2: Download PDFs
    # --------------------------
    _print_step("STEP 2: Downloading PDFs (skips if already present)")
    papers = download_pdfs(papers, pdf_dir=pdf_dir)

    papers_dicts: List[Dict[str, Any]] = []
    downloaded_ok = 0
    downloaded_fail = 0

    for p in papers:
        papers_dicts.append(
            {
                "arxiv_id": p.arxiv_id,
                "title": p.title,
                "abs_url": p.abs_url,
                "pdf_url": p.pdf_url,
                "pdf_path": p.pdf_path,
            }
        )
        if p.pdf_path:
            downloaded_ok += 1
        else:
            downloaded_fail += 1

    print(f"[TopicPipeline] ✓ PDFs available: {downloaded_ok} | failed: {downloaded_fail}")

    if downloaded_ok == 0:
        raise RuntimeError("No PDFs could be downloaded. Check internet or arXiv availability.")

    # --------------------------
    # STEP 3: Extract + clean PDF text
    # --------------------------
    _print_step("STEP 3: Extracting + cleaning PDF text")
    
    processed_records = build_processed_records(papers_dicts)

    print(f"[TopicPipeline] ✓ Extracted text from {len(processed_records)} PDFs")

    if len(processed_records) == 0:
        raise RuntimeError("No usable text extracted from PDFs. Try another topic or extraction method.")

    # Save processed JSON
    processed_json_path = processed_dir / "all_papers_text.json"
    with open(processed_json_path, "w", encoding="utf-8") as f:
        json.dump(processed_records, f, indent=2, ensure_ascii=False)

    print(f"[TopicPipeline] ✓ Saved processed text JSON → {processed_json_path}")

    # --------------------------
    # STEP 4: Build FAISS index
    # --------------------------
    _print_step("STEP 4: Building FAISS vector store")
    index_path, meta_path, vector_count = build_faiss_index(
        processed_records=processed_records,
        index_dir=index_dir,
        embed_model_name=embed_model_name,
    )

    print(f"[TopicPipeline] ✓ Vector store built successfully")
    print(f"[TopicPipeline]   - vectors: {vector_count}")
    print(f"[TopicPipeline]   - index: {index_path}")
    print(f"[TopicPipeline]   - metadata: {meta_path}")

    papers_used = [
        {
            "arxiv_id": r["paper_id"],
            "title": r.get("title", ""),
            "source_url": r.get("source_url", ""),
            "pdf_path": r.get("pdf_path", ""),
        }
        for r in processed_records
    ]

    _print_step("COMPLETE: Topic pipeline finished successfully")

    return {
        "topic": topic,
        "papers_used": papers_used,
        "processed_json_path": str(processed_json_path),
        "index_dir": str(index_dir),
        "index_path": str(index_path),
        "metadata_path": str(meta_path),
        "vector_count": vector_count,
    }