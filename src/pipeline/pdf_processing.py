from __future__ import annotations

import re
from pathlib import Path
from typing import List, Dict, Union, Any

import fitz  # PyMuPDF


def _log(msg: str):
    print(f"[PDF] {msg}")


# ---------------------------------------------------------
# Step 1: Load PDF and extract raw text
# ---------------------------------------------------------
def extract_text_from_pdf(pdf_path: Union[str, Path]) -> str:
    _log("STEP 1: Extracting raw text")

    # Guard: prevent passing list/dict by mistake
    if isinstance(pdf_path, (list, dict)):
        raise TypeError(
            f"extract_text_from_pdf() expects a file path (str/Path). "
            f"You passed {type(pdf_path)}. This usually means you called process_pdf() "
            f"with a list of papers instead of a single PDF path."
        )

    pdf_path = Path(pdf_path)

    _log(f"Opening PDF: {pdf_path} (exists={pdf_path.exists()})")
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF file not found: {pdf_path}")

    # PyMuPDF likes string paths
    doc = fitz.open(str(pdf_path))

    all_text: List[str] = []
    for page_idx, page in enumerate(doc, start=1):
        page_text = page.get_text("text") or ""
        if page_text.strip():
            all_text.append(page_text)
            _log(f"✓ Extracted page {page_idx} chars={len(page_text)}")
        else:
            _log(f"⚠ No text found on page {page_idx}")

    doc.close()

    full_text = "\n".join(all_text)
    _log(f"✓ Total extracted characters: {len(full_text)}")
    return full_text


# ---------------------------------------------------------
# Step 2: Clean low-level PDF noise
# ---------------------------------------------------------
def clean_pdf_text(text: str) -> str:
    _log("STEP 2: Cleaning extracted text")

    if not text:
        return ""

    text = text.replace("\x00", " ")

    # Normalize whitespace (NOTE: this collapses newlines too; fine for now)
    text = re.sub(r"\s+", " ", text)

    # Remove page numbers (heuristic)
    text = re.sub(r"\n?\s*\d+\s*\n", "\n", text)

    cleaned = text.strip()
    _log(f"✓ Cleaned characters: {len(cleaned)}")
    return cleaned


# ---------------------------------------------------------
# Step 3: Split into logical sections
# ---------------------------------------------------------
SECTION_PATTERN = re.compile(
    r"(abstract|references|conclusion|"
    r"\n\d+\s+[A-Z][A-Za-z\s\-]{3,}|"
    r"\n\d+\.\d+\s+[A-Z][A-Za-z\s\-]{3,})",
    re.IGNORECASE
)


def split_into_sections(text: str) -> List[Dict[str, str]]:
    _log("STEP 3: Splitting document into sections")

    matches = list(SECTION_PATTERN.finditer(text))

    if not matches:
        _log("⚠ No section headers detected, returning full text")
        return [{"section": "full_text", "content": text}]

    sections: List[Dict[str, str]] = []
    for i, match in enumerate(matches):
        start = match.start()
        end = matches[i + 1].start() if i + 1 < len(matches) else len(text)

        section_title = (match.group(0) or "").strip()
        section_text = text[start:end].strip()

        _log(f"✓ Detected section: {section_title}")

        sections.append(
            {
                "section": section_title.lower(),
                "content": section_text,
            }
        )

    _log(f"✓ Total sections: {len(sections)}")
    return sections


# ---------------------------------------------------------
# Step 4: Remove references section
# ---------------------------------------------------------
def remove_references(sections: List[Dict[str, str]]) -> List[Dict[str, str]]:
    _log("STEP 4: Removing references section")

    filtered: List[Dict[str, str]] = []
    dropped = 0

    for sec in sections:
        if "reference" in (sec.get("section") or ""):
            dropped += 1
            _log("✗ Dropping references section")
            continue
        filtered.append(sec)

    _log(f"✓ Remaining sections: {len(filtered)} (dropped={dropped})")
    return filtered


# ---------------------------------------------------------
# Step 5: Chunk sections for embeddings
# ---------------------------------------------------------
def chunk_sections(
    sections: List[Dict[str, str]],
    max_words: int = 250,
    overlap: int = 40,
) -> List[Dict[str, Any]]:
    _log("STEP 5: Chunking sections")

    chunks: List[Dict[str, Any]] = []

    for sec in sections:
        content = sec.get("content", "") or ""
        words = content.split()

        if len(words) < 30:
            continue

        start = 0
        chunk_id = 0

        while start < len(words):
            end = min(len(words), start + max_words)
            chunk_words = words[start:end]

            chunk_text = f"{sec['section'].upper()}\n" + " ".join(chunk_words)

            chunks.append(
                {
                    "section": sec["section"],
                    "chunk_id": chunk_id,
                    "content": chunk_text,
                }
            )

            if end == len(words):
                break
            start = max(0, end - overlap)
            chunk_id += 1

        _log(f"✓ Section '{sec['section']}' → {chunk_id + 1} chunks")

    _log(f"✓ Total chunks created: {len(chunks)}")
    return chunks


# ---------------------------------------------------------
# High-level pipeline function (ONE PDF)
# ---------------------------------------------------------
def process_pdf(pdf_path: Union[str, Path]) -> List[Dict[str, Any]]:
    """
    Processes ONE PDF file path into section-aware chunks.

    If you pass a list here, it will raise a clear error instead of crashing in fitz.open().
    """
    if isinstance(pdf_path, list):
        raise TypeError(
            "process_pdf() expects a single PDF path (str/Path). "
            "You passed a list. Your topic_pipeline.py should call build_processed_records(papers_list) "
            "instead of process_pdf(papers_list)."
        )

    _log("===== Processing ONE PDF =====")
    raw_text = extract_text_from_pdf(pdf_path)
    cleaned_text = clean_pdf_text(raw_text)
    sections = split_into_sections(cleaned_text)
    sections = remove_references(sections)
    chunks = chunk_sections(sections)

    _log("✓ Finished processing PDF")
    return chunks

def build_processed_records(papers: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Batch processor for multiple PDFs.

    Input papers list must contain:
      - pdf_path
      - arxiv_id OR paper_id
      - title
      - abs_url / source_url

    Output records are what vectorstore expects.
    """
    print("\n[PDF] STEP 6: Building processed records (batch)")

    processed = []
    skipped = 0

    for i, paper in enumerate(papers, start=1):
        pdf_path = paper.get("pdf_path")

        if not pdf_path:
            print(f"[PDF] ⚠ Paper {i} has no pdf_path, skipping")
            skipped += 1
            continue

        try:
            print(f"[PDF] Processing paper {i}: {pdf_path}")

            # IMPORTANT: call process_pdf with ONE PATH
            chunks = process_pdf(Path(pdf_path))

            # Merge chunks back into single text for vectorstore
            full_text = "\n\n".join(chunk["content"] for chunk in chunks)

            if len(full_text.strip()) < 300:
                print(f"[PDF] ⚠ Extracted text too short, skipping")
                skipped += 1
                continue

            processed.append(
                {
                    "paper_id": paper.get("arxiv_id") or paper.get("paper_id"),
                    "title": paper.get("title", ""),
                    "source_url": paper.get("abs_url") or paper.get("source_url", ""),
                    "pdf_path": str(pdf_path),
                    "text": full_text,
                }
            )

            print(f"[PDF] ✓ Finished paper {i}")

        except Exception as e:
            print(f"[PDF] ✗ Failed to process paper {i}: {e}")
            skipped += 1

    print(f"[PDF] ✓ Batch processing complete. kept={len(processed)}, skipped={skipped}")
    return processed
