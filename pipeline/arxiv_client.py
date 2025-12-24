from __future__ import annotations

import time
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

import requests
import xml.etree.ElementTree as ET


ARXIV_API_URL = "http://export.arxiv.org/api/query"
ARXIV_NS = {"atom": "http://www.w3.org/2005/Atom"}



@dataclass
class ArxivPaper:
    arxiv_id: str
    title: str
    abs_url: str
    pdf_url: str
    pdf_path: Optional[str] = None


# --------------------------------------------------
# Helpers
# --------------------------------------------------

def _clean_text(s: str) -> str:
    s = (s or "").replace("\n", " ")
    return re.sub(r"\s+", " ", s).strip()


def _keywords_from_topic(topic: str) -> List[str]:
    topic = topic.lower()
    topic = re.sub(r"[^a-z0-9\s\-]", " ", topic)
    tokens = [t for t in topic.split() if len(t) >= 3]

    stopwords = {
        "the", "and", "for", "with", "from", "into",
        "using", "based", "via", "towards", "learning"
    }
    tokens = [t for t in tokens if t not in stopwords]

    return tokens[:6]


def _fetch(query: str, max_results: int) -> List[ArxivPaper]:
    print(f"[arXiv] Query → {query}")

    params = {
        "search_query": query,
        "start": 0,
        "max_results": max_results,
        "sortBy": "submittedDate",
        "sortOrder": "descending",
    }

    r = requests.get(ARXIV_API_URL, params=params, timeout=30)
    r.raise_for_status()

    root = ET.fromstring(r.text)
    entries = root.findall("atom:entry", ARXIV_NS)

    papers = []
    for e in entries:
        abs_url = (e.find("atom:id", ARXIV_NS).text or "").strip()
        title = _clean_text(e.find("atom:title", ARXIV_NS).text or "")
        arxiv_id = abs_url.split("/")[-1] if abs_url else ""
        pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf" if arxiv_id else ""

        if arxiv_id and title and abs_url:
            papers.append(
                ArxivPaper(
                    arxiv_id=arxiv_id,
                    title=title,
                    abs_url=abs_url,
                    pdf_url=pdf_url,
                )
            )

    print(f"[arXiv] → {len(papers)} results")
    return papers


# --------------------------------------------------
# Main search function
# --------------------------------------------------

def search_arxiv(topic: str, max_results: int = 5) -> List[ArxivPaper]:
    print(f"\n[arXiv] SEARCH START for topic: '{topic}'")
    topic = _clean_text(topic)

    collected: dict[str, ArxivPaper] = {}

    # ---------- Stage 1: Exact phrase ----------
    print("[arXiv] Stage 1: Exact phrase search")
    phrase_query = f'all:"{topic}"'
    for p in _fetch(phrase_query, max_results):
        collected[p.arxiv_id] = p

    if len(collected) >= max_results:
        return list(collected.values())[:max_results]

    # ---------- Stage 2: Keyword AND ----------
    print("[arXiv] Stage 2: Keyword AND search")
    tokens = _keywords_from_topic(topic)
    if tokens:
        kw_query = " AND ".join(f"all:{t}" for t in tokens)
        for p in _fetch(kw_query, max_results * 2):
            collected.setdefault(p.arxiv_id, p)
            if len(collected) >= max_results:
                break

    if len(collected) >= max_results:
        return list(collected.values())[:max_results]

    # ---------- Stage 3: Broader fallback ----------
    print("[arXiv] Stage 3: Broad fallback search")
    if len(tokens) >= 2:
        broad_query = " AND ".join(f"all:{t}" for t in tokens[:2])
        for p in _fetch(broad_query, max_results * 3):
            collected.setdefault(p.arxiv_id, p)
            if len(collected) >= max_results:
                break

    print(f"[arXiv] Final paper count: {len(collected)}")
    return list(collected.values())[:max_results]


# --------------------------------------------------
# PDF download
# --------------------------------------------------

def download_pdfs(
    papers: List[ArxivPaper],
    pdf_dir: Path,
    sleep_seconds: float = 0.8,
) -> List[ArxivPaper]:
    print("\n[PDF] Downloading PDFs")
    pdf_dir.mkdir(parents=True, exist_ok=True)

    session = requests.Session()

    for p in papers:
        path = pdf_dir / f"{p.arxiv_id.replace('/', '_')}.pdf"

        if path.exists() and path.stat().st_size > 0:
            print(f"[PDF] ✓ Exists → {path.name}")
            p.pdf_path = str(path.resolve())
            continue

        print(f"[PDF] Downloading → {p.arxiv_id}")
        r = session.get(p.pdf_url, timeout=60)

        if r.status_code == 200 and r.content:
            path.write_bytes(r.content)
            p.pdf_path = str(path.resolve())
            print(f"[PDF] ✓ Saved → {path.name}")
        else:
            print(f"[PDF] ✗ Failed → {p.arxiv_id}")
            p.pdf_path = None

        time.sleep(sleep_seconds)

    return papers