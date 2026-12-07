from __future__ import annotations
import requests
import xml.etree.ElementTree as ET
import json 
import logging
import time
from pathlib import Path
from typing import List, Dict, Any, Optional
from requests.adapters import HTTPAdapter, Retry
import argparse
import re
import os
#from .base_scraper import BaseScraper

ARXIV_API_URL = "http://export.arxiv.org/api/query"
DEFAULT_SAVE_PATH = Path("data/raw/arxiv.json")
DEFAULT_PDF_DIR = Path("data/pdfs")

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger("arxiv_scraper")

def requests_session_with_retries(total_retries:int=5, backoff_factor:float=0.5) -> requests.Session:
    session = requests.Session()
    retries = Retry(total=total_retries, backoff_factor=backoff_factor,
                    status_forcelist=[429,500,502,503,504],
                    allowed_methods=["GET", "POST"])
    adapter = HTTPAdapter(max_retries=retries)
    session.mount("http://", adapter)
    session.mount("https://", adapter)
    return session

def clean_text(s: Optional[str]) -> str:
    if not s:
        return ""
    return re.sub(r'\s+', ' ', s).strip()

def arxiv_id_from_url(url: str) -> str:
    match = re.search(r'arxiv\.org\/abs\/([^\s\/]+)', url)
    if match:
        return match.group(1)
    else:
        raise ValueError(f"Invalid arXiv URL: {url}")

ARXIV_NS = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}

def parse_arxiv_entry(entry: ET.Element) -> Dict[str, Any]:
    title = clean_text(entry.find("atom:title", ARXIV_NS).text if entry.find("atom:title", ARXIV_NS) is not None else "")
    summary = clean_text(entry.find("atom:summary", ARXIV_NS).text if entry.find("atom:summary", ARXIV_NS) is not None else "")
    published = entry.find("atom:published", ARXIV_NS).text if entry.find("atom:published", ARXIV_NS) is not None else ""
    updated = entry.find("atom:updated", ARXIV_NS).text if entry.find("atom:updated", ARXIV_NS) is not None else ""

    # Authors
    authors = []
    for a in entry.findall("atom:atuhor", ARXIV_NS):
        name_el = a.find("atom:name", ARXIV_NS)
        if name_el is not None:
            authors.append(clean_text(name_el.text))

    id_url_el = entry.find("atom:id", ARXIV_NS)
    id_url = id_url_el.text if id_url_el is not None else ""

    primary_category = None
    pc = entry.find("arxiv:primary_category", ARXIV_NS)

    if pc is not None:
        primary_category = pc.attrib.get("term", None)

    categories = [c.attrib.get("term", None) for c in entry.findall("atom:category", ARXIV_NS) if c.attrib.get("term")]

    arxiv_id = arxiv_id_from_url(id_url) if id_url else None
    pdf_url = f"https://arxiv.org/pdf/{arxiv_id}.pdf" if arxiv_id else None

    return {
        "title": title,
        "authors": authors,
        "summary": summary,
        "published_date": published,
        "updated_date": updated,
        "url": id_url,
        "arxiv_id": arxiv_id,
        "pdf_url": pdf_url,
        "primary_category": primary_category,
        "categories": categories,
        "source": "arxiv"
    }

def scrape_arxiv(category: str = "cs.AI",
                 query: Optional[str] = None,
                 max_results: int = 100,
                 batch_size: int =100,
                 start: int = 0,
                 save_path: Path = DEFAULT_SAVE_PATH,
                 fetch_pdfs: bool = False,
                 pdf_dir: Path = DEFAULT_PDF_DIR,
                 sleep_seconds: float = 3.0) -> List[Dict[str, Any]]:

    session = requests_session_with_retries()
    total_fetched = 0
    papers: List[Dict[str, Any]] = []
    save_path = Path(save_path)
    pdf_dir = Path(pdf_dir)

    existing = {}
    if save_path.exists():
        try:
            with open(save_path, "r", encoding="utf-8") as f:
                existing_list = json.load(f)
            existing = {item.get("url"): item for item in existing_list if item.get("url")}
            logger.info("Loaded %d existing records from %s", len(existing), save_path)
        except Exception as e:
            logger.warning("Could not read existing file %s, starting fresh", save_path)


    current = start
    while total_fetched < max_results:
        to_fetch = min(batch_size, max_results - total_fetched)
        
        if query:
            search_query = f"all:{query}"
        else:
            search_query = f"cat:{category}" if not category.lower().startswith("cat:") else category

        params = {
            "search_query": search_query,
            #"search_query": f"cat:{category}" if not category.lower().startswith("cat:") else category,
            "start": current,
            "max_results": to_fetch,
            "sortBy": "submittedDate",
            "sortOrder": "descending"
        }
        logger.info("Fetching arXiv entries %d to %d", current, current + to_fetch - 1)
        resp = session.get(ARXIV_API_URL, params=params, timeout=30)
        if resp.status_code != 200:
            logger.error("Failed to fetch data from arXiv API: %s", resp.text)
            break

        try:
            root = ET.fromstring(resp.text)
        except ET.ParseError as e:
            logger.error("Failed to parse XML response: %s", e)
            break

        entries = root.findall("atom:entry", ARXIV_NS)
        if not entries:
            logger.info("No more entries found, stopping.")
            break

        for entry in entries:
            parsed = parse_arxiv_entry(entry)
            url = parsed.get("url")
            if url in existing:
                logger.info("Skipping already existing paper: %s", url)
                continue
            papers.append(parsed)
            existing[url] = parsed
            total_fetched += 1
            if total_fetched >= max_results:
                break

            if fetch_pdfs and parsed.get("pdf_url"):
                try:
                    pdf_dir.mkdir(parents=True, exist_ok=True)
                    pdf_path = pdf_dir / f"{parsed['arxiv_id'].replace('/','_')}.pdf"
                    if not pdf_path.exists():
                        logger.info("Downloading PDF for %s", parsed['arxiv_id'])
                        pdf_resp = session.get(parsed['pdf_url'], timeout=60)
                        if pdf_resp.status_code == 200 and pdf_resp.content:
                            pdf_path.write_bytes(pdf_resp.content)
                            parsed["pdf_path"] = str(pdf_path.resolve())
                        else:
                            logger.warning("Failed to download PDF %s: %s", parsed['pdf_url'], pdf_resp.status_code)
                    else:
                        parsed["pdf_path"] = str(pdf_path.resolve())

                except Exception as e:
                    logger.exception("PDF download failed for %s", parsed.get("arxiv_id"))
                    

        current += to_fetch
        if total_fetched < max_results:
            logger.info("Sleeping for %.1f seconds to respect rate limits", sleep_seconds)
            time.sleep(sleep_seconds)

    merged = list(existing.values())    

    def sort_key(it):
        return it.get("published_date") or it.get("upodated_date") or ""
    merged.sort(key=sort_key, reverse=True)

    save_path.parent.mkdir(parents=True, exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(merged, f, indent=2, ensure_ascii=False)

    logger.info("Saved %d total records to %s", len(merged), save_path)
    return papers

def main():
    parser =argparse.ArgumentParser(description="arXiv scraper - fetch metadata and optinal PDFs")
    parser.add_argument("--category", type=str, default="cs.AI", help="arXiv category or full query (default: cs.AI)")
    parser.add_argument("--query", type=str, default=None, help="Keyword search query instead of category")
    parser.add_argument("--max-results", type=int, default=50, help="Total number of papers to fetch")
    parser.add_argument("--batch-size", type=int, default=100, help="Number of papers to fetch per API call")
    parser.add_argument("--start", type=int, default=0, help="Starting index for fetching papers")  
    parser.add_argument("--save-path", type=str, default=str(DEFAULT_SAVE_PATH), help="Path to save the JSON metadata")
    parser.add_argument("--fetch-pdfs", action="store_true", help="Whether to download PDFs")
    parser.add_argument("--pdf-dir", type=str, default=str(DEFAULT_PDF_DIR), help="Directory to save PDFs")
    parser.add_argument("--sleep-seconds", type=float, default=3.0, help="Seconds to sleep between API calls")      
    args = parser.parse_args()

    scraped = scrape_arxiv(
        category=args.category,
        query=args.query,
        max_results=args.max_results,
        batch_size=args.batch_size,
        start=args.start,
        save_path=Path(args.save_path),
        fetch_pdfs=args.fetch_pdfs,
        pdf_dir=Path(args.pdf_dir),
        sleep_seconds=args.sleep_seconds
    )   
    logger.info("Scraping completed. Total papers fetched: %d", len(scraped))

if __name__ == "__main__":
    main()  


# python src/scraper/arxiv.py --category cs.AI --max-results 10 --batch-size 10 --save-path data/raw/arxiv_test.json

