import argparse
import json
import logging
import os
import time
from datetime import datetime
import feedparser

# -----------------------------------
# Logging setup
# -----------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - arxiv_scraper - %(levelname)s - %(message)s"
)

# -----------------------------------
# Core function
# -----------------------------------
def fetch_arxiv_papers(query, category=None, max_results=50, save_dir="data/raw"):
    base_url = "http://export.arxiv.org/api/query?"
    os.makedirs(save_dir, exist_ok=True)

    # Build search query
    if category:
        search_query = f"cat:{category}+AND+all:{query.replace(' ', '+')}"
    else:
        search_query = f"all:{query.replace(' ', '+')}"

    logging.info(f"Searching arXiv for: {query} (category={category or 'all'})")

    start = 0
    batch_size = 100
    all_entries = []

    while len(all_entries) < max_results:
        query_url = (
            f"{base_url}search_query={search_query}"
            f"&start={start}&max_results={min(batch_size, max_results - len(all_entries))}"
            f"&sortBy=submittedDate&sortOrder=descending"
        )

        logging.info(f"Fetching entries {start} to {start + batch_size - 1}")
        feed = feedparser.parse(query_url)

        if not feed.entries:
            logging.info("No more entries found, stopping.")
            break

        for entry in feed.entries:
            paper = {
                "id": entry.get("id"),
                "title": entry.get("title", "").strip().replace("\n", " "),
                "summary": entry.get("summary", "").strip().replace("\n", " "),
                "authors": [a.name for a in entry.get("authors", [])],
                "published": entry.get("published"),
                "updated": entry.get("updated"),
                "link": entry.get("link"),
                "categories": entry.get("tags", [])
            }
            all_entries.append(paper)

        start += batch_size
        time.sleep(2)  # be polite to arXiv servers

        if len(feed.entries) < batch_size:
            break

    total_fetched = len(all_entries)
    logging.info(f"Fetched {total_fetched} papers for query '{query}'")

    # Save results
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    safe_query = "_".join(query.lower().split())
    save_path = os.path.join(save_dir, f"arxiv_{safe_query}_{timestamp}.json")

    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(all_entries, f, indent=2, ensure_ascii=False)

    logging.info(f"Saved {total_fetched} records to {save_path}")
    return save_path


# -----------------------------------
# CLI Entry point
# -----------------------------------
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fetch research papers from arXiv based on a search query.")
    parser.add_argument("--query", type=str, required=True, help="Search topic, e.g. 'computer vision diffusion models'")
    parser.add_argument("--category", type=str, default=None, help="Optional arXiv category, e.g. 'cs.CV' or 'cs.AI'")
    parser.add_argument("--max-results", type=int, default=50, help="Maximum number of papers to fetch")
    parser.add_argument("--save-dir", type=str, default="data/raw", help="Directory to save JSON results")

    args = parser.parse_args()

    fetch_arxiv_papers(
        query=args.query,
        category=args.category,
        max_results=args.max_results,
        save_dir=args.save_dir
    )
