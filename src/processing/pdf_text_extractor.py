import os 
import fitz
import json
import re
import logging
from tqdm import tqdm

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

def extract_text_from_pdf(pdf_path):
    text = ""
    try:
        with fitz.open(pdf_path) as doc:
            for page in doc:
                text += page.get_text("text")
    except Exception as e:
        logging.warning(f"Error reading {pdf_path}: {e}")
    return text

def clean_text(text):
    text = re.sub(r'\n+', '\n', text)
    text = re.split(r'\bReferences\b', text, flags=re.IGNORECASE)[0]
    text = re.sub(r'[^\w\s.,;:()\-–—!?%]', '', text)
    text = re.sub(r'\s+', ' ', text)
    text = text.strip()
    return text

def process_all_pdfs(pdf_dir="data/pdfs", output_dir="data/processed"):
    os.makedirs(output_dir, exist_ok = True)
    all_papers = []

    pdf_files = [f for f in os.listdir(pdf_dir) if f.endswith(".pdf")]
    logging.info(f"Found {len(pdf_files)} PDFs in {pdf_dir}")

    for pdf_file in tqdm(pdf_files, desc = "Processing PDFs"):
        pdf_path = os.path.join(pdf_dir, pdf_file)
        paper_id = os.path.splitext(pdf_file)[0]  

        raw_text = extract_text_from_pdf(pdf_path)
        cleaned_text = clean_text(raw_text)

        if not cleaned_text.strip():
            logging.warning(f"No text extracted from {pdf_file}, skipping.")
            continue

        text_output_path = os.path.join(output_dir, f"{paper_id}.txt")
        with open(text_output_path, 'w', encoding='utf-8') as f:
            f.write(cleaned_text)   

        all_papers.append({
            "paper_id": paper_id,
            "text_path": text_output_path,
            "text": cleaned_text
        })

    combined_path = os.path.join(output_dir, "all_papers_text.json")
    with open(combined_path, 'w', encoding='utf-8') as f:
        json.dump(all_papers, f,indent=2, ensure_ascii=False)

    logging.info(f"Processed {len(all_papers)} papers. Combined JSON saved to {combined_path}")
    return combined_path

if __name__ == "__main__":
    process_all_pdfs()


