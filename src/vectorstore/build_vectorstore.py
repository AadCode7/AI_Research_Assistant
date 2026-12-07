import os
import json
import pickle
from tqdm import tqdm   
from sentence_transformers import SentenceTransformer
from langchain.text_splitter import RecursiveCharacterTextSplitter
import faiss
import numpy as np

DATA_PATH = "data/processed/all_papers_text.json"
VECTOR_DB_DIR = "data/vectorstore/faiss_index"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

os.makedirs(VECTOR_DB_DIR, exist_ok=True)

def load_papers(data_path):
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"{data_path} not found. Please run the PDF text extractor first.")
    with open(data_path, 'r', encoding='utf-8') as f:
        papers = json.load(f)
    print(f"Loaded {len(papers)} papers from {data_path}")
    return papers

def split_into_chunks(papers, chunk_size=500, chunk_overlap=50):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len
    )
    chunks = []
    for paper in tqdm(papers, desc="Splitting papers into chunks"):
        text = paper['text']
        paper_id = paper['paper_id']
        source_path = paper['text_path']

        for i, chunk in enumerate(text_splitter.split_text(text)):
            chunks.append({
                "paper_id": paper_id,
                "chunk_id": i,
                "content": chunk,
                "metadata": {
                    "source_path": source_path
                }
            })
    print(f"Split papers into {len(chunks)} chunks")
    return chunks


def create_embeddings(chunks, model_name):

    print(f"Creating embeddings using model: {model_name}")

    model = SentenceTransformer(model_name)
    texts = [chunk['content'] for chunk in chunks]
    embeddings = model.encode(texts, show_progress_bar=True, convert_to_numpy=True)
    
    print(f"Created embeddings for {len(embeddings)} chunks")
    
    return embeddings

def build_faiss_index(embeddings, chunks, save_dir):
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(embeddings)
    print(f"FAISS index built with {index.ntotal} vectors of dimension {dim}")

    faiss.write_index(index, os.path.join(save_dir, "index.faiss"))

    with open(os.path.join(save_dir, "metadata.pkl"), 'wb') as f:
        pickle.dump(chunks, f)

    print(f"FAISS index and metadata saved to {save_dir}")


if __name__ == "__main__":
    print("Building vector store from processed papers...")
    papers = load_papers(DATA_PATH)
    chunks = split_into_chunks(papers)
    embeddings = create_embeddings(chunks, EMBEDDING_MODEL)
    build_faiss_index(embeddings, chunks, VECTOR_DB_DIR)
    print("Vector store creation complete!")