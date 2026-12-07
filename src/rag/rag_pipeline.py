import os
import sys
import argparse
from typing import List, Dict
from textwrap import shorten

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '../..')))

from src.retrieval.retriever import Retriever
from openai import OpenAI
from dotenv import load_dotenv

from src.observability.observability import (
    tracer,
    rag_query_count,
    track_latency,
    rag_pipeline_latency,
    llm_latency
)

DEFAULT_INDEX_DIR = "data/vectorstore/faiss_index"
DEFAULT_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

OPENAI_MODEL = "gpt-4o-mini"
MAX_CONTEXT_LENGTH = 1500

load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY missing in environment.")

client = OpenAI(api_key=OPENAI_API_KEY)


def build_prompt(query: str, retrieved_chunks: List[Dict], max_len: int = MAX_CONTEXT_LENGTH) -> str:
    context_blocks = []

    for i, chunk in enumerate(retrieved_chunks):
        snippet = shorten(chunk["content"], width=max_len, placeholder="...")
        context_blocks.append(
            f"Source {i} (Paper ID: {chunk['paper_id']}):\n{snippet}\n"
        )

    context_text = "\n\n".join(context_blocks)

    prompt = f"""
You are an AI research assistant. Use the context from scientific papers to answer the question and cite paper IDs.

Context:
{context_text}

User question:
{query}

Answer:
""".strip()

    return prompt


@track_latency(llm_latency)
def call_llm(prompt: str) -> str:
    try:
        res = client.chat.completions.create(
            model=OPENAI_MODEL,
            messages=[
                {"role": "system", "content": "You are an expert AI research assistant."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.3,
            max_tokens=800,
        )
        return res.choices[0].message.content.strip()
    except Exception as e:
        return f"[LLM error: {str(e)}]"


@track_latency(rag_pipeline_latency)
def run_rag(query: str, k: int = 5, index_dir: str = DEFAULT_INDEX_DIR) -> Dict:

    rag_query_count.inc()

    with tracer.start_as_current_span("retrieve_documents"):
        retriever = Retriever(index_dir=index_dir, model_name=DEFAULT_MODEL_NAME)
        retrieved_chunks = retriever.search(query, top_k=k)

    if not retrieved_chunks:
        return {"answer": "No relevant papers found.", "sources": []}

    with tracer.start_as_current_span("build_prompt"):
        prompt = build_prompt(query, retrieved_chunks)

    with tracer.start_as_current_span("call_llm"):
        answer = call_llm(prompt)

    sources = [
        {
            "paper_id": c["paper_id"],
            "source": c.get("source", ""),
            "score": round(c.get("score", 0.0), 4)
        }
        for c in retrieved_chunks
    ]

    return {"answer": answer, "sources": sources}


def main():
    parser = argparse.ArgumentParser(description="RAG pipeline runner.")
    parser.add_argument("--query", type=str, required=True)
    parser.add_argument("--k", type=int, default=5)

    args = parser.parse_args()

    print("\nRunning RAG pipeline...\n")
    result = run_rag(args.query, k=args.k)

    print("\nAnswer:\n")
    print(result["answer"])

    print("\nSources:\n")
    for s in result["sources"]:
        print(f"- Paper ID: {s['paper_id']}  Score: {s['score']}  Source: {s['source']}")


if __name__ == "__main__":
    main()
