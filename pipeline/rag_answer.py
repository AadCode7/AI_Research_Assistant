from __future__ import annotations

import os
from typing import List, Dict, Any

from dotenv import load_dotenv
from openai import OpenAI


DEFAULT_OPENAI_MODEL = "gpt-4o-mini"

# Controls how much of each chunk we include in the prompt
MAX_CHARS_PER_CHUNK = 1400

# Hard prompt size safety buffer (not token perfect, but prevents huge prompts)
MAX_PROMPT_CHARS = 20000


def _print_step(msg: str):
    print(f"\n[RAGAnswer] {msg}")


# ---------------------------------------------------------
# Step 1: Prompt construction
# ---------------------------------------------------------

def build_prompt(question: str, chunks: List[Dict[str, Any]]) -> str:
    """
    Builds a grounded prompt for the LLM.

    Inputs:
      - question: the user query
      - chunks: retrieval outputs, each containing:
          paper_id, title, source_url, content

    Output:
      - a single prompt string containing:
          rules + context blocks + question
    """
    _print_step("STEP 1: Building prompt")

    if not question or not question.strip():
        raise ValueError("Question cannot be empty.")
    if not chunks:
        raise ValueError("No retrieved chunks provided to build_prompt().")

    context_blocks = []
    for i, c in enumerate(chunks):
        paper_id = c.get("paper_id", "unknown")
        title = c.get("title", "") or "Unknown Title"
        source_url = c.get("source_url", "") or ""
        content = c.get("content", "") or ""

        # Trim chunk content to avoid prompt bloat
        content = content[:MAX_CHARS_PER_CHUNK] + ("..." if len(content) > MAX_CHARS_PER_CHUNK else "")

        block = (
            f"Source {i}\n"
            f"Title: {title}\n"
            f"arXiv: {paper_id}\n"
            f"Link: {source_url}\n"
            f"Excerpt:\n{content}\n"
        )
        context_blocks.append(block)

    context_text = "\n\n".join(context_blocks)

    prompt = f"""
You are an AI research assistant.

Rules:
- Answer using ONLY the context provided.
- If the context does not contain enough information, say what is missing.
- Do NOT invent citations or claims.
- Always cite sources in the form: (Title, arXiv:ID).
- If you use multiple sources, cite all relevant ones.

Context:
{context_text}

User question:
{question.strip()}

Answer:
""".strip()

    print(f"[RAGAnswer] ✓ Prompt built | chars={len(prompt)} | chunks={len(chunks)}")

    if len(prompt) > MAX_PROMPT_CHARS:
        print("[RAGAnswer] ⚠ Prompt is very large. Consider lowering top_k or chunk size.")

    return prompt


# ---------------------------------------------------------
# Step 2: LLM call
# ---------------------------------------------------------

def call_llm(prompt: str, model: str = DEFAULT_OPENAI_MODEL) -> str:
    """
    Calls OpenAI chat completions and returns the answer text.
    Reads OPENAI_API_KEY from .env.
    """
    _print_step("STEP 2: Calling LLM")

    load_dotenv()
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        raise ValueError("OPENAI_API_KEY not found. Put it in your .env file.")

    client = OpenAI(api_key=api_key)

    print(f"[RAGAnswer] Using model: {model}")
    print(f"[RAGAnswer] Sending prompt | chars={len(prompt)}")

    res = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You answer precisely and cite sources."},
            {"role": "user", "content": prompt},
        ],
        temperature=0.2,
        max_tokens=800,
    )

    answer = res.choices[0].message.content.strip()
    print(f"[RAGAnswer] ✓ LLM response received | chars={len(answer)}")
    return answer


# ---------------------------------------------------------
# Step 3: Deduplicate papers used
# ---------------------------------------------------------

def unique_papers_from_chunks(chunks: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    """
    Deduplicates the papers used in retrieval so the UI can show a clean list.

    Returns:
      [
        {"paper_id": "...", "title": "...", "source_url": "..."},
        ...
      ]
    """
    _print_step("STEP 3: Extracting unique papers used")

    seen = set()
    out: List[Dict[str, str]] = []

    for c in chunks:
        paper_id = c.get("paper_id") or "unknown"
        title = c.get("title") or paper_id
        source_url = c.get("source_url") or ""

        key = (paper_id, title)
        if key in seen:
            continue

        seen.add(key)
        out.append(
            {
                "paper_id": paper_id,
                "title": title,
                "source_url": source_url,
            }
        )

    print(f"[RAGAnswer] ✓ Unique papers found: {len(out)}")
    return out
