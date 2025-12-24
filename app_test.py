import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import time
from pathlib import Path
import streamlit as st

from src.pipeline.topic_pipeline import run_topic_pipeline
from src.pipeline.retriever import Retriever
from src.pipeline.rag_answer import build_prompt, call_llm, unique_papers_from_chunks


PDF_DIR = Path("data/papers")
PROCESSED_DIR = Path("data/processed")
INDEX_DIR = Path("data/vectorstore/faiss_index")


def log(msg: str):
    print(f"[APP] {msg}")


st.set_page_config(page_title="AI Research Paper Analyzer", layout="wide")

st.title("AI Research Paper Analyzer (RAG)")
st.caption(
    "Enter a topic → download latest arXiv PDFs → extract text → build FAISS index → ask unlimited questions with citations."
)

# -----------------------------
# Session state initialization
# -----------------------------
if "topic_ready" not in st.session_state:
    st.session_state.topic_ready = False

if "current_topic" not in st.session_state:
    st.session_state.current_topic = ""

if "papers_used" not in st.session_state:
    st.session_state.papers_used = []

if "vector_count" not in st.session_state:
    st.session_state.vector_count = 0

if "qa_history" not in st.session_state:
    st.session_state.qa_history = []  # list of {"q":..., "a":..., "papers":[...]}

log("App started / rerun triggered")


# -----------------------------
# Sidebar
# -----------------------------
with st.sidebar:
    st.header("Settings")
    n_papers = st.number_input("Number of papers", min_value=1, max_value=10, value=5, step=1)
    top_k = st.number_input("Top-K chunks", min_value=1, max_value=10, value=5, step=1)

    st.write("PDF dir:", str(PDF_DIR))
    st.write("Index dir:", str(INDEX_DIR))

    st.divider()
    if st.button("Reset app state"):
        log("Reset requested by user")
        st.session_state.topic_ready = False
        st.session_state.current_topic = ""
        st.session_state.papers_used = []
        st.session_state.vector_count = 0
        st.session_state.qa_history = []
        st.success("Reset complete. Enter a new topic.")


# -----------------------------
# Topic build UI
# -----------------------------
st.subheader("1) Build your topic knowledge base")
topic = st.text_input(
    "Topic",
    placeholder="e.g., diffusion models for computer vision, retrieval augmented generation, LLM agents"
)

build_btn = st.button("Build knowledge base")

if build_btn:
    if not topic.strip():
        st.error("Enter a topic.")
    else:
        # If topic changed, rebuild global index
        new_topic = topic.strip()
        log(f"Build requested for topic: {new_topic}")

        # Reset state for new build
        st.session_state.topic_ready = False
        st.session_state.current_topic = new_topic
        st.session_state.papers_used = []
        st.session_state.vector_count = 0
        st.session_state.qa_history = []

        status = st.status("Building knowledge base...", expanded=True)
        progress = st.progress(0)

        try:
            status.write("Step 1/4: Searching arXiv...")
            progress.progress(10)
            time.sleep(0.1)

            status.write("Step 2/4: Downloading PDFs (skips existing)...")
            progress.progress(35)
            time.sleep(0.1)

            status.write("Step 3/4: Extracting + cleaning text...")
            progress.progress(60)
            time.sleep(0.1)

            status.write("Step 4/4: Building FAISS index (global)...")
            progress.progress(85)
            time.sleep(0.1)

            result = run_topic_pipeline(
                topic=new_topic,
                n_papers=int(n_papers),
                pdf_dir=PDF_DIR,
                processed_dir=PROCESSED_DIR,
                index_dir=INDEX_DIR,
            )

            st.session_state.topic_ready = True
            st.session_state.papers_used = result["papers_used"]
            st.session_state.vector_count = result["vector_count"]

            progress.progress(100)
            status.update(label="Knowledge base ready.", state="complete", expanded=False)

            log(f"Build complete. vectors={st.session_state.vector_count}, papers={len(st.session_state.papers_used)}")

        except Exception as e:
            status.update(label="Build failed.", state="error", expanded=True)
            log(f"Build failed: {e}")
            st.exception(e)

# Show indexed papers
if st.session_state.topic_ready:
    st.success("Knowledge base is ready.")
    st.write(f"**Topic:** {st.session_state.current_topic}")
    st.write(f"**Vectors in FAISS:** {st.session_state.vector_count}")

    st.markdown("### Indexed papers")
    for p in st.session_state.papers_used:
        st.markdown(f"- **{p.get('title','')}** (arXiv:{p.get('arxiv_id','')})  {p.get('source_url','')}")
else:
    st.info("Build a knowledge base first to start asking questions.")


st.divider()


# -----------------------------
# Question answering UI
# -----------------------------
st.subheader("2) Ask questions (unlimited)")

question = st.text_area(
    "Your question",
    placeholder="Ask anything about the indexed papers...",
    height=110,
    disabled=not st.session_state.topic_ready
)

ask_btn = st.button("Ask", disabled=not st.session_state.topic_ready)

if ask_btn:
    q = question.strip()
    if not q:
        st.error("Enter a question.")
    else:
        log(f"Question asked: {q}")
        with st.spinner("Retrieving evidence and generating answer..."):
            retriever = Retriever(index_dir=str(INDEX_DIR))
            retrieved = retriever.search(q, top_k=int(top_k))

            if not retrieved:
                st.warning("No relevant evidence found.")
            else:
                prompt = build_prompt(q, retrieved)
                answer = call_llm(prompt)
                used_papers = unique_papers_from_chunks(retrieved)

                # Save to history
                st.session_state.qa_history.insert(
                    0,
                    {"q": q, "a": answer, "papers": used_papers}
                )

                log(f"Answer generated. used_papers={len(used_papers)}")


# -----------------------------
# Display Q/A history
# -----------------------------
if st.session_state.qa_history:
    st.markdown("## Q&A History")
    for i, item in enumerate(st.session_state.qa_history, start=1):
        st.markdown(f"### {i}. Question")
        st.write(item["q"])

        st.markdown("**Answer**")
        st.write(item["a"])

        st.markdown("**Papers used**")
        for p in item["papers"]:
            st.markdown(f"- **{p.get('title','')}** (arXiv:{p.get('paper_id','')})  {p.get('source_url','')}")

        with st.expander("Show evidence chunks (latest retrieval only)"):
            st.caption("Tip: open the terminal to see detailed retriever logs.")
