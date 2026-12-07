#!/usr/bin/env python3
"""
app.py

Streamlit frontend for the AI Research Assistant (RAG pipeline).
Allows users to search research topics, ask questions, and view answers with citations.

Run:
    streamlit run app.py
"""
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import streamlit as st
from src.rag.rag_pipeline import run_rag
import sys



# --------------------------
# PATH SETUP (for imports)
# --------------------------
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

# --------------------------
# PAGE CONFIGURATION
# --------------------------
st.set_page_config(
    page_title="AI Research Assistant",
    page_icon="",
    layout="wide",
)

st.title("Research Assistant")
st.markdown("Ask questions about recent research papers and get precise, cited answers.")

# --------------------------
# SIDEBAR CONFIG
# --------------------------
st.sidebar.header("Settings")

k = st.sidebar.slider(
    "Number of relevant papers to retrieve (Top-k):", 
    min_value=1, 
    max_value=10, 
    value=5, 
    step=1
)

index_dir = st.sidebar.text_input(
    "Vectorstore directory:",
    value="data/vectorstore/faiss_index"
)

st.sidebar.markdown("---")
st.sidebar.info(
    "The app retrieves context from your stored research papers, "
    "uses the RAG pipeline, and answers using an LLM."
)

# --------------------------
# USER INPUT
# --------------------------
query = st.text_input("Enter your research question:", placeholder="e.g. What are diffusion models used for in computer vision?")

run_button = st.button("Generate Answer")

# --------------------------
# RUN RAG PIPELINE
# --------------------------
if run_button and query:
    with st.spinner("Retrieving papers and generating response..."):
        result = run_rag(query=query, k=k, index_dir=index_dir)
    
    st.markdown("###Generated Answer")
    st.write(result["answer"])

    st.markdown("---")
    st.markdown("### 📚 Sources")
    for s in result["sources"]:
        with st.expander(f"Paper ID: {s['paper_id']} (Score: {s['score']})"):
            st.markdown(f"**Source Path:** `{s['source']}`")

else:
    st.info("Enter a question and press Generate Answer to begin.")


# --------------------------
# FOOTER
# --------------------------
st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: gray;'>"
    "Built by Aadit • Powered by RAG + Streamlit + OpenAI"
    "</div>",
    unsafe_allow_html=True
)
