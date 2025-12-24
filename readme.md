# Goal:
Build an AI Research Assistant that can fetch, retrieve, and summarize information from recent AI research (papers, model releases, and blog posts). The chatbot should answer user questions with short, reliable explanations and include the source links for every response.

Example Queries

“Summarize the key contributions of the Mistral model.”

“What are the recent trends in reinforcement learning?”

“Compare Transformer and Mamba architectures.”

“Who proposed the concept of Grouped-Query Attention?”

Core Capabilities

Scrape or query multiple research websites for data.

Store and index that information in a vector database (FAISS/Chroma).

Retrieve relevant chunks and feed them to an LLM.

Return a clear, concise, citation-linked answer.


# Important Tech

1. Arxiv Scraper - Download PDF
2. Pdf text Extractor
3. Generation

# STEPS

1. Query Construction

2. Query Translation - (Query Decomposition)
    i. Multi-Query 
    ii. Step-back 
    iii. RAG-Fusion

3. Routing

4. Retrieval

5. Indexing

6. Generation

# CMD Run Commands

## 1. Running Arxiv Scraper
JSON with category - python src/scraper/arxiv.py --category cs.AI --max-results 10 --batch-size 10 --save-path data/raw/arxiv_test.json                          

> Pdf : 
> python src/scraper/arxiv.py --query "virtual category" --category "cs.CV" --max-results 10 --fetch-pdfs --pdf-dir data/pdfs                                          

specific topic : python src/scraper/arxiv_scraper.py --query "computer vision" --max-results 10

specific topic + category: 
python src/scraper/arxiv_scraper.py --query "virtual category" --category "cs.CV" --max-results 15

## 2. Running pdf extractor
python src/processing/pdf_text_extractor.py

### 3. Running build vectorstore
python src/vectorstore/build_vectorstore.py

### 4. Running Retriever
python src/retrieval/retriever.py --query "virtual category" --top-k 5 --pretty 

### 5. Running RAG Pipeline
python src/rag/rag_pipeline.py --query "Explain the teacher-student model in virtual category learning" --k 5

### 6. Running StreamLit
streamlit run app.py



# Code Walkthrough

1. Arxiv Website scraper
2. Pdf extractor / cleaning
3. Building Vector Database
4. Retriever
5. RAG Pipeline
6. StreamLit