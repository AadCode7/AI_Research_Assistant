from prometheus_client import Counter, Histogram
import time
from functools import wraps

rag_query_count = Counter(
    "rag_queries_total",
    "Number of RAG queries received"
)

rag_pipeline_latency = Histogram(
    "rag_pipeline_latency_seconds",
    "Total time taken by the RAG pipelie"
)

embedding_latency = Histogram(
    "rag_embedding_latency_seconds",
    "Time taken to embed the query"
)

retrieval_latency = Histogram(
    "rag_retrieval_latency_seconds",
    "Time taken for the LLM to generate a response"
)

def track_latency(hist_metric):
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            start = time.time()
            try:
                return func(*args, **kwargs)
            finally:
                hist_metric.observe(time.time() - start)
        return wrapper
    
    return decorator

