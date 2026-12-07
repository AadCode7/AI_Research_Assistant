import time
from functools import wraps

from prometheus_client import Counter, Histogram, start_http_server

from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor, ConsoleSpanExporter
from opentelemetry.exporter.jaeger.thrift import JaegerExporter


# ============================================================
#                   PROMETHEUS METRICS
# ============================================================

rag_query_count = Counter(
    "rag_queries_total",
    "Total number of RAG queries received"
)

rag_pipeline_latency = Histogram(
    "rag_pipeline_latency_seconds",
    "Time taken for the full RAG pipeline"
)

embedding_latency = Histogram(
    "rag_embedding_latency_seconds",
    "Time taken to embed the query"
)

retrieval_latency = Histogram(
    "rag_retrieval_latency_seconds",
    "Time taken to perform vector DB retrieval"
)

llm_latency = Histogram(
    "rag_llm_latency_seconds",
    "Time taken by the LLM to generate the answer"
)


# Decorator for timing any step using a prometheus histogram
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


def start_metrics_server(port: int = 8000):
    """Start the Prometheus metrics server."""
    start_http_server(port)
    print(f"[Metrics] Prometheus metrics server started on port {port}")


# ============================================================
#                   OPENTELEMETRY TRACING
# ============================================================

def setup_tracing(
    service_name: str = "ai_research_bot",
    jaeger_host: str = "localhost",
    jaeger_port: int = 6831,
):
    provider = TracerProvider()

    jaeger_exporter = JaegerExporter(
        agent_host_name=jaeger_host,
        agent_port=jaeger_port,
    )

    provider.add_span_processor(BatchSpanProcessor(jaeger_exporter))
    provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))

    trace.set_tracer_provider(provider)

    return trace.get_tracer(service_name)


# IMPORTANT: create tracer ONCE at module import time
tracer = setup_tracing()


# ============================================================
#                   LOCAL TESTING ONLY
# ============================================================

if __name__ == "__main__":
    start_metrics_server(8000)

    @track_latency(embedding_latency)
    def embed_query(query: str):
        time.sleep(0.2)
        return [0.1, 0.2, 0.3]

    @track_latency(retrieval_latency)
    def retrieve_docs(embedding):
        time.sleep(0.3)
        return [{"doc_id": 1, "content": "Example content"}]

    @track_latency(llm_latency)
    def generate_answer(prompt):
        time.sleep(0.5)
        return "This is the answer"

    with tracer.start_as_current_span("rag_pipeline"):
        rag_query_count.inc()

        emb = embed_query("What is computer vision?")
        docs = retrieve_docs(emb)
        ans = generate_answer("Generate using docs")

        print(ans)
