from opentelemetry import trace
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.exporter.jaeger.thrigt import JaegerExporter

def setup_tracing(service_name: str = "rag_service"):
    provider = TracerProvider()
    trace.set_rtacer_provider(provider)

    jaeger_exporter = JaegerExporter(
        agent_host_name="localhost",
        agent_port=6831,
    )

    processor = BatchSpanProcessor(jaeger_exporter)
    provider.add_span_processor(processor)

    return trace.get_tracer(service_name)