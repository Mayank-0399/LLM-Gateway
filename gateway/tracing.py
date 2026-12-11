"""Optional OpenTelemetry wiring; enabled when an OTLP endpoint is configured."""

import os
from contextlib import contextmanager, nullcontext


def setup_tracing(app) -> None:
    trace_endpoint = os.getenv("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT")
    generic_endpoint = os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT")
    if not trace_endpoint and not generic_endpoint:
        app.state.current_span = lambda: None
        app.state.tracer = None
        return
    try:
        from opentelemetry import trace
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except ImportError as error:
        raise RuntimeError("Install optional tracing dependencies with `uv sync --extra otel`.") from error

    provider = TracerProvider(resource=Resource.create({"service.name": "llm-gateway"}))
    exporter = OTLPSpanExporter(endpoint=trace_endpoint) if trace_endpoint else OTLPSpanExporter()
    provider.add_span_processor(BatchSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    FastAPIInstrumentor.instrument_app(app, tracer_provider=provider)
    app.state.current_span = trace.get_current_span
    app.state.tracer = provider.get_tracer("llm-gateway.stages")


@contextmanager
def stage_span(app, name: str):
    tracer = getattr(app.state, "tracer", None)
    span_context = tracer.start_as_current_span(name) if tracer else nullcontext(None)
    with span_context as span:
        yield span
